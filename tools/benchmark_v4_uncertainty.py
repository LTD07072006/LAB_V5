"""Post-hoc dispersion head for the frozen V4 detector (arXiv:2607.26921 adaptation)."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from benchmark_v4_inference import DATA, GOLD, ROOT, WEIGHTS, candidates, choose, predict

OUT = ROOT / "output/v4_uncertainty"
CACHE = OUT / "retained_candidates.json"
ABLATION = ROOT / "output/v4_inference_ablation.json"
SEED = 26921


def label_records(split):
    records = {}
    for p in sorted((DATA / split / "labels").glob("*.txt")):
        boxes = [line.split() for line in p.read_text().splitlines() if line.strip()]
        boxes = [list(map(float, b)) for b in boxes if len(b) == 8]
        name = p.stem + ".jpg"
        if not boxes or not (DATA / split / "images" / name).is_file():
            continue
        _, _, _, w, h, x, y, visibility = max(boxes, key=lambda b: b[3]*b[4])
        if visibility > 0 and 0 < x < 1 and 0 < y < 1 and w > 0 and h > 0:
            records[name] = ([x, y], w*h)
    return records


def collect():
    old = json.loads(ABLATION.read_text(encoding="utf-8"))
    validation = old["validation"]["results"]["area"]["per_image"]
    all_validation = label_records("val")
    used = {r["image"] for r in validation}
    rng = random.Random(SEED)
    train = label_records("train")
    sampled = rng.sample(list(train), 384)
    fit = {n: train[n] for n in sampled[:320]}
    stop = {n: train[n] for n in sampled[320:]}
    calibration_names = rng.sample([n for n in all_validation if n not in used], 160)
    calib = {n: all_validation[n] for n in calibration_names}
    tune = {r["image"]: all_validation[r["image"]] for r in validation if r["gt_px"] is not None}
    records = json.loads(GOLD.read_text(encoding="utf-8"))["records"]
    gold = {}
    for r in records:
        x1, y1, x2, y2 = r["primary_box_xyxy"]
        gold[r["filename"]] = (r["fire_base_norm"], (x2-x1)*(y2-y1)/(r["width"]*r["height"]))

    model = YOLO(str(WEIGHTS))
    def capture(_module, inputs):
        # Ultralytics carries the original anchor indices through NMS and pairs
        # each retained pose with its aligned feature. No coordinate lookup.
        model.predictor._feats = inputs[0]
    handle = model.model.model[-1].register_forward_pre_hook(capture)
    report = {}
    try:
        for split, directory, data in (("fit","train",fit), ("stop","train",stop),
                                       ("calibration","val",calib), ("validation","val",tune),
                                       ("gold","test",gold)):
            rows = []
            names = list(data)
            for start in range(0, len(names), 8):
                group = names[start:start+8]
                paths = [str(DATA / directory / "images" / n) for n in group]
                for name, result in zip(group, predict(model, paths)):
                    assert Path(result.path).name == name
                    h, w = result.orig_shape
                    target, gt_area = data[name]
                    row = {"image": name, "gt": [target[0]*w, target[1]*h],
                           "gt_area": gt_area, "size": [w,h], "det": None}
                    choices = candidates(result, "full")
                    selected = choose(choices, "area")
                    if selected:
                        assert len(choices) == len(result.boxes) == len(result.feats)
                        j = choices.index(selected)
                        row["det"] = {"box": selected.box, "point": selected.point,
                                      "conf": selected.conf, "kp_conf": selected.kp_conf,
                                      "neck": result.feats[j].detach().cpu().float().tolist()}
                    rows.append(row)
                if start % 64 == 0 or start+len(group)==len(names):
                    print(f"{split}: {start+len(group)}/{len(names)}", flush=True)
            report[split] = rows
            temp = CACHE.with_suffix(".tmp")
            temp.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
            temp.replace(CACHE)
    finally:
        handle.remove()


def arrays(rows):
    records = [r for r in rows if r["det"] is not None]
    residuals, geom, neck, scale, weights, areas = [], [], [], [], [], []
    for r in records:
        w, h = r["size"]
        d = r["det"]
        x, y = d["point"]
        x1, y1, x2, y2 = d["box"]
        bw, bh = max(1., x2-x1), max(1., y2-y1)
        unit = math.hypot(w,h)/100.
        residuals.append((np.asarray(r["gt"])-d["point"])/unit)
        geom.append([math.log(max(d["conf"],.001)), d["kp_conf"], math.log(bw/w),
                     math.log(bh/h), (x-x1)/bw, (y-y1)/bh, x/w, y/h, math.log(w/h)])
        neck.append(d["neck"])
        scale.append(unit)
        weights.append(d["conf"] / max(r["gt_area"],1e-5))
        areas.append(bw*bh)
    return {"records":records,"residual":np.asarray(residuals,np.float32),
            "geom":np.asarray(geom,np.float32),"neck":np.asarray(neck,np.float32),
            "unit":np.asarray(scale),"weight":np.asarray(weights),"box_area":np.asarray(areas)}


def fit_head(data, use_neck):
    sys.path.insert(0, str(ROOT/"models/FireBase_YOLO26"))
    from posthoc_uncertainty import BivariateUncertaintyHead, gaussian_nll

    fit = data["fit"]
    mean, std = fit["geom"].mean(0), fit["geom"].std(0).clip(.01)
    neck_mean, neck_std = fit["neck"].mean(0), fit["neck"].std(0).clip(.01)
    rotation = None
    if use_neck:
        _,_,axes = np.linalg.svd((fit["neck"]-neck_mean)/neck_std,full_matrices=False)
        rotation = axes[:12].T

    def transform(a):
        z = (a["geom"]-mean)/std
        if rotation is not None:
            z = np.column_stack((z,((a["neck"]-neck_mean)/neck_std)@rotation))
        return torch.from_numpy(z.clip(-8,8).astype(np.float32))

    x,y = transform(fit),torch.from_numpy(fit["residual"])
    stop = data["stop"]
    vx,vy = transform(stop),torch.from_numpy(stop["residual"])
    weight_ref = float(np.median(fit["weight"]))
    weight = torch.tensor(np.clip(fit["weight"]/weight_ref,.2,5),dtype=torch.float32)
    torch.manual_seed(SEED)
    model = BivariateUncertaintyHead(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.015)
    best_loss,best_state,best_epoch = math.inf,None,None
    for epoch in range(1,161):
        model.train()
        for indices in torch.randperm(len(x)).split(64):
            loss = (gaussian_nll(model(x[indices]),y[indices])*weight[indices]).sum()/weight[indices].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(gaussian_nll(model(vx),vy).mean())
        if val < best_loss:
            best_loss,best_epoch = val,epoch
            best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch>=24:
            break
    model.load_state_dict(best_state)
    with torch.no_grad():
        params = {split:model(transform(a)).numpy().astype(np.float64) for split,a in data.items()}
    state = {"head":best_state,"best_epoch":best_epoch,"stop_nll":best_loss,
             "geom_mean":torch.tensor(mean),"geom_std":torch.tensor(std),
             "neck_mean":torch.tensor(neck_mean),"neck_std":torch.tensor(neck_std),
             "neck_projection":torch.tensor(rotation) if rotation is not None else None,
             "weights":str(WEIGHTS.relative_to(ROOT))}
    return params,state


def dispersion(params, residual):
    sx,sy = np.exp(params[:,0]),np.exp(params[:,1])
    rho = params[:,2]
    zx,zy = residual[:,0]/sx,residual[:,1]/sy
    denom = 1-rho*rho
    q = (zx*zx-2*rho*zx*zy+zy*zy)/denom
    logdet = 2*np.log(sx*sy)+np.log(denom)
    return q,logdet


def calibrate(params,a):
    from scipy.optimize import minimize
    q,logdet = dispersion(params,a["residual"])
    # Fit on retained predictions in a disjoint validation set, at image level.
    gaussian = math.sqrt(float(q.mean())/2)
    def loss(z):
        t,nu = math.exp(z[0]),z[1]
        return float(np.mean((nu+2)/2*np.log1p(q/(t*t*nu))+.5*logdet+2*math.log(t)+math.log(2*math.pi)))
    optimum = minimize(loss,[math.log(gaussian),5.],method="L-BFGS-B",
                       bounds=[(-5.,5.),(2.05,100.)])
    if not optimum.success:
        raise RuntimeError(optimum.message)
    return {"gaussian_temperature":gaussian,"student_temperature":math.exp(optimum.x[0]),
            "student_dof":float(optimum.x[1])}


def calibration_metrics(params,a,cal):
    q,logdet = dispersion(params,a["residual"])
    result = {}
    for label in ("raw_gaussian","gaussian","student"):
        t = 1. if label=="raw_gaussian" else cal[f"{label}_temperature"]
        scaled = q/t**2
        if label=="student":
            nu=cal["student_dof"]
            cdf = -np.expm1(-nu/2*np.log1p(scaled/nu))
            nll = (nu+2)/2*np.log1p(scaled/nu)
        else:
            cdf = -np.expm1(-scaled/2)
            nll = scaled/2
        cover = {str(q):float(np.mean(cdf<=q)) for q in (.5,.8,.9,.95)}
        result[label] = {"nll_px":float(np.mean(nll+.5*logdet+math.log(2*math.pi)+2*np.log(t*a["unit"]))),
                         "coverage":cover,
                         "mean_coverage_error":float(np.mean([abs(float(q)-v) for q,v in cover.items()]))}
    return result


def student_ellipse(params,a,cal):
    tau,nu = cal["student_temperature"],cal["student_dof"]
    sx,sy = np.exp(params[:,:2]).T*(a["unit"]*tau)
    rho = params[:,2]
    scale = np.empty((len(params),2,2))
    scale[:,0,0],scale[:,1,1] = sx*sx,sy*sy
    scale[:,0,1] = scale[:,1,0] = rho*sx*sy
    q95 = nu*np.expm1(-2/nu*np.log(.05))
    axes = np.sqrt(np.linalg.eigvalsh(scale)*q95)
    return scale*(nu/(nu-2)), axes

def scores(data, variants):
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score

    errors = np.linalg.norm(data["residual"],axis=1)*data["unit"]
    out = {}
    for name,risk in variants.items():
        order = np.argsort(risk,kind="stable")
        curves = {}
        for cov in (1.,.9,.75,.5):
            keep = errors[order[:math.ceil(len(errors)*cov)]]
            curves[str(cov)] = {"kept":len(keep),"mae":float(keep.mean()),
                                "within25":int((keep<=25).sum()),"within50":int((keep<=50).sum())}
        out[name] = {"spearman":float(spearmanr(risk,errors).statistic),
                     "error_gt50_ap":float(average_precision_score(errors>50,risk)),
                     "error_gt50_auroc":float(roc_auc_score(errors>50,risk)),
                     "risk_coverage":curves}
    return out


def summarize_predictions(rows, points):
    errors = np.array([math.dist(r["gt"],p) for r,p in zip(rows,points)])
    return {"n":len(errors),"mae":float(errors.mean()),"p90":float(np.quantile(errors,.9)),
            "within25":int((errors<=25).sum()),"within50":int((errors<=50).sum())}


def trial():
    source = json.loads(CACHE.read_text(encoding="utf-8"))
    data = {split:arrays(rows) for split,rows in source.items()}
    assert set(data) == {"fit","stop","calibration","validation","gold"}
    report = {"paper":"https://arxiv.org/abs/2607.26921",
              "protocol":"Frozen V4, area selection, exact post-NMS anchor descriptors; train on retained rows instead of training assignment, clipped confidence/inverse-area loss weights, held-out Gaussian and Student-t scale calibration, pixel trace for ranking.",
              "splits":{k:{"images":len(source[k]),"retained":len(a["records"])} for k,a in data.items()},
              "models":{},"results":{}}
    report["coordinate_parity"] = compare_cached_coordinates(source)
    models = {}
    for name in ("geometry","neck_geometry"):
        params,state = fit_head(data,name=="neck_geometry")
        cal = calibrate(params["calibration"],data["calibration"])
        state["calibration"] = cal
        torch.save(state,OUT/f"{name}.pt")
        report["models"][name] = {"best_epoch":state["best_epoch"],"stop_nll":state["stop_nll"],"calibration":cal}
        models[name] = params
    ranks = {}
    for split in ("validation","gold"):
        a = data[split]
        rank = {"box_conf":-np.asarray([r["det"]["conf"] for r in a["records"]]),
                "keypoint_conf":-np.asarray([r["det"]["kp_conf"] for r in a["records"]]),
                "box_area":a["box_area"]}
        cals, ellipses = {}, {}
        for name,model in models.items():
            params=model[split]
            rank[name] = np.exp(2*params[:,:2]).sum(1)*a["unit"]**2
            cals[name] = calibration_metrics(params,a,report["models"][name]["calibration"])
            ellipses[name] = student_ellipse(params,a,report["models"][name]["calibration"])
        ranks[split] = rank
        ranking = scores(a,rank)
        report["results"][split] = {"ranking":ranking,"calibration":cals,"per_image":[
            {"image":r["image"],"point_px":r["det"]["point"],"error_px":float(np.linalg.norm(q)*unit),
             "risk":{k:float(v[i]) for k,v in rank.items()},
             "student":{k:{"covariance_px":cov[i].tolist(),"ellipse95_semiaxes_px":axis[i].tolist()}
                        for k,(cov,axis) in ellipses.items()}}
            for i,(r,q,unit) in enumerate(zip(a["records"],a["residual"],a["unit"]))]}
        print(split,{name:(round(m["error_gt50_auroc"],3),round(m["risk_coverage"]["0.75"]["mae"],2))
                     for name,m in ranking.items()},flush=True)
    output=OUT/"benchmark.json"
    output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    return report,data,ranks

def crop_trial(report,data,ranks):
    from benchmark_v4_consensus import CROP_RULES, crop_evidence, refine_rows

    best_head = max(("geometry","neck_geometry"), key=lambda name:
                    report["results"]["validation"]["ranking"][name]["error_gt50_ap"])
    model = YOLO(str(WEIGHTS))
    selected_rules = {}
    report["crop_trial"] = {"selected_uncertainty_head":best_head,
        "budget":"Top 25% highest predicted risk among detected images, per scoring set.",
        "rule_selection":"Use validation to minimize MAE while preserving PCK25 and PCK50. If no nontrivial rule qualifies, show the lowest-MAE diagnostic rule separately.",
        "results":{}}
    for split,dir_name in (("validation","val"),("gold","test")):
        records = data[split]["records"]
        rows = []
        for r in records:
            d = r["det"]
            rows.append({"image":r["image"],"gt_px":r["gt"],"selected":{
                "box":d["box"],"point":d["point"],"conf":d["conf"],
                "kp_conf":d["kp_conf"],"source":"full"}})
        queues = {name: set(np.argsort(-ranks[split][name],kind="stable")[:math.ceil(len(rows)*.25)].tolist())
                  for name in ("box_conf",best_head)}
        union = sorted(set.union(*queues.values()))
        evidence = crop_evidence(model,DATA/dir_name/"images",{"union":[rows[i] for i in union]},
                                 f"{split} risk-gated")
        base = summarize_predictions(records,[r["det"]["point"] for r in records])
        policies = {}
        for name,selected in queues.items():
            def evaluate(rule):
                attempted = refine_rows([rows[i] for i in sorted(selected)],evidence,rule)
                output = {row["image"]:row["selected"]["point"] for row in attempted}
                points = [output.get(r["image"],r["det"]["point"]) for r in records]
                changed = sum(math.dist(p,r["det"]["point"])>1e-6 for r,p in zip(records,points))
                return {**summarize_predictions(records,points),"changed":changed}
            if split=="validation":
                grid = [(rule,evaluate(rule)) for rule in CROP_RULES]
                useful = [(r,m) for r,m in grid if m["changed"]]
                passing = [(r,m) for r,m in useful if m["mae"]<base["mae"]
                           and m["within25"]>=base["within25"] and m["within50"]>=base["within50"]]
                diagnostic = min(useful,key=lambda p:p[1]["mae"])[0] if useful else None
                chosen = min(passing,key=lambda p:p[1]["mae"])[0] if passing else None
                selected_rules[name] = {"active":chosen,"diagnostic":diagnostic,"grid":grid}
            choice = selected_rules[name]
            missed_errors = [math.dist(records[i]["gt"],records[i]["det"]["point"]) for i in selected]
            policies[name] = {"attempted":len(selected),"errors_gt50_in_queue":sum(e>50 for e in missed_errors),
                              "active":evaluate(choice["active"]),
                              "diagnostic":evaluate(choice["diagnostic"])}
        report["crop_trial"]["results"][split] = {"baseline":base,"policies":policies}
        report["crop_trial"]["locked_rules"] = selected_rules
        print(split,"crop policies",policies,flush=True)
        (OUT/"benchmark.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


def compare_cached_coordinates(source):
    prev = json.loads(ABLATION.read_text(encoding="utf-8"))
    result = {}
    for split in ("validation","gold"):
        baseline = {r["image"]:r for r in prev[split]["results"]["area"]["per_image"]}
        diffs, detection_mismatches = [], 0
        for r in source[split]:
            before = baseline[r["image"]]["selected"]
            after = r["det"]
            detection_mismatches += (before is None)!=(after is None)
            if before and after:
                diffs.append(math.dist(before["point"],after["point"]))
        result[split] = {"max_point_delta_px":max(diffs,default=0.),
                         "detection_mismatches":detection_mismatches}
        if detection_mismatches or result[split]["max_point_delta_px"]>.01:
            raise RuntimeError(f"{split}: coordinate parity failed")
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--crop", action="store_true", help="Also benchmark top-quartile crop triage.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.collect:
        collect()
    else:
        report,data,ranks = trial()
        if args.crop:
            crop_trial(report,data,ranks)


if __name__ == "__main__":
    main()
