"""Train an OOF tile-candidate risk model with explicit tile-edge features."""
from __future__ import annotations
import json, math, re, sys
from pathlib import Path
import cv2, joblib, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fix_v4_candidate_risk as old
import fix_v4_tile_candidate_retention as gen
import summarize_v4_tile_candidate_retention as retention
import fix_v4_ungated_pair_ranker as pair
from benchmark_v4_large_error_rescue import iou, area

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"output/v4_tile_candidate_retention"

def read_dims(split):
    return {r["name"]:(r["width"],r["height"]) for r in json.loads((pair.inference.DATA/f"{split}.json").read_text(encoding="utf-8"))}

def edge_features(c,width,height, dense_meta=None):
    src=c.get("source","")
    box=c.get("box")
    if box is None or not src.startswith("tile"):
        return [0.,0.]
    tile_id=int(re.search(r"\d+",src).group())
    if tile_id>=100 and dense_meta is not None:
        x0,y0,tw,th=dense_meta
    else:
        tid=tile_id%100
        tile_h, tile_w=math.ceil(height*.45),math.ceil(width*.45)
        ys=sorted({0,(height-tile_h)//2,height-tile_h})
        xs=sorted({0,(width-tile_w)//2,width-tile_w})
        row,col=divmod(tid,3)
        if row>=3 or col>=3:return [0.,0.]
        x0,y0=xs[col],ys[row];tw,th=tile_w,tile_h
    gaps=[box[0]-x0,box[1]-y0,x0+tw-box[2],y0+th-box[3]]
    gap=max(0.,min(gaps)); scale=max(1.,min(tw,th))
    proximity=max(0.,1.-gap/(.08*scale))
    return [proximity,float(proximity>0)]

def extend_rows(rows,dims):
    output=[]
    for r in rows:
        matrix=[]
        w,h=dims[r["image"]]
        for c,x in zip(r.get("options",[]),r.get("matrix",[]),strict=True):
            # Cached OOF features have already removed the raw supporter count;
            # index 8 is the fraction of independent tile views supporting it.
            matrix.append(np.concatenate([np.asarray(x,dtype=np.float32),
                                          np.asarray(edge_features(c,w,h),dtype=np.float32)]))
        output.append({**r,"edge_matrix":matrix})
    return output

def fit_model(rows):
    xs=[];ys=[];ws=[]
    for r in rows:
        for c,x in zip(r.get("options",[]),r.get("edge_matrix",[]),strict=True):
            err=old.rescue.error(r,c)
            cost=(min(err,400.)+100.*(err>100.)) if err is not None else 500.
            weight=old.rescue.LABEL_WEIGHTS.get(r.get("base_source"),.7) if err is not None else 1.
            xs.append(x);ys.append(cost);ws.append(weight/max(1,len(r.get("options",[]))))
    model=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,min_samples_leaf=30,
        learning_rate=.05,l2_regularization=5.,random_state=20261119,early_stopping=False)
    model.fit(np.asarray(xs),np.asarray(ys),sample_weight=np.asarray(ws))
    return model,len(xs)

def policy(rows,model,local_margin,remote_margin,feature_matrices=None):
    converted=[];details=[]
    for ri,r in enumerate(rows):
        X=feature_matrices[ri] if feature_matrices is not None else np.asarray(r.get("edge_matrix",[]),dtype=np.float32)
        risks=model.predict(X).tolist() if len(X) else []
        best=None; eligible=[]
        for i,c in enumerate(r.get("options",[])):
            local=iou(r["base"]["box"],c["box"])>=.35
            margin=local_margin if local else remote_margin
            gain=(risks[0]-risks[i]) if len(risks)==len(r.get("options",[])) else 0.
            if i>0 and gain>=margin:
                eligible.append((risks[i],i,local,gain))
        pick=min(eligible,default=None)
        chosen=r["options"][pick[1]] if pick else r["base"]
        converted.append({"gt":r.get("gt_px"),"full640":r["base"],"selected":chosen})
        details.append({"image":r["image"],"selected":chosen,"changed":pick is not None,
            "selected_error_px":old.rescue.error(r,chosen),"base_error_px":old.rescue.error(r,r["base"]),
            "predicted_gain":pick[3] if pick else 0.,"risk":pick[0] if pick else (risks[0] if risks else None)})
    return pair.inference.metrics(converted,"selected"),details

def tile_meta(c,image_shape):
    # Each view stores its own crop origin in the runner; the dense tile IDs are row-major 4x4.
    if c.get("tile_id",-1)<100:return None
    h,w=image_shape[:2];tile_h, tile_w=math.ceil(h*.45),math.ceil(w*.45)
    pos=sorted({round(i*(h-tile_h)/3) for i in range(4)}),sorted({round(i*(w-tile_w)/3) for i in range(4)})
    tid=c["tile_id"]-100;row,col=divmod(tid,4)
    if row>=4:return None
    return (pos[1][col],pos[0][row],tile_w,tile_h)

def main():
    outdir=ROOT/"output/v4_candidate_risk"
    train_dims=read_dims("train");val_dims=read_dims("val")
    fit0=joblib.load(outdir/"fit_features.joblib");stop0=joblib.load(outdir/"stop_features.joblib")
    fit=extend_rows(fit0,train_dims);stop=extend_rows(stop0,train_dims)
    if {r["image"] for r in fit}&{r["image"] for r in stop}:raise RuntimeError("OOF fit/stop overlap")
    with threadpool_limits(limits=2):
        model_path=OUT/"edge_ranker.joblib"; stop_path=OUT/"edge_ranker_train_stop.json"
        if model_path.exists() and stop_path.exists():
            model=joblib.load(model_path)["model"]; calibration=json.loads(stop_path.read_text(encoding="utf-8"))
            n_train=calibration["fit_candidates"]; chosen=calibration["chosen"]; trials=calibration["grid"]
        else:
            model,n_train=fit_model(fit)
            stop_baseline=pair.inference.metrics([{"gt":r["gt_px"],"full640":r["base"],"selected":r["base"]} for r in stop],"selected")
            trials=[]
            for lm in (50,75,100,125,150):
                for rm in (50,75,100,125,150,175,200):
                    m,_=policy(stop,model,lm,rm)
                    acceptable=(m["over100"]<stop_baseline["over100"] and m["pck25"]>=stop_baseline["pck25"]
                        and m["pck50"]>=stop_baseline["pck50"] and m["mean_px"]<stop_baseline["mean_px"]
                        and m["background_fp"]<=stop_baseline["background_fp"])
                    trials.append({"local_margin":lm,"remote_margin":rm,"metrics":m,"acceptable":acceptable})
            chosen=min((x for x in trials if x["acceptable"]),default=None,
                       key=lambda x:(x["metrics"]["over100"],x["metrics"]["new100"],x["metrics"]["mean_px"],x["metrics"]["background_fp"]))
            if chosen is None:chosen={"local_margin":100,"remote_margin":200,"metrics":stop_baseline,"acceptable":False}
            joblib.dump({"model":model,"local_margin":chosen["local_margin"],"remote_margin":chosen["remote_margin"],
                         "feature_version":"oof_tile_edge_v1"},model_path)
            stop_path.write_text(json.dumps({"fit_candidates":n_train,"baseline":stop_baseline,
                "chosen":chosen,"grid":trials},indent=2),encoding="utf-8")
        report=json.loads((OUT/"report.json").read_text(encoding="utf-8"));val_rows=[]
        for row in report["records"]:
            image=cv2.imread(str(pair.inference.DATA/"val/images"/row["image"]))
            w,h=val_dims[row["image"]]
            base={**row["base"],"kp_conf":row["base"].get("kp_conf",row["base"].get("kp",0.)),"source":"full"}
            candidates=row["candidates"]
            extended=[]
            for c in [base]+candidates:
                extended.append(np.concatenate([np.delete(pair.candidate_features(image,c,candidates),8),
                    np.asarray(edge_features(c,w,h,tile_meta(c,image.shape)),dtype=np.float32)]))
            # Rank within every spatial cluster by a joint learned-risk/quality score,
            # while retaining a quality/support representative, a risk challenger,
            # and an edge candidate where available.
            score_all=model.predict(np.asarray(extended,dtype=np.float32)).tolist()
            base_risk=score_all[0]; risk_by_key={retention.key(c):float(s) for c,s in zip(candidates,score_all[1:],strict=True)}
            keep,clusters=retention.retain_two_plus_edge(candidates,score_all[1:])
            # Apply the train-stop locked threshold and score against all retained proposals.
            options=[]
            for c in keep:
                s=risk_by_key[retention.key(c)];local=iou(base["box"],c["box"])>=.35
                margin=chosen["local_margin"] if local else chosen["remote_margin"]
                if base_risk-s>=margin:options.append((s,c,base_risk-s))
            picked=min(options,default=None,key=lambda x:x[0]);selected=picked[1] if picked else base
            gt=row["gt"]
            val_rows.append({"image":row["image"],"gt":gt,"base":base,"base_error":math.dist(gt,base["point"]),
                "selected":selected,"selected_error":math.dist(gt,selected["point"]),"changed":picked is not None,
                "risk_gain":picked[2] if picked else 0.,"candidate_count":len(candidates),"retained_count":len(keep),
                "oracle_error":min((math.dist(gt,c["point"]) for c in keep),default=None)})
    errors=[r["selected_error"] for r in val_rows];base_errors=[r["base_error"] for r in val_rows]
    result={"candidate_count":n_train,"selected_train_stop_policy":chosen,"train_stop_grid":trials,
        "target6_before":{"mean_px":float(np.mean(base_errors)),"over100":sum(e>100 for e in base_errors)},
        "target6_after":{"mean_px":float(np.mean(errors)),"pck25":sum(e<=25 for e in errors),"pck50":sum(e<=50 for e in errors),"over100":sum(e>100 for e in errors)},
        "target6_records":val_rows,
        "protocol":"Edge-aware candidate risk ranker trained on grouped OOF fit candidates, margins selected on disjoint train-stop. Target six validation errors are diagnostic only. Detector checkpoint is frozen."}
    (OUT/"edge_ranker_validation6.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"chosen":chosen,"target6_before":result["target6_before"],"target6_after":result["target6_after"],
        "target_rows":[{k:r[k] for k in ("image","base_error","selected_error","changed","risk_gain","oracle_error")} for r in val_rows]},indent=2),flush=True)

if __name__=="__main__":main()
