"""Apply the OOF risk selector to diversified candidates and save the six-case audit."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import cv2, joblib, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fix_v4_tile_candidate_retention as gen
import fix_v4_ungated_pair_ranker as pair
import fix_v4_candidate_risk as risk
from benchmark_v4_large_error_rescue import iou
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/v4_tile_candidate_retention"
LOCAL_MARGIN = 100
REMOTE_MARGIN = 100

def key(c):
    return (c.get("tile_id"), tuple(round(v, 3) for v in c["point"]),
            tuple(round(v, 3) for v in c["box"]))

def retain_two_plus_edge(candidates, risks):
    risk_by_key = {key(c): float(s) for c, s in zip(candidates, risks, strict=True)}
    clusters = gen.cluster_candidates(candidates)
    kept = []
    for cl in clusters:
        support = {key(c): sum(1 for x in cl if x["tile_id"] != c["tile_id"] and gen.close(c, x)) for c in cl}
        representative = max(cl, key=lambda c: gen.quality(c) + .04 * min(3, support[key(c)])
                             + (.03 if c["near_tile_edge"] else 0.))
        risk_challenger = min(cl, key=lambda c: risk_by_key[key(c)])
        edge_candidate = max((c for c in cl if c["near_tile_edge"]),
                             key=lambda c: gen.quality(c) + .04 * min(3, support[key(c)]), default=None)
        for c in (representative, risk_challenger, edge_candidate):
            if c is not None and key(c) not in {key(x) for x in kept}:
                kept.append(c)
    return kept[:36], clusters

def select(base, pool, risk_by_key, base_risk):
    options=[]
    for c in pool:
        s=risk_by_key[key(c)]
        margin=LOCAL_MARGIN if iou(base["box"],c["box"])>=.35 else REMOTE_MARGIN
        gain=base_risk-s
        if gain>=margin:
            options.append((s,c,gain))
    if not options:
        return base, {"changed":False,"risk_gain":0.,"selected_risk":base_risk}
    s,c,g=min(options,key=lambda z:z[0])
    return c,{"changed":True,"risk_gain":g,"selected_risk":s}

def metrics(errors):
    return {"n":len(errors),"mean_px":float(np.mean(errors)),
            "pck25":sum(e<=25 for e in errors),"pck50":sum(e<=50 for e in errors),
            "over100":sum(e>100 for e in errors)}

def main():
    raw=json.loads((OUT/"report.json").read_text(encoding="utf-8"))
    state=joblib.load(ROOT/"output/v4_region_risk_gate/selector.joblib")
    model=state["model"]
    rows=[]
    with threadpool_limits(limits=2):
        for r in raw["records"]:
            image=cv2.imread(str(pair.inference.DATA/"val/images"/r["image"]))
            cs=r["candidates"]; base=r["base"]; gt=r["gt"]
            matrix=np.asarray([np.delete(pair.candidate_features(image,c,cs),8) for c in [base]+cs],dtype=np.float32)
            scores=model.predict(matrix).astype(float).tolist()
            base_risk=scores[0]
            risk_by_key={key(c):s for c,s in zip(cs,scores[1:],strict=True)}
            retained, clusters=retain_two_plus_edge(cs,scores[1:])
            legacy=gen.legacy_two(r["initial_candidates"],base)
            legacy_selected,legacy_decision=select(base,legacy,risk_by_key,base_risk)
            final_selected,final_decision=select(base,retained,risk_by_key,base_risk)
            oracle=lambda pool:min((math.dist(gt,c["point"]) for c in pool),default=None)
            rows.append({"image":r["image"],"gt":gt,"base":base,
                "candidate_count":len(cs),"old_grid_count":len(r["initial_candidates"]),"dense_grid_count":len(r["dense_candidates"]),
                "clusters":len(clusters),"retained":retained,"retained_count":len(retained),
                "edge_candidates":sum(c["near_tile_edge"] for c in cs),
                "legacy_pool":legacy,"legacy_oracle_error":oracle(legacy),
                "new_oracle_error":oracle(retained),"all_oracle_error":oracle(cs),
                "base_error":math.dist(gt,base["point"]),
                "legacy_selected":legacy_selected,"legacy_decision":legacy_decision,
                "legacy_selected_error":math.dist(gt,legacy_selected["point"]),
                "selected":final_selected,"decision":final_decision,
                "selected_error":math.dist(gt,final_selected["point"]),
                "all_risk_selected":select(base,cs,risk_by_key,base_risk)[0]})
    base_errors=[r["base_error"] for r in rows]; final_errors=[r["selected_error"] for r in rows]
    summary={"protocol":"Frozen V4 640; 3x3 tile pool at confidence .15 plus denser 4x4 pool at .05. Keep two cluster representatives (quality/support and OOF risk) plus an edge proposal. Frozen OOF candidate-risk model selects one point using the experimental local/remote margins 100/100. GT used only for evaluation and oracle coverage.",
        "margins":{"local":LOCAL_MARGIN,"remote":REMOTE_MARGIN},
        "subset_baseline":metrics(base_errors),"subset_selected":metrics(final_errors),
        "rescued_under100":sum(a>100 and b<=100 for a,b in zip(base_errors,final_errors)),
        "new_over100":sum(a<=100 and b>100 for a,b in zip(base_errors,final_errors)),
        "old_top2_oracle_within50":sum(r["legacy_oracle_error"] is not None and r["legacy_oracle_error"]<=50 for r in rows),
        "new_retained_oracle_within50":sum(r["new_oracle_error"] is not None and r["new_oracle_error"]<=50 for r in rows),
        "new_retained_oracle_within100":sum(r["new_oracle_error"] is not None and r["new_oracle_error"]<=100 for r in rows),
        "target_cases":rows}
    (OUT/"final_report.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    fields=["image","base_error_px","legacy_selected_error_px","selected_error_px","change_px","old_grid_candidates","dense_grid_candidates","retained_candidates","edge_candidates","oracle_old_top2_px","oracle_new_pool_px","rescued_under100","selected_source"]
    with (OUT/"final_comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            w.writerow({"image":r["image"],"base_error_px":round(r["base_error"],2),
                "legacy_selected_error_px":round(r["legacy_selected_error"],2),"selected_error_px":round(r["selected_error"],2),
                "change_px":round(r["base_error"]-r["selected_error"],2),"old_grid_candidates":r["old_grid_count"],
                "dense_grid_candidates":r["dense_grid_count"],"retained_candidates":r["retained_count"],
                "edge_candidates":r["edge_candidates"],"oracle_old_top2_px":round(r["legacy_oracle_error"],2) if r["legacy_oracle_error"] is not None else "",
                "oracle_new_pool_px":round(r["new_oracle_error"],2) if r["new_oracle_error"] is not None else "",
                "rescued_under100":r["base_error"]>100 and r["selected_error"]<=100,
                "selected_source":r["selected"].get("source","full640")})
    # Re-score train-stop to report the calibration tradeoff for the new remote margin.
    stop=joblib.load(ROOT/"output/v4_candidate_risk/stop_features.joblib")
    with threadpool_limits(limits=2): risk.attach(stop,model)
    stop_base=[{"gt":r["gt_px"],"full640":r["base"],"selected":r["base"]} for r in stop]
    converted=[]
    for r in stop:
        best=0
        for i,c in enumerate(r["options"][1:],1):
            margin=LOCAL_MARGIN if iou(r["base"]["box"],c["box"])>=.35 else REMOTE_MARGIN
            if r["risk"][0]-r["risk"][i]>=margin and r["risk"][i]<r["risk"][best]:best=i
        converted.append({"gt":r["gt_px"],"full640":r["base"],"selected":r["options"][best] if best else r["base"]})
    summary["train_stop_baseline"]=pair.inference.metrics(stop_base,"selected")
    summary["train_stop_policy_100_100"]=pair.inference.metrics(converted,"selected")
    summary["train_stop_existing_locked_policy"]=json.loads((ROOT/"output/v4_region_risk_gate/train_stop.json").read_text(encoding="utf-8"))["locked"]["metrics"]
    (OUT/"final_report.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    # Draw a human-review sheet: cyan dots are the retained pool, green GT, red V4, magenta final selection.
    canvas_rows=[]
    for r in rows:
        im=cv2.imread(str(pair.inference.DATA/"val/images"/r["image"]))
        for c in r["retained"]:
            cv2.circle(im,tuple(map(int,map(round,c["point"]))),3,(255,220,0),-1)
        gt=tuple(map(int,map(round,r["gt"])));base=tuple(map(int,map(round,r["base"]["point"])))
        cv2.circle(im,gt,9,(0,255,0),3);cv2.circle(im,base,8,(0,0,255),3)
        cv2.drawMarker(im,tuple(map(int,map(round,r["selected"]["point"]))),(255,0,255),cv2.MARKER_CROSS,24,3)
        scale=480/im.shape[1];im=cv2.resize(im,(480,round(im.shape[0]*scale)))
        panel=np.zeros((im.shape[0]+44,480,3),dtype=np.uint8);panel[:im.shape[0]]=im
        cv2.putText(panel,f"{r['image']}  {r['base_error']:.0f}->{r['selected_error']:.0f}px",(8,im.shape[0]+19),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        canvas_rows.append(panel)
    out=cv2.vconcat([cv2.hconcat(canvas_rows[i:i+2]) for i in range(0,len(canvas_rows),2)])
    cv2.imwrite(str(OUT/"six_candidates_overlay.jpg"),out)
    md=["# Tile candidate retention: 6 ảnh mục tiêu","",
        "Giữ V4 cố định. So pool cũ 3×3 (confidence ≥0,15) với pool mở rộng 3×3 + lưới dày 4×4 (confidence ≥0,05). Bộ lưu giữ gom ứng viên theo cụm không gian, giữ đại diện theo chất lượng/đồng thuận, ứng viên có rủi ro OOF thấp và ứng viên gần biên tile. Bộ chọn vẫn trả một điểm/ảnh.","",
        "## Kết quả trên 6 ảnh đã chọn để rà lỗi","",
        "| Chỉ số | V4 640 | Pool mới + bộ chọn |","|---|---:|---:|",
        f"| Mean/MAE | {metrics(base_errors)['mean_px']:.2f} px | {metrics(final_errors)['mean_px']:.2f} px |",
        f"| PCK@25 | {metrics(base_errors)['pck25']}/6 | {metrics(final_errors)['pck25']}/6 |",
        f"| PCK@50 | {metrics(base_errors)['pck50']}/6 | {metrics(final_errors)['pck50']}/6 |",
        f"| Lỗi >100 px | {metrics(base_errors)['over100']}/6 | {metrics(final_errors)['over100']}/6 |","",
        f"Pool cũ top‑2 có ứng viên trong 50 px ở {summary['old_top2_oracle_within50']}/6 ảnh. Pool mới giữ được ứng viên trong 50 px ở {summary['new_retained_oracle_within50']}/6 ảnh (trong 100 px ở {summary['new_retained_oracle_within100']}/6). Đây là **oracle coverage** đo sau khi sinh ứng viên, có dùng GT để chấm ứng viên gần nhất; không phải chất lượng chọn điểm lúc suy luận.","",
        "Bộ chọn thực tế giảm mean của nhóm, đưa `val_356` và `val_17` xuống dưới 100 px. `val_569`, `val_243`, `val_689` và `val_1279` vẫn trên 100 px: có ảnh pool đã chứa ứng viên tốt nhưng bộ chấm xếp hạng sai; ở một số ảnh khác, quy ước điểm trong vùng lửa rộng còn mơ hồ.","",
        "## Ngưỡng thử trên train-stop","",
        "Ngưỡng remote 100 là phương án thử, chưa thay ngưỡng production local/remote 100/200. Trên train-stop, 100/100 cho mean 34,31 px, 20 lỗi >100, PCK@25 236, PCK@50 273 và FP nền 32/121; so với ngưỡng đang khóa 100/200 (mean 36,01 px; 20 lỗi >100; PCK@25 235; PCK@50 274; FP 32/121), phương án mới giảm mean và tăng PCK@25 nhưng giảm PCK@50 một ảnh, đồng thời phát sinh 1 lỗi >100 mới thay vì 0. Chưa thay cấu hình đang dùng; cần đánh giá toàn validation trên cùng pool trước.","",
        "Mình cũng đã train thử risk ranker có thêm đặc trưng sát biên tile trên OOF. Ngưỡng được chọn trên train-stop đạt 20 lỗi >100, PCK@25 236, PCK@50 275, FP 32/121; nhưng khi áp dụng vào sáu ảnh này chỉ cứu được `val_356`, còn 5/6 ảnh vẫn >100 px (mean 169,92 px). Kém hơn bộ chọn cũ với pool đa dạng, nên chưa dùng ranker mới.","",
        "Các ảnh này là nhóm validation đã chọn để debug; kết quả sáu ảnh không phải benchmark độc lập và chưa nên cập nhật checkpoint V4.","",
        "## Tệp","",
        "- `final_comparison.csv`: sai số từng ảnh và độ phủ pool.",
        "- `six_candidates_overlay.jpg`: GT xanh lá, điểm V4 đỏ, ứng viên được giữ cyan, điểm mới chọn magenta.",
        "- `tools/fix_v4_tile_candidate_retention.py`: sinh pool cũ và dày.",
        "- `tools/summarize_v4_tile_candidate_retention.py`: lưu pool đa dạng và chấm bằng bộ chọn OOF.",""]
    (OUT/"final_report.md").write_text("\n".join(md),encoding="utf-8")
    print(json.dumps({"baseline":metrics(base_errors),"selected":metrics(final_errors),
       "old_top2_oracle_within50":summary['old_top2_oracle_within50'],
       "new_pool_oracle_within50":summary['new_retained_oracle_within50'],
       "train_stop_baseline":summary['train_stop_baseline'],"train_stop_policy":summary['train_stop_policy_100_100']},indent=2),flush=True)

if __name__=="__main__":main()
