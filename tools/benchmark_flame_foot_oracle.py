"""Measure validation oracle headroom for four BASE candidates on V4 boxes."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from benchmark_v4_consensus import candidate, crop_evidence, iou
from benchmark_v4_inference import DATA, ROOT, WEIGHTS

OUT = ROOT / "output/flame_foot_candidate_audit"
ABLATION = ROOT / "output/v4_inference_ablation.json"
PROBPOSE = ROOT / "output/v4_probpose/benchmark.json"
NAMES = ("v4", "crop", "flip", "probpose")
COLORS = {"gt":"#36eaa4","v4":"#ff5495","crop":"#61cfff","flip":"#ffcc66","probpose":"#cc9dff"}
MIN_IOU = .30


def label_box(name, size, target):
    w, h = size
    path = DATA / "val/labels" / (Path(name).stem + ".txt")
    lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
    assert len(lines) == 1 and len(lines[0]) == 8, name
    _, cx, cy, bw, bh, x, y, _ = map(float, lines[0])
    assert math.dist((x*w,y*h),target) < 1e-3, name
    return [(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h]


def box_iou(a, b):
    x1,y1,x2,y2 = a
    u1,v1,u2,v2 = b
    inter = max(0,min(x2,u2)-max(x1,u1))*max(0,min(y2,v2)-max(y1,v1))
    return inter / ((x2-x1)*(y2-y1)+(u2-u1)*(v2-v1)-inter)


def statistics(errors, total):
    e = np.asarray(errors)
    return {"n":len(e),"total":total,"mae":float(e.mean()) if len(e) else None,
            "p90":float(np.quantile(e,.9)) if len(e) else None,
            **{f"within{t}":int((e<=t).sum()) for t in (10,25,50)}}


def pick(rows):
    worst = sorted(rows,key=lambda r:-r["errors_px"]["v4"])[:12]
    used = {r["image"] for r in worst}
    gains = sorted([r for r in rows if r["image"] not in used],
                   key=lambda r:-(r["errors_px"]["v4"]-r["oracle_error_px"]))[:8]
    used |= {r["image"] for r in gains}
    rng = random.Random(20261105)
    sample = [r for small in (True,False) for r in rng.sample(
        [r for r in rows if r["small"]==small and r["image"] not in used],5)]
    return [{**r,"review_group":g} for group,g in ((worst,"largest V4 errors"),
            (gains,"largest other oracle gains"),(sample,"seeded sample")) for r in group]


def font(size):
    try:
        return ImageFont.truetype("arial.ttf",size)
    except OSError:
        return ImageFont.load_default()


def draw_sheet(rows, sheet_index):
    width, height = 390, 278
    canvas = Image.new("RGB",(width*5,height*2+38),"#101923")
    panel = ImageDraw.Draw(canvas)
    label, body = font(17), font(15)
    for i, row in enumerate(rows):
        x, y = width*(i%5),height*(i//5)
        pts = {"gt":row["gt_px"],**{k:p for k,p in row["points"].items() if p is not None}}
        boxes = [row["gt_box"],row["v4_box"]]
        with Image.open(DATA/"val/images"/row["image"]) as im:
            im = im.convert("RGB")
        xx = [p[0] for p in pts.values()] + [v for b in boxes for v in b[::2]]
        yy = [p[1] for p in pts.values()] + [v for b in boxes for v in b[1::2]]
        pad = max(25, .12*max(max(xx)-min(xx),max(yy)-min(yy)))
        left = max(0,math.floor(min(xx)-pad)); top = max(0,math.floor(min(yy)-pad))
        right = min(im.width,math.ceil(max(xx)+pad)); bottom = min(im.height,math.ceil(max(yy)+pad))
        view = im.crop((left,top,right,bottom))
        scale = min((width-16)/view.width,188/view.height)
        view = view.resize((max(1,round(view.width*scale)),max(1,round(view.height*scale))),Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(view)
        def local(point):
            return ((point[0]-left)*scale,(point[1]-top)*scale)
        for b, key in zip(boxes,("gt","v4")):
            draw.rectangle((*local(b[:2]),*local(b[2:])),outline=COLORS[key],width=2)
        # Hollow rings let overlapping predictions remain visible.
        for key,radius in zip(("v4","crop","flip","probpose","gt"),(10,8,6,4,2)):
            if key in pts:
                px,py = local(pts[key])
                draw.ellipse((px-radius,py-radius,px+radius,py+radius),outline=COLORS[key],width=2)
        canvas.paste(view,(x+(width-view.width)//2,y+29))
        panel.text((x+8,y+5),f"{row['image']}  IoU {row['gt_iou']:.2f}",font=label,fill="white")
        err = row["errors_px"]
        parts = [f"{k} {err[k]:.1f}" if err[k] is not None else f"{k} -" for k in NAMES]
        panel.text((x+8,y+225),"  |  ".join(parts),font=body,fill="#e6eef8")
        panel.text((x+8,y+247),f"best: {row['oracle_source']} {row['oracle_error_px']:.1f}px  |  {row['review_group']}",font=body,fill="#e6eef8")
    for j,k in enumerate(("gt",*NAMES)):
        panel.text((8+j*130,height*2+7),k,font=label,fill=COLORS[k])
    canvas.save(OUT/f"review_{sheet_index}.jpg",quality=92)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    previous = json.loads(ABLATION.read_text(encoding="utf-8"))
    orig = previous["validation"]["results"]["area"]["per_image"]
    old = json.loads(PROBPOSE.read_text(encoding="utf-8"))["validation"]["per_image"]
    prob = {r["image"]:r for r in old}
    positive = [r for r in orig if r["gt_px"] is not None]
    detected = [r for r in positive if r["selected"] is not None]
    assert set(prob)=={r["image"] for r in detected}
    assert all(math.dist(prob[r["image"]]["gt_px"],r["gt_px"])<1e-6 and
               math.dist(prob[r["image"]]["v4_px"],r["selected"]["point"])<1e-6 for r in detected)
    model = YOLO(str(WEIGHTS))
    views = crop_evidence(model,DATA/"val/images",{"area":detected},"validation oracle")
    rows = []
    for row in detected:
        name, target = row["image"],row["gt_px"]
        v4 = candidate(row)
        with Image.open(DATA/"val/images"/name) as im:
            gt_box = label_box(name,im.size,target)
        a,b = views[name,v4]
        p = prob[name]
        points = {"v4":v4.point,"crop":a.point if a and iou(v4,a)>=MIN_IOU else None,
                  "flip":b.point if b and iou(v4,b)>=MIN_IOU else None,
                  "probpose":p["probpose_px"]}
        errors = {key:math.dist(target,point) if point is not None else None for key,point in points.items()}
        source = min((k for k in NAMES if errors[k] is not None),key=errors.get)
        rows.append({"image":name,"small":row["small"],"gt_px":target,"gt_box":gt_box,
                     "v4_box":v4.box,"gt_iou":box_iou(v4.box,gt_box),"points":points,
                     "crop_match_iou":iou(v4,a) if a else None,"flip_match_iou":iou(v4,b) if b else None,
                     "errors_px":errors,"oracle_source":source,"oracle_error_px":errors[source]})
    total = len(positive)
    alternatives = {}
    for key in NAMES:
        paired = [r for r in rows if r["errors_px"][key] is not None]
        alternatives[key] = {"candidate":statistics([r["errors_px"][key] for r in paired],total),
                             "v4_same_images":statistics([r["errors_px"]["v4"] for r in paired],total)}
    def cohort(group):
        base = [r["errors_px"]["v4"] for r in group]
        oracle = [r["oracle_error_px"] for r in group]
        return {"v4":statistics(base,total),"oracle":statistics(oracle,total),
                "rescued_at25":sum(a>25>=b for a,b in zip(base,oracle)),
                "rescued_at50":sum(a>50>=b for a,b in zip(base,oracle)),
                "none_within25":sum(b>25 for b in oracle),"none_within50":sum(b>50 for b in oracle),
                "improved_at_least_5px":sum(a-b>=5 for a,b in zip(base,oracle))}
    audit = pick(rows)
    assert len(audit)==len({r["image"] for r in audit})==30
    report = {"settings":{"v4_box_selection":"area","crop_iou_min_to_v4":MIN_IOU,
                           "probpose":"cached point from same V4 box, no quality gate",
                           "oracle":"GT selects best of available points; upper bound on this candidate set",
                           "review_sample":"12 largest V4 errors, 8 largest remaining oracle gains, 10 seeded cases (5 small, 5 regular)"},
              "missing_v4":[r["image"] for r in positive if r["selected"] is None],
              "same_box_alternatives":alternatives,
              "v4_plus_probpose_oracle":statistics([min(r["errors_px"]["v4"],r["errors_px"]["probpose"]) for r in rows],total),
              "all":cohort(rows),"box_iou_ge_0_5":cohort([r for r in rows if r["gt_iou"]>=.5]),
              "box_iou_lt_0_5":cohort([r for r in rows if r["gt_iou"]<.5]),
              "per_image":rows,"review_images":[{"image":r["image"],"group":r["review_group"]} for r in audit]}
    (OUT/"benchmark.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    for start in range(0,len(audit),10):
        draw_sheet(audit[start:start+10],start//10+1)
    print(json.dumps({k:report[k] for k in ("missing_v4","all","box_iou_ge_0_5","box_iou_lt_0_5")}),flush=True)


if __name__ == "__main__":
    main()
