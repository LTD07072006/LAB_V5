"""Sinh trang HTML de duyet nhan sai.

Doc output/qa_test_all.csv, lay cac anh bi gan co, ve san box + keypoint,
xuat output/review/review.html (mo bang trinh duyet, khong can server).

Dung:
    python tools/make_review_page.py
"""
from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path

from PIL import Image

ROOT = Path("datasets/home-fire-dataset")
OUT = Path("output/review")
QA = Path("output/qa_test_all.csv")
FLAG = ("nghi_khong_co_lua", "nghi_nhan_vao_nguon_sang", "nghi_nhan_lech")

HTML = """<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8">
<title>Duyệt nhãn — FireGrounder</title>
<style>
:root{--bg:#fff;--fg:#1a1a1a;--mut:#6b7280;--line:#e5e7eb;--ok:#16a34a;--bad:#dc2626;--warn:#d97706}
*{box-sizing:border-box}
body{margin:0;font:14px/1.5 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--fg)}
header{position:sticky;top:0;z-index:9;background:#fff;border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
h1{font-size:15px;margin:0;font-weight:600}
.bar{flex:1;height:6px;background:#eee;border-radius:3px;overflow:hidden;min-width:120px}
.bar>i{display:block;height:100%;background:var(--ok);width:0}
button{font:inherit;padding:5px 10px;border:1px solid var(--line);background:#fff;border-radius:6px;cursor:pointer}
button:hover{background:#f3f4f6}
button.primary{background:#111;color:#fff;border-color:#111}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px;padding:16px}
.card{border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#fff}
.card.done{opacity:.45}
.card .img{position:relative;background:#111}
.card canvas{display:block;width:100%;height:auto}
.card .meta{padding:7px 9px;display:flex;justify-content:space-between;align-items:center;gap:6px;font-size:12px}
.tag{padding:1px 6px;border-radius:4px;font-size:11px;background:#f3f4f6;color:var(--mut)}
.tag.NOFIRE{background:#fee2e2;color:#991b1b}
.tag.LIGHT{background:#fef3c7;color:#92400e}
.tag.LEAN{background:#e0e7ff;color:#3730a3}
.acts{display:flex;gap:5px;padding:0 9px 9px}
.acts button{flex:1;padding:4px 0;font-size:12px}
.acts .a{color:var(--ok)} .acts .b{color:var(--bad)} .acts .c{color:var(--warn)}
.card.pick-a{border-color:var(--ok);box-shadow:0 0 0 2px #16a34a33}
.card.pick-b{border-color:var(--bad);box-shadow:0 0 0 2px #dc262633}
.card.pick-c{border-color:var(--warn);box-shadow:0 0 0 2px #d9770633}
dialog{border:0;padding:0;background:#111;max-width:96vw;max-height:96vh}
dialog img{display:block;max-width:96vw;max-height:96vh}
</style></head><body>
<header>
  <h1>Duyệt nhãn</h1>
  <div class="bar"><i id="pb"></i></div>
  <span id="cnt" style="color:var(--mut);font-size:12px"></span>
  <button onclick="setFilter('all')">Tất cả</button>
  <button onclick="setFilter('todo')">Chưa duyệt</button>
  <button class="primary" onclick="exportCsv()">Xuất CSV</button>
</header>
<div id="grid"></div>
<dialog id="dlg" onclick="this.close()"><img id="big"></dialog>
<script>
const DATA = __DATA__;
const KEY = "fg_review_v1";
let state = JSON.parse(localStorage.getItem(KEY) || "{}");
let filter = "all";

function save(){ localStorage.setItem(KEY, JSON.stringify(state)); paint(); }
function setFilter(f){ filter=f; paint(); }

function paint(){
  const g = document.getElementById("grid");
  g.innerHTML = "";
  let done=0;
  DATA.forEach((d,i)=>{
    if(state[d.file]) done++;
    if(filter==="todo" && state[d.file]) return;
    const c=document.createElement("div");
    c.className="card"+(state[d.file]?" done":"")+(state[d.file]==="a"?" pick-a":state[d.file]==="b"?" pick-b":state[d.file]==="c"?" pick-c":"");
    c.innerHTML = `<div class="img"><canvas width="640" height="360" data-i="${i}"></canvas></div>
      <div class="meta"><b>${d.stem}</b><span class="tag ${d.tag}">${d.tag}</span></div>
      <div class="acts">
        <button class="a" onclick="mark(${i},'a')">Đúng</button>
        <button class="b" onclick="mark(${i},'b')">Nhãn sai</button>
        <button class="c" onclick="mark(${i},'c')">Không có lửa</button>
      </div>`;
    g.appendChild(c);
    const cv=c.querySelector("canvas");
    cv.onclick=()=>{document.getElementById("big").src=d.img;document.getElementById("dlg").showModal();};
    draw(cv,d);
  });
  const p = DATA.length? done/DATA.length*100 : 0;
  document.getElementById("pb").style.width=p+"%";
  document.getElementById("cnt").textContent=`${done}/${DATA.length} đã duyệt`;
}

function mark(i,v){ state[DATA[i].file]=v; save(); }

function draw(cv,d){
  const ctx=cv.getContext("2d");
  const img=new Image();
  img.onload=()=>{
    const s=Math.min(640/img.width,360/img.height);
    const w=img.width*s,h=img.height*s;
    cv.width=w; cv.height=h;
    ctx.drawImage(img,0,0,w,h);
    if(d.box){
      const [cx,cy,bw,bh,kx,ky]=d.box;
      ctx.strokeStyle="#facc15"; ctx.lineWidth=2;
      ctx.strokeRect((cx-bw/2)*w,(cy-bh/2)*h,bw*w,bh*h);
      const px=kx*w, py=ky*h, r=7;
      ctx.strokeStyle="#22c55e"; ctx.lineWidth=2.5;
      ctx.beginPath(); ctx.arc(px,py,r,0,7); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(px-r*2,py); ctx.lineTo(px+r*2,py);
      ctx.moveTo(px,py-r*2); ctx.lineTo(px,py+r*2); ctx.stroke();
    }
  };
  img.src=d.img;
}

function exportCsv(){
  const rows=[["file","verdict","quyet_dinh"]];
  DATA.forEach(d=>{ if(state[d.file]) rows.push([d.file,d.tag,state[d.file]]); });
  const csv=rows.map(r=>r.join(",")).join("\\n");
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob(["\\ufeff"+csv],{type:"text/csv"}));
  a.download="review_decisions.csv"; a.click();
}

paint();
</script></body></html>
"""


def main() -> None:
    rows = list(csv.DictReader(open(QA, encoding="utf-8-sig")))
    sel = [r for r in rows if r["verdict"] in FLAG]
    order = {"nghi_khong_co_lua": 0, "nghi_nhan_vao_nguon_sang": 1, "nghi_nhan_lech": 2}
    sel.sort(key=lambda r: (order[r["verdict"]], -float(r["rel_pct"] or 0)))

    data = []
    for r in sel:
        name = Path(r["file"]).name
        lbl = ROOT / "test" / "labels" / (Path(name).stem + ".txt")
        box = None
        lines = [l.split() for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            b = max(lines, key=lambda l: float(l[3]) * float(l[4]))
            box = [float(v) for v in b[1:7]]
        tag = {"nghi_khong_co_lua": "NOFIRE",
               "nghi_nhan_vao_nguon_sang": "LIGHT",
               "nghi_nhan_lech": "LEAN"}[r["verdict"]]
        # nhung base64 de file tu chua (preview server khong serve duoc duong dan tuong doi)
        im = Image.open(ROOT / "test" / "images" / name).convert("RGB")
        im.thumbnail((560, 560), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=76, optimize=True)
        uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

        data.append({"file": r["file"], "stem": Path(name).stem, "tag": tag,
                     "box": box, "img": uri})

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review.html").write_text(
        HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False)),
        encoding="utf-8")
    print(f"-> {OUT/'review.html'} ({len(data)} anh)")
    from collections import Counter
    print("  ", dict(Counter(d["tag"] for d in data)))


if __name__ == "__main__":
    main()
