import json
import os
import time
from pathlib import Path

import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
os.environ.setdefault("TORCH_HOME", "D:/LAB/.torch_cache")
os.environ.setdefault("HF_HOME", "D:/LAB/.hf_cache")

import numpy as np
import torch
from geocalib import GeoCalib


DATA_DIR = Path("D:/LAB/SAM_Experiment/working/synthetic_fire_3d_v3")
VAL_MAN = DATA_DIR / "val.jsonl"


def main():
    model = GeoCalib().to("cpu").eval()
    rows = [json.loads(l) for l in VAL_MAN.open("r", encoding="utf-8") if json.loads(l)["fire_visible"]]
    seen = set()
    pitch_errs, roll_errs, fx_errs, lats = [], [], [], []
    pitch_signed = []

    for r in rows:
        sc = r["scene_id"]
        if sc in seen:
            continue
        seen.add(sc)
        img_p = Path(r["image_path"])
        if not img_p.is_absolute():
            img_p = DATA_DIR / img_p
        fx_est = float(r["camera_estimated"]["K"][0][0])
        t0 = time.perf_counter()
        img = model.load_image(str(img_p)).to("cpu")
        with torch.no_grad():
            res = model.calibrate(img, priors={"focal": torch.tensor([fx_est], dtype=torch.float32)})
        lats.append((time.perf_counter() - t0) * 1000.0)

        g = res["gravity"]
        cam = res["camera"]
        vec = g.vec3d.detach().cpu().numpy().reshape(3)
        rp_deg = torch.rad2deg(g.rp).detach().cpu().numpy().reshape(2)
        f_pred = float(cam.f.detach().cpu().numpy().reshape(-1)[0])

        n_gt = np.array(r["camera"]["R_world_to_camera"], dtype=np.float64)[:, 2]
        p_gt = float(np.rad2deg(np.arcsin(np.clip(-n_gt[2], -1.0, 1.0))))
        r_gt = float(np.rad2deg(np.arctan2(n_gt[0], -n_gt[1])))
        fx_gt = float(r["camera"]["K"][0][0])

        if len(seen) <= 5:
            print(
                f"{sc} | {lats[-1]:.0f}ms | gt(p={p_gt:.2f}, r={r_gt:.2f}, fx={fx_gt:.1f}) | "
                f"geo vec={np.round(vec, 4)} rp={np.round(rp_deg, 2)} f={f_pred:.1f}",
                flush=True,
            )

        # GeoCalib rp is (roll, pitch); check sign against p_gt!
        roll_g, pitch_g = float(rp_deg[0]), float(rp_deg[1])
        # Pick sign convention automatically? Print both signed values for first 5, use abs(pitch_g) vs p_gt
        pitch_errs.append(abs(abs(pitch_g) - p_gt))
        pitch_signed.append(pitch_g - p_gt)
        roll_errs.append(abs(roll_g - r_gt))
        fx_errs.append(abs(f_pred - fx_gt))

    print(
        f"\n[GeoCalib on {len(seen)} val scenes] avg={np.mean(lats):.0f}ms | "
        f"pitch_mae(|p|-p_gt)={np.mean(pitch_errs):.2f} deg (med={np.median(pitch_errs):.2f}) | "
        f"roll_mae={np.mean(roll_errs):.2f} deg | fx_mae={np.mean(fx_errs):.1f} px",
        flush=True,
    )


if __name__ == "__main__":
    main()
