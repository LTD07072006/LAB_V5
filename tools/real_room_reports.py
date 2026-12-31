"""Reporting (JSON, Vietnamese supplementary Markdown table, 2-panel PNG) for W4."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _fmt(val: Optional[float], digits: int = 3) -> str:
    if val is None:
        return "n/a"
    return f"{float(val):.{digits}f}"


def _fmt_xyz(xyz: Optional[List[float]]) -> str:
    if xyz is None:
        return "Không định vị được"
    return f"({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})"


def write_verification_json(out_path: str | Path, report: Dict[str, Any]) -> Path:
    """Write finite verification JSON report."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    return p


def write_supplementary_markdown(
    out_path: str | Path,
    report: Dict[str, Any],
    raw_comparison: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write Vietnamese Bảng phụ cho buổi đo phòng thật matching Plan Pages 2-3."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    c2 = report["calibrations"].get("2pt_floor")
    c4 = report["calibrations"].get("4pt_pnp")
    e2 = report["evaluations"].get("2pt_floor")
    e4 = report["evaluations"].get("4pt_pnp")
    primary_eval = e2 or e4
    if primary_eval is None:
        raise ValueError("Report contains neither 2pt_floor nor 4pt_pnp evaluation.")

    is_self_calib = bool(c4 and c4.get("self_calib"))
    sec1_title = (
        "## 1. Hiệu chuẩn nội tại & ngoại hướng từ mặt sàn (0 bàn cờ, 0 dây dọi)"
        if (c2 is None and is_self_calib)
        else "## 1. So sánh hiệu chuẩn ngoại hướng (2 dấu sàn vs 4 dấu sàn PnP)"
    )
    c4_label = (
        "Tự hiệu chuẩn sàn PnP (0 bàn cờ, 0 dây dọi)"
        if is_self_calib
        else "4+ dấu sàn PnP (Feng & Zhang 2025)"
    )

    lines: List[str] = [
        "# Bảng phụ kiểm chứng hình học phòng thật (Bước 4)",
        "",
        sec1_title,
        "",
        "| Phương pháp | Vị trí camera `C_w` (m) | Pitch (°) | Roll (°) | Reproj RMSE (px) | 3D Calib RMSE (m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if c2 is not None:
        lines.append(
            f"| 2 dấu sàn (Kế hoạch W4) | `{_fmt_xyz(c2['C_w'])}` | {_fmt(c2['pitch_deg'], 2)} | "
            f"{_fmt(c2['roll_deg'], 2)} | {_fmt(c2['reproj_rmse_px'], 2)} | {_fmt(c2['calib_3d_rmse_m'], 4)} |"
        )
    if c4 is not None:
        lines.append(
            f"| {c4_label} | `{_fmt_xyz(c4['C_w'])}` | {_fmt(c4['pitch_deg'], 2)} | "
            f"{_fmt(c4['roll_deg'], 2)} | {_fmt(c4['reproj_rmse_px'], 2)} | {_fmt(c4['calib_3d_rmse_m'], 4)} |"
        )

    if is_self_calib and c4 is not None:
        K_rep = report.get("K") or [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
        lines.extend(
            [
                "",
                f"- Nội tại tự khôi phục từ góc gạch sàn: `f = {_fmt(c4.get('self_calib_f_px'), 1)} px` "
                f"(`FOV_h = {_fmt(c4.get('self_calib_fov_h_deg'), 1)}°`), "
                f"`k1 = {_fmt(c4.get('self_calib_k1'), 4)}`, "
                f"`(cx, cy) = ({float(K_rep[0][2]):.1f}, {float(K_rep[1][2]):.1f})`.",
            ]
        )

    ext = report.get("extrinsic_comparison")
    if ext is not None:
        lines.extend(
            [
                "",
                f"- Chênh lệch 2-dấu vs PnP 4-dấu: `|Δpitch| = {ext['pitch_diff_deg']:.3f}°`, "
                f"`|Δroll| = {ext['roll_diff_deg']:.3f}°`, `||ΔC_w|| = {ext['cw_diff_m']:.4f} m`, "
                f"`|Δh| = {ext['height_diff_m']:.4f} m`.",
            ]
        )

    lines.extend(
        [
            "",
            "## 2. Bảng phụ từng dấu kiểm thử (chiếu với độ cao đo `z_đo` vs chiếu sàn `Z=0`)",
            "",
        ]
    )

    rows2 = {r["id"]: r for r in e2["per_marker"]} if e2 is not None else {}
    rows4 = {r["id"]: r for r in e4["per_marker"]} if e4 is not None else {}

    if e2 is not None:
        lines.extend(
            [
                "| Dấu | Mặt đỡ | `z_đo` (m) | Toạ độ đo bằng thước (m) | Tính 2-dấu (m) | Sai số 2-dấu (m) | Tính PnP 4-dấu (m) | Sai số PnP (m) | Chiếu sàn `Z=0` (m) | Sai số `Z=0` (m) |",
                "|---|---|---:|---|---|---:|---|---:|---|---:|",
            ]
        )
        for r in primary_eval["per_marker"]:
            mid = r["id"]
            r2 = rows2.get(mid)
            r4 = rows4.get(mid)
            c2_xyz = _fmt_xyz(r2["pred_xyz_m"]) if r2 else "—"
            c2_err = _fmt(r2["err_3d_m"], 4) if r2 else "—"
            c4_xyz = _fmt_xyz(r4["pred_xyz_m"]) if r4 else "—"
            c4_err = _fmt(r4["err_3d_m"], 4) if r4 else "—"
            fb_src = r2 or r4
            fb_xyz = _fmt_xyz(fb_src["floor_baseline_xyz_m"]) if fb_src else "—"
            fb_err = _fmt(fb_src["floor_baseline_err_3d_m"], 4) if fb_src else "—"
            lines.append(
                f"| `{mid}` | {r['surface_label']} ({r['surface_group']}) | {_fmt(r['z_meas_m'], 2)} | "
                f"`{_fmt_xyz(r['gt_xyz_m'])}` | `{c2_xyz}` | {c2_err} | `{c4_xyz}` | {c4_err} | "
                f"`{fb_xyz}` | {fb_err} |"
            )
    else:
        pnp_col = "Tính PnP tự hiệu chuẩn (m)" if is_self_calib else "Tính PnP 4-dấu (m)"
        lines.extend(
            [
                f"| Dấu | Mặt đỡ | `z_đo` (m) | Toạ độ đo bằng thước (m) | {pnp_col} | Sai số PnP (m) | Chiếu sàn `Z=0` (m) | Sai số `Z=0` (m) |",
                "|---|---|---:|---|---|---:|---|---:|",
            ]
        )
        for r in primary_eval["per_marker"]:
            mid = r["id"]
            r4 = rows4.get(mid)
            c4_xyz = _fmt_xyz(r4["pred_xyz_m"]) if r4 else "—"
            c4_err = _fmt(r4["err_3d_m"], 4) if r4 else "—"
            fb_xyz = _fmt_xyz(r4["floor_baseline_xyz_m"]) if r4 else "—"
            fb_err = _fmt(r4["floor_baseline_err_3d_m"], 4) if r4 else "—"
            lines.append(
                f"| `{mid}` | {r['surface_label']} ({r['surface_group']}) | {_fmt(r['z_meas_m'], 2)} | "
                f"`{_fmt_xyz(r['gt_xyz_m'])}` | `{c4_xyz}` | {c4_err} | "
                f"`{fb_xyz}` | {fb_err} |"
            )

    lines.extend(
        [
            "",
            "## 3. Tổng hợp sai số theo nhóm (cùng tập giao chung `N_common`)",
            "",
            "| Nhóm dấu | Cách tính | Định vị được / Tổng | Độ phủ (%) | MAE (m) | Median (m) | P95 (m) | Max (m) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    pnp_summary_label = (
        "Chiếu mặt đỡ (tự hiệu chuẩn sàn PnP)" if is_self_calib else "Chiếu mặt đỡ (4 dấu PnP)"
    )
    group_labels = {"floor": "Sàn", "elevated": "Bàn/kệ", "all": "Tất cả"}
    common = report.get("common_comparison") or {}
    for gkey, glabel in group_labels.items():
        if gkey in common:
            cg = common[gkey]
            for mkey, mlabel in (
                ("2pt_floor", "Chiếu mặt đỡ (2 dấu sàn)"),
                ("4pt_pnp", pnp_summary_label),
                ("floor_Z0_baseline", "Chiếu sàn `Z=0` (đối chứng)"),
            ):
                if mkey not in cg:
                    continue
                st = cg[mkey]
                lines.append(
                    f"| {glabel} (`N_common={cg['n_common']}/{cg['n_total']}`) | {mlabel} | "
                    f"{st['n_localized']}/{st['n']} | {_fmt(st['coverage_pct'], 1)} | "
                    f"{_fmt(st['mae_m'], 4)} | {_fmt(st['median_m'], 4)} | "
                    f"{_fmt(st['p95_m'], 4)} | {_fmt(st['max_m'], 4)} |"
                )

    if raw_comparison is not None:
        u_sum = raw_comparison["undistort_summary"]
        r_sum = raw_comparison["raw_summary"]
        m_lbl = str(raw_comparison.get("method_label", "2 dấu sàn"))
        lines.extend(
            [
                "",
                "## 4. Ảnh hưởng của khử méo ống kính (`cv2.undistort` vs ảnh méo gốc)",
                "",
                "| Cấu hình ảnh | Phương pháp | MAE toàn bộ (m) | MAE Sàn (m) | MAE Bàn/kệ (m) | Max (m) |",
                "|---|---|---:|---:|---:|---:|",
                f"| Có `cv2.undistort` | {m_lbl} | {_fmt(u_sum['all']['mae_m'], 4)} | "
                f"{_fmt(u_sum['floor']['mae_m'], 4)} | {_fmt(u_sum['elevated']['mae_m'], 4)} | {_fmt(u_sum['all']['max_m'], 4)} |",
                f"| Không khử méo (raw) | {m_lbl} | {_fmt(r_sum['all']['mae_m'], 4)} | "
                f"{_fmt(r_sum['floor']['mae_m'], 4)} | {_fmt(r_sum['elevated']['mae_m'], 4)} | {_fmt(r_sum['all']['max_m'], 4)} |",
            ]
        )

    hbg_evals = report.get("hbg_evaluations")
    if hbg_evals:
        lines.extend(
            [
                "",
                "## 5. Định vị 3D tự động không cần z_đo bằng 1-Shot H_bg & Ellipsoid Conformal 3D (95%)",
                "",
                "### 5a. Tổng hợp theo backend H_bg",
                "",
                "| Backend | Align mode | Inlier sàn (%) | MAE 3D Tất cả (m) | MAE 3D Sàn (m) | MAE 3D Bàn/kệ (m) | MAE `H_bg` (m) | Acc phân lớp (%) | Phủ Conformal (%) | Thể tích TB (m³) | Thời gian 1-shot (s) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        calib_notes: List[str] = []
        for bname, he in hbg_evals.items():
            pq = he.get("prior_quality") or {}
            sm = he.get("summary") or {}
            hm = he.get("h_bg_mae_m") or {}
            cs = he.get("conformal_summary") or {}
            inl_pct = (100.0 * float(pq["floor_inlier_ratio"])) if pq.get("floor_inlier_ratio") is not None else None
            lines.append(
                f"| `{bname}` | `{pq.get('alignment_mode', 'n/a')}` | {_fmt(inl_pct, 1)} | "
                f"{_fmt((sm.get('all') or {}).get('mae_m'), 4)} | "
                f"{_fmt((sm.get('floor') or {}).get('mae_m'), 4)} | "
                f"{_fmt((sm.get('elevated') or {}).get('mae_m'), 4)} | "
                f"{_fmt(hm.get('all'), 4)} | {_fmt(he.get('elev_cls_acc_pct'), 1)} | "
                f"{_fmt(cs.get('coverage_pct'), 1)} | {_fmt(cs.get('mean_volume_m3'), 4)} | "
                f"{_fmt(pq.get('infer_time_sec'), 2)} |"
            )
            calib_notes.append(
                f"`{bname}`: σ_pitch={_fmt(he.get('calib_std_pitch_deg'), 3)}°, "
                f"σ_roll={_fmt(he.get('calib_std_roll_deg'), 3)}°, "
                f"σ_h={_fmt(he.get('calib_std_h_m'), 4)} m, "
                f"conformal=`{he.get('conformal_file', 'n/a')}`"
            )

        for bname, he in hbg_evals.items():
            lines.extend(
                [
                    "",
                    f"### 5b. Chi tiết từng dấu — `{bname}`",
                    "",
                    "| Dấu | Nhóm | `z_đo` (m) | `H_bg` (m) | `|ΔH_bg|` (m) | Nguồn Branch 1A | Sai số 3D (m) | Nhóm Conformal | Trong Ellipsoid? | Thể tích (m³) |",
                    "|---|---|---:|---:|---:|---|---:|---|---:|---:|",
                ]
            )
            for row in he.get("per_marker") or []:
                hit_val = row.get("conformal_hit")
                hit_txt = "Có" if hit_val is True else ("Không" if hit_val is False else "n/a")
                lines.append(
                    f"| `{row['id']}` | {row.get('surface_group', 'n/a')} | {_fmt(row.get('z_meas_m'), 2)} | "
                    f"{_fmt(row.get('z_elev_hbg_m'), 3)} | {_fmt(row.get('abs_h_bg_err_m'), 3)} | "
                    f"`{row.get('source', 'n/a')}` | {_fmt(row.get('err_3d_hbg_m'), 4)} | "
                    f"`{row.get('stratum_3bin') or 'n/a'}` | {hit_txt} | "
                    f"{_fmt(row.get('conformal_volume_m3'), 4)} |"
                )

        if calib_notes:
            lines.extend(["", f"- *Độ bất định hiệu chuẩn (`calib_cov` 3×3)*: " + "; ".join(calib_notes) + "."])

    fire4 = report.get("fire_frame_4layer")
    if fire4:
        lines.extend(
            [
                "",
                "## 6. Kiểm chứng trọn bộ 4 Tầng trên ảnh lửa thật (--fire-image)",
                "",
                f"- Model Tầng 1: `{fire4.get('layer1_onnx', 'n/a')}`, Conformal: `{fire4.get('conformal_file', 'n/a')}`, "
                f"có `H_bg`: `{'Có' if fire4.get('has_elevation_prior') else 'Không'}`, "
                f"thời gian xử lý: {_fmt(fire4.get('infer_ms'), 1)} ms, "
                f"số track: {int(fire4.get('n_tracks', 0))}.",
                "",
                "| Track | Route | Alert | Conf | Keypoint (u, v) | Toạ độ 3D (m) | Nguồn | `z_elev` (m) | Sai số 3D (m) | Sai số `Z=0` (m) | Trong Ellipsoid? |",
                "|---:|---|---:|---:|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for tr in fire4.get("tracks") or []:
            kpt = tr.get("kpt_uv")
            kpt_txt = f"({kpt[0]:.1f}, {kpt[1]:.1f})" if kpt else "n/a"
            hit_val = tr.get("conformal_hit")
            hit_txt = "Có" if hit_val is True else ("Không" if hit_val is False else "n/a")
            lines.append(
                f"| {int(tr.get('track_id', 0))} | `{tr.get('route', 'n/a')}` | "
                f"{'Có' if tr.get('alert') else 'Không'} | {_fmt(tr.get('conf'), 3)} | "
                f"`{kpt_txt}` | `{_fmt_xyz(tr.get('xyz_world_m'))}` | `{tr.get('source') or 'n/a'}` | "
                f"{_fmt(tr.get('z_elev_m'), 3)} | {_fmt(tr.get('err_3d_m'), 4)} | "
                f"{_fmt(tr.get('err_3d_floor_Z0_m'), 4)} | {hit_txt} |"
            )

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def render_markers_overlay_png(
    out_path: str | Path,
    img_undist_bgr: np.ndarray,
    report: Dict[str, Any],
) -> Path:
    """Render 2-panel verification overlay: undistorted room image + top-down (X_w, Y_w) floorplan."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    c2 = report["calibrations"].get("2pt_floor")
    c4 = report["calibrations"].get("4pt_pnp")
    e2 = report["evaluations"].get("2pt_floor")
    e4 = report["evaluations"].get("4pt_pnp")
    primary_cal = c2 or c4
    primary_eval = e2 or e4
    if primary_cal is None or primary_eval is None:
        raise ValueError("Cannot render overlay without calibration and evaluation results.")

    fig, (ax_img, ax_map) = plt.subplots(1, 2, figsize=(16.5, 7.2), constrained_layout=True)

    # Left panel: Undistorted image view
    rgb = cv2.cvtColor(img_undist_bgr, cv2.COLOR_BGR2RGB)
    ax_img.imshow(rgb)
    calib_pts = np.array([m["uv_px"] for m in report["calib_markers"]], dtype=np.float64)
    if calib_pts.size:
        ax_img.scatter(
            calib_pts[:, 0], calib_pts[:, 1], marker="s", s=70, facecolors="none",
            edgecolors="#FFD700", linewidths=2.0, label="Dấu hiệu chuẩn (sàn)"
        )
        for idx, m in enumerate(report["calib_markers"]):
            dy_off = -14 if idx % 2 == 0 else 18
            ax_img.annotate(
                m["id"], (m["uv_px"][0], m["uv_px"][1]),
                xytext=(8, dy_off), textcoords="offset points",
                color="#FFD700", fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65, lw=0),
            )

    t_rows = primary_eval["per_marker"]
    t_uv = np.array([r["uv_undist"] for r in t_rows], dtype=np.float64)
    rep_uv = np.array([r["gt_reproj_uv"] for r in t_rows], dtype=np.float64)
    ax_img.scatter(t_uv[:, 0], t_uv[:, 1], c="#00FF66", s=55, label="Tâm bấm kiểm thử", zorder=4)
    ax_img.scatter(rep_uv[:, 0], rep_uv[:, 1], c="#00E5FF", marker="x", s=55, linewidths=1.8, label="Chiếu lại GT 3D", zorder=5)

    for idx, r in enumerate(t_rows):
        err_txt = _fmt(r["err_3d_m"], 2) if r["localized"] else "n/a"
        dy_off = -16 if idx % 2 == 0 else 16
        ax_img.annotate(
            f"{r['id']} ({err_txt}m)",
            (r["uv_undist"][0], r["uv_undist"][1]),
            xytext=(8, dy_off), textcoords="offset points",
            color="#FFFFFF", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.15", fc="#111111", alpha=0.72, lw=0),
        )

    ax_img.set_title("Ảnh phòng đã khử méo (cv2.undistort)", fontsize=12)
    ax_img.legend(loc="lower left", fontsize=8.5, framealpha=0.85)
    ax_img.axis("off")

    # Right panel: Top-down (X_w, Y_w) floorplan
    cw = np.asarray(primary_cal["C_w"], dtype=np.float64)
    R_wc = np.asarray(primary_cal["R_w_from_c"], dtype=np.float64)
    opt_xy = (R_wc @ np.array([0.0, 0.0, 1.0], dtype=np.float64))[:2]
    nrm = float(np.linalg.norm(opt_xy))
    if nrm > 1e-6:
        opt_xy = opt_xy / nrm
    ax_map.scatter([cw[0]], [cw[1]], marker="^", s=130, c="#111111", label="Camera C_w", zorder=6)
    ax_map.arrow(cw[0], cw[1], 0.9 * opt_xy[0], 0.9 * opt_xy[1], head_width=0.12, fc="#111111", ec="#111111", zorder=6)

    c_gt = np.array([m["gt_xyz_m"] for m in report["calib_markers"]], dtype=np.float64)
    if c_gt.size:
        med_cx = float(np.median(c_gt[:, 0]))
        ax_map.scatter(c_gt[:, 0], c_gt[:, 1], marker="s", s=70, c="#E6B800", edgecolors="#333333", label="Dấu hiệu chuẩn", zorder=4)
        for m in report["calib_markers"]:
            mx, my = float(m["gt_xyz_m"][0]), float(m["gt_xyz_m"][1])
            left_side = mx < med_cx
            ax_map.annotate(
                m["id"],
                (mx, my),
                xytext=(-8 if left_side else 8, -10),
                textcoords="offset points",
                ha="right" if left_side else "left",
                fontsize=8.5,
                fontweight="bold",
                color="#705200",
            )

    gt_pts = np.array([r["gt_xyz_m"] for r in t_rows], dtype=np.float64)
    ax_map.scatter(gt_pts[:, 0], gt_pts[:, 1], marker="o", s=75, c="#1B9E77", label="Đo thước (GT)", zorder=4)

    if e2 is not None:
        p2 = np.array([r["pred_xyz_m"] for r in e2["per_marker"] if r["localized"]], dtype=np.float64)
        if p2.size:
            ax_map.scatter(p2[:, 0], p2[:, 1], marker="+", s=100, c="#1F78B4", linewidths=2.0, label="2 dấu sàn", zorder=5)
    if e4 is not None:
        p4 = np.array([r["pred_xyz_m"] for r in e4["per_marker"] if r["localized"]], dtype=np.float64)
        if p4.size:
            p4_lbl = "Tự hiệu chuẩn sàn PnP" if (c4 and c4.get("self_calib")) else "4 dấu PnP"
            ax_map.scatter(p4[:, 0], p4[:, 1], marker="x", s=75, c="#D95F02", linewidths=1.8, label=p4_lbl, zorder=5)

    fb_label_added = False
    fb_pts: List[List[float]] = []
    for r in t_rows:
        if r["surface_group"] == "elevated" and r["floor_baseline_localized"] and r["floor_baseline_xyz_m"] is not None:
            fb = r["floor_baseline_xyz_m"]
            fb_pts.append([float(fb[0]), float(fb[1])])
            lbl = "Chiếu sàn Z=0 (lệch)" if not fb_label_added else None
            fb_label_added = True
            ax_map.scatter([fb[0]], [fb[1]], marker="D", s=45, c="#E31A1C", label=lbl, zorder=3)
            ax_map.plot([r["gt_xyz_m"][0], fb[0]], [r["gt_xyz_m"][1], fb[1]], linestyle="--", linewidth=1.1, color="#E31A1C", alpha=0.7)

    # Sort test markers by Y_w to alternate label sides cleanly without overlap
    sorted_t = sorted(enumerate(t_rows), key=lambda item: float(item[1]["gt_xyz_m"][1]))
    med_tx = float(np.median(gt_pts[:, 0])) if gt_pts.size else 0.0
    for order_i, (_, r) in enumerate(sorted_t):
        gx, gy = float(r["gt_xyz_m"][0]), float(r["gt_xyz_m"][1])
        is_left = (gx < med_tx) if abs(gx - med_tx) > 0.25 else (order_i % 2 == 0)
        dx_pt = -16 if is_left else 16
        dy_pt = -14 if (order_i % 2 == 0) else 12
        z_str = f"z={r['z_meas_m']:.2f}m" if r["z_meas_m"] > 0 else "sàn"
        ax_map.annotate(
            f"{r['id']} ({z_str})",
            (gx, gy),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            ha="right" if is_left else "left",
            fontsize=8.2,
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6),
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#cccccc", alpha=0.88, lw=0.6),
        )

    all_xy = [cw[:2]]
    if c_gt.size:
        all_xy.extend(c_gt[:, :2].tolist())
    all_xy.extend(gt_pts[:, :2].tolist())
    all_xy.extend(fb_pts)
    all_arr = np.asarray(all_xy, dtype=np.float64)
    xmin, ymin = float(np.min(all_arr[:, 0])), float(np.min(all_arr[:, 1]))
    xmax, ymax = float(np.max(all_arr[:, 0])), float(np.max(all_arr[:, 1]))
    ax_map.set_xlim(xmin - 2.2, xmax + 2.2)
    ax_map.set_ylim(ymin - 0.8, ymax + 2.2)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.grid(True, linestyle=":", alpha=0.5)
    ax_map.set_xlabel("X_w (m)")
    ax_map.set_ylabel("Y_w (m)")
    ax_map.set_title("Bản đồ mặt bằng phòng (X_w, Y_w) — Đối chiếu 2D→3D", fontsize=12)
    ax_map.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle("FireGrounder W4 — Kiểm chứng hình học dấu mốc phòng thật", fontsize=14, fontweight="bold")
    fig.savefig(str(p), dpi=250, bbox_inches="tight")
    plt.close(fig)
    return p
