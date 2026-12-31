"""CLI tool for FireGrounder-V3 Step 4: real-room camera marker geometry verification."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for p_str in (str(ROOT), str(HERE), str(ROOT / "models" / "Depth3D_Localizer")):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from cctv_geometry_3d import floor_normal_from_tilt  # noqa: E402
from real_room_calib_geom import (  # noqa: E402
    build_two_a4_floor_points,
    elevated_xyz_from_tile_corner,
    load_intrinsics_and_dist,
    run_verification_pipeline,
    save_intrinsics_json,
    self_calibrate_from_floor_plane,
    trilaterate_elevated_xy,
    undistort_image,
    validate_floor_quad_winding_uv,
)
from real_room_reports import (  # noqa: E402
    render_markers_overlay_png,
    write_supplementary_markdown,
    write_verification_json,
)

DEFAULT_OUT_DIR = ROOT / "experiments" / "cv_book_2d" / "output" / "real_room_verification"


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def generate_session_template(out_path: str | Path) -> Path:
    """Write an empty annotated JSON session template for real-room measurement."""
    template = {
        "intrinsics_path": "intrinsics.json",
        "image_path": "room_scene.jpg",
        "coords_are_undistorted": True,
        "camera_world_xyz_m": [0.0, 0.0, 2.45],
        "notes": "Goc toa do phong: san Z_w=0, truc +Z_w huong len. Do C_w, 4 dau san (2 cho 2-pt, >=4 cho PnP) va 6 dau kiem thu (3 san, 3 ban/ke).",
        "calib_markers": [
            {"id": "C1", "uv_px": [420.0, 560.0], "gt_xyz_m": [-0.80, 3.20, 0.0]},
            {"id": "C2", "uv_px": [860.0, 560.0], "gt_xyz_m": [1.10, 3.30, 0.0]},
            {"id": "C3", "uv_px": [380.0, 440.0], "gt_xyz_m": [-1.20, 4.90, 0.0]},
            {"id": "C4", "uv_px": [900.0, 440.0], "gt_xyz_m": [1.60, 5.10, 0.0]},
        ],
        "test_markers": [
            {"id": "T1", "surface_group": "floor", "surface_label": "Sàn", "uv_px": [540.0, 520.0], "gt_xyz_m": [-0.30, 3.80, 0.0], "z_meas_m": 0.0},
            {"id": "T2", "surface_group": "floor", "surface_label": "Sàn", "uv_px": [720.0, 470.0], "gt_xyz_m": [0.75, 4.45, 0.0], "z_meas_m": 0.0},
            {"id": "T3", "surface_group": "floor", "surface_label": "Sàn", "uv_px": [610.0, 410.0], "gt_xyz_m": [0.20, 5.60, 0.0], "z_meas_m": 0.0},
            {"id": "T4", "surface_group": "elevated", "surface_label": "Bàn", "uv_px": [500.0, 390.0], "gt_xyz_m": [-0.45, 4.10, 0.75], "z_meas_m": 0.75},
            {"id": "T5", "surface_group": "elevated", "surface_label": "Kệ", "uv_px": [790.0, 370.0], "gt_xyz_m": [1.05, 4.65, 0.90], "z_meas_m": 0.90},
            {"id": "T6", "surface_group": "elevated", "surface_label": "Tủ", "uv_px": [650.0, 290.0], "gt_xyz_m": [0.40, 5.30, 1.35], "z_meas_m": 1.35},
        ],
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(template, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def _compose_loupe_inset(
    img_bgr: np.ndarray,
    fx: float,
    fy: float,
    zoom: int,
    pts_full: Sequence[Sequence[float]] = (),
) -> np.ndarray:
    """Compose a pure-OpenCV nearest-neighbor magnifier loupe centered at full-res (fx, fy)."""
    if zoom == 4:
        half = 25  # 51x51 -> 204x204
    elif zoom == 8:
        half = 12  # 25x25 -> 200x200
    else:
        raise ValueError(f"Unsupported loupe zoom: {zoom} (expected 4 or 8)")

    h, w = img_bgr.shape[:2]
    ix = int(np.clip(round(fx), 0, max(0, w - 1)))
    iy = int(np.clip(round(fy), 0, max(0, h - 1)))
    x0, y0 = ix - half, iy - half
    x1, y1 = ix + half + 1, iy + half + 1

    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)

    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    patch = img_bgr[sy0:sy1, sx0:sx1]
    if pad_l or pad_t or pad_r or pad_b:
        patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REPLICATE)

    side = 2 * half + 1
    out_sz = side * zoom
    zoomed = cv2.resize(patch, (out_sz, out_sz), interpolation=cv2.INTER_NEAREST)

    # Small green dots for prior clicked points falling inside this patch
    for pt in pts_full:
        px_f, py_f = float(pt[0]), float(pt[1])
        lx = (px_f - x0) * zoom + (zoom // 2)
        ly = (py_f - y0) * zoom + (zoom // 2)
        if 0 <= lx < out_sz and 0 <= ly < out_sz:
            cv2.circle(zoomed, (int(round(lx)), int(round(ly))), max(2, zoom // 2), (0, 255, 0), -1)

    # 1-px cyan outer hairlines stopping outside the 1-px red center texel frame
    c0 = half * zoom
    c1 = c0 + zoom - 1
    cm = c0 + (zoom // 2)
    cyan = (255, 255, 0)
    red = (0, 0, 255)
    if c0 > 1:
        cv2.line(zoomed, (0, cm), (c0 - 1, cm), cyan, 1)
        cv2.line(zoomed, (c1 + 1, cm), (out_sz - 1, cm), cyan, 1)
        cv2.line(zoomed, (cm, 0), (cm, c0 - 1), cyan, 1)
        cv2.line(zoomed, (cm, c1 + 1), (cm, out_sz - 1), cyan, 1)
    cv2.rectangle(zoomed, (c0, c0), (c1, c1), red, 1)

    # 24-px dark footer displaying zoom & full-res pixel coords
    footer_h = 24
    footer = np.full((footer_h, out_sz, 3), 24, dtype=np.uint8)
    label_txt = f"{zoom}x  u={fx:.1f}, v={fy:.1f}"
    cv2.putText(footer, label_txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)

    inset = np.vstack([zoomed, footer])
    inset = cv2.copyMakeBorder(inset, 2, 2, 2, 2, borderType=cv2.BORDER_CONSTANT, value=cyan)
    return inset


def _paste_loupe_inset(
    vis: np.ndarray,
    inset: np.ndarray,
    mx: int,
    my: int,
    top_margin: int = 38,
    pad: int = 12,
) -> Tuple[int, int]:
    """Paste loupe inset in top-right (auto-flipping to top-left if cursor nears it)."""
    disp_h, disp_w = vis.shape[:2]
    inset_h, inset_w = inset.shape[:2]
    if disp_w < inset_w + 2 * pad or disp_h < top_margin + inset_h + pad:
        return (-1, -1)
    rx = disp_w - inset_w - pad
    ry = top_margin
    if mx >= rx - 32 and my <= ry + inset_h + 32:
        rx = pad
    if rx < 0 or ry < 0 or rx + inset_w > disp_w or ry + inset_h > disp_h:
        return (-1, -1)
    vis[ry : ry + inset_h, rx : rx + inset_w] = inset
    return (rx, ry)


def _click_points_interactive(
    img_bgr: np.ndarray,
    title: str,
    min_points: int,
    expected_labels: Optional[Sequence[str]] = None,
) -> List[List[float]]:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1280.0 / float(max(w, h)))
    disp_w = int(round(w * scale))
    disp_h = int(round(h * scale))
    base_vis = cv2.resize(img_bgr, (disp_w, disp_h)) if scale < 1.0 else img_bgr.copy()

    labels = [str(lb) for lb in expected_labels] if expected_labels is not None else None
    max_points = len(labels) if labels is not None else None
    if labels is not None:
        min_points = len(labels)

    pts_full: List[List[float]] = []
    zoom_cycle = (4, 8, 0)
    mouse_state: Dict[str, Any] = {
        "mx": disp_w // 2,
        "my": disp_h // 2,
        "fx": w / 2.0,
        "fy": h / 2.0,
        "zoom_idx": 0,
    }

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN):
            mouse_state["mx"] = int(x)
            mouse_state["my"] = int(y)
            mouse_state["fx"] = float(np.clip(float(x) / scale, 0.0, float(max(0, w - 1))))
            mouse_state["fy"] = float(np.clip(float(y) / scale, 0.0, float(max(0, h - 1))))
        if event == cv2.EVENT_LBUTTONDOWN:
            if max_points is not None and len(pts_full) >= max_points:
                return
            pts_full.append([float(mouse_state["fx"]), float(mouse_state["fy"])])

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, _on_mouse)

    try:
        while True:
            vis = base_vis.copy()
            for idx, pt in enumerate(pts_full):
                px, py = int(round(pt[0] * scale)), int(round(pt[1] * scale))
                tag = labels[idx] if (labels is not None and idx < len(labels)) else f"#{idx + 1}"
                cv2.circle(vis, (px, py), 6, (0, 255, 0), -1)
                cv2.putText(vis, tag, (px + 8, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)

            # Solid dark top HUD bar (0:34)
            cv2.rectangle(vis, (0, 0), (disp_w, 34), (24, 24, 24), -1)
            zoom = zoom_cycle[int(mouse_state["zoom_idx"])]
            z_txt = f"{zoom}x" if zoom > 0 else "off"
            if labels is not None:
                n_tot = len(labels)
                if len(pts_full) < n_tot:
                    next_lbl = labels[len(pts_full)]
                    msg = f"Next: {next_lbl} ({len(pts_full) + 1}/{n_tot}) | u=undo z=zoom({z_txt}) q=quit"
                else:
                    msg = f"All {n_tot}/{n_tot} clicked! Press Enter=done | u=undo z=zoom({z_txt})"
            else:
                msg = f"{title}: {len(pts_full)} pts | u=undo z=zoom({z_txt}) Enter=done(>={min_points}) q=quit"
            cv2.putText(vis, msg, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)

            if zoom in (4, 8):
                inset = _compose_loupe_inset(img_bgr, mouse_state["fx"], mouse_state["fy"], zoom, pts_full=pts_full)
                _paste_loupe_inset(vis, inset, int(mouse_state["mx"]), int(mouse_state["my"]))

            cv2.imshow(title, vis)
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt("User closed interactive window.")
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("u"), ord("U")) and pts_full:
                pts_full.pop()
            elif key in (ord("z"), ord("Z")):
                mouse_state["zoom_idx"] = (int(mouse_state["zoom_idx"]) + 1) % len(zoom_cycle)
            elif key in (13, 32) and len(pts_full) >= min_points:
                break
            elif key in (ord("q"), ord("Q"), 27):
                raise KeyboardInterrupt("User aborted interactive selection.")
    finally:
        try:
            cv2.destroyWindow(title)
        except cv2.error:
            pass
    return pts_full


def _prompt_floats(prompt_text: str, count: int) -> List[float]:
    while True:
        raw = input(prompt_text).strip().replace(",", " ")
        parts = [p for p in raw.split() if p]
        if len(parts) == count:
            try:
                return [float(v) for v in parts]
            except ValueError:
                pass
        print(f"  Vui long nhap dung {count} so hop le (cach nhau bang dau phay hoac khoang trang).")


def _prompt_floats_optional(prompt_text: str, count: int) -> Optional[List[float]]:
    while True:
        raw = input(prompt_text).strip()
        if not raw:
            return None
        parts = [p for p in raw.replace(",", " ").split() if p]
        if len(parts) == count:
            try:
                return [float(v) for v in parts]
            except ValueError:
                pass
        print(f"  Vui long nhap dung {count} so hoac nhan Enter de bo qua.")


def _prompt_floor_xy(label: str, tile_size_m: Optional[float]) -> List[float]:
    if tile_size_m is not None:
        idx_xy = _prompt_floats(
            f"  Chi so o gach (ix iy) cua {label} [buoc gach = {tile_size_m:.4f} m]: ",
            2,
        )
        xy = [idx_xy[0] * tile_size_m, idx_xy[1] * tile_size_m]
        print(f"    -> {label} = ({xy[0]:.4f}, {xy[1]:.4f}, 0.0000) m")
        return xy
    return _prompt_floats(f"  Toa do {label} tren san (X_w Y_w, Z=0, don vi m): ", 2)


def _prompt_anchor_xy(
    prompt_label: str,
    calib_lookup: Dict[str, List[float]],
    tile_size_m: Optional[float],
) -> List[float]:
    hint = (
        f"ma goc da bam (vd C1) hoac chi so o gach (ix iy)"
        if tile_size_m is not None
        else "ma goc da bam (vd C1) hoac toa do san (X Y, m)"
    )
    while True:
        raw = input(f"    {prompt_label} [{hint}]: ").strip()
        up = raw.upper()
        if up in calib_lookup:
            xy = calib_lookup[up]
            print(f"      -> Dung {up} = ({xy[0]:.4f}, {xy[1]:.4f}) m")
            return xy
        parts = [p for p in raw.replace(",", " ").split() if p]
        if len(parts) == 2:
            try:
                vals = [float(parts[0]), float(parts[1])]
                if tile_size_m is not None:
                    vals = [vals[0] * tile_size_m, vals[1] * tile_size_m]
                return vals
            except ValueError:
                pass
        print("      Nhap khong hop le. Hay nhap ma dau (vd C1) hoac dung 2 so.")


def run_interactive_session(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    """Run interactive OpenCV clicker (classic chessboard, fast tile, or 2-sheet A4 mode)."""
    if not args.image:
        raise ValueError("--interactive requires --image.")

    if args.tile_size_m is not None and args.two_a4_offset is not None:
        raise ValueError("Cannot specify both --tile-size-m and --two-a4-offset.")

    two_a4_mode = args.two_a4_offset is not None
    fast_mode = bool((args.fast_tile_calib or two_a4_mode) and not args.intrinsics)
    if not fast_mode and not args.intrinsics:
        raise ValueError("--interactive requires --intrinsics (or pass --fast-tile-calib / --two-a4-offset).")

    img_raw = cv2.imdecode(np.fromfile(str(args.image), np.uint8), cv2.IMREAD_COLOR)
    if img_raw is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    h, w = img_raw.shape[:2]

    tile_size_m = float(args.tile_size_m) if args.tile_size_m is not None else None
    if tile_size_m is not None and tile_size_m <= 0.0:
        raise ValueError(f"--tile-size-m must be > 0, got {tile_size_m}")

    two_a4_offset_m: Optional[List[float]] = None
    rect_size_m: Optional[List[float]] = None
    if args.rect_size_m is not None:
        rect_size_m = [float(args.rect_size_m[0]), float(args.rect_size_m[1])]

    if two_a4_mode:
        dx, dy = float(args.two_a4_offset[0]), float(args.two_a4_offset[1])
        two_a4_offset_m = [dx, dy]
        if math.hypot(dx, dy) < 1.0:
            print(
                f"  [Canh bao] Khoang cach 2 to A4 ({math.hypot(dx, dy):.3f} m) < 1.0 m; "
                "khuyen nghi >= 1.2 m de on dinh do sau & tieu cu."
            )

    if fast_mode:
        click_img = img_raw
        coords_undist = False
        if two_a4_mode:
            min_calib = 8
            calib_expected_labels: Optional[List[str]] = [f"C{i}" for i in range(1, 9)]
            calib_win = "1. Click 8 goc 2 to A4 (To 1: C1-C4 BL,BR,TR,TL; To 2: C5-C8)"
            print(f"=== CHE DO 2 TO A4 (--two-a4-offset {two_a4_offset_m[0]:.3f} {two_a4_offset_m[1]:.3f}, {args.a4_orientation}) ===")
        else:
            min_calib = 4
            calib_expected_labels = None
            calib_win = "1. Click >=6 (toi thieu 4) goc gach san hieu chuan [0 ban co]"
            print("=== CHE DO NHANH (--fast-tile-calib): 0 ban co, 0 day doi ===")
            if tile_size_m is not None:
                print(f"  Dang bat che do dem o gach: --tile-size-m = {tile_size_m:.4f} m")
    else:
        K, dist, _, _ = load_intrinsics_and_dist(args.intrinsics, dist_override=args.dist, target_size=(w, h))
        click_img = undistort_image(img_raw, K, dist)
        coords_undist = True
        min_calib = 2
        calib_expected_labels = None
        calib_win = "1. Click >=2 (khuyen nghi 4) dau san hieu chuan"

    print("Nhap toa do camera trong phong (X_w, Y_w, Z_w/chieu cao m) — nhan Enter de bo qua (tu giai bang PnP):")
    cam_xyz = _prompt_floats_optional("  camera_world_xyz (X Y Z) [Enter = auto PnP]: ", 3)

    calib_clicks = _click_points_interactive(click_img, calib_win, min_calib, expected_labels=calib_expected_labels)
    calib_markers: List[Dict[str, Any]] = []
    calib_lookup: Dict[str, List[float]] = {}

    if two_a4_mode and two_a4_offset_m is not None:
        if len(calib_clicks) != 8:
            raise ValueError(f"2-A4 mode requires exactly 8 calibration clicks, got {len(calib_clicks)}.")
        if not validate_floor_quad_winding_uv(calib_clicks[0:4]):
            raise ValueError(
                "Thu tu click To A4 #1 (C1-C4) bi nguoc/cheo! Hay bam theo chieu BL -> BR -> TR -> TL (nguoc chieu kim dong ho tren san)."
            )
        if not validate_floor_quad_winding_uv(calib_clicks[4:8]):
            raise ValueError(
                "Thu tu click To A4 #2 (C5-C8) bi nguoc/cheo! Hay bam theo chieu BL -> BR -> TR -> TL (nguoc chieu kim dong ho tren san)."
            )
        pts8 = build_two_a4_floor_points(
            two_a4_offset_m[0],
            two_a4_offset_m[1],
            orientation=args.a4_orientation,
            rect_wh_m=tuple(rect_size_m) if rect_size_m is not None else None,
        )
        for i, (uv, xyz) in enumerate(zip(calib_clicks, pts8), start=1):
            cid = f"C{i}"
            calib_markers.append({"id": cid, "uv_px": uv, "gt_xyz_m": xyz})
            calib_lookup[cid] = [xyz[0], xyz[1]]
            print(f"    -> {cid} = ({xyz[0]:.4f}, {xyz[1]:.4f}, 0.0000) m")
    else:
        for i, uv in enumerate(calib_clicks, start=1):
            cid = f"C{i}"
            xy = _prompt_floor_xy(f"dau hieu chuan {cid}", tile_size_m)
            calib_markers.append({"id": cid, "uv_px": uv, "gt_xyz_m": [xy[0], xy[1], 0.0]})
            calib_lookup[cid] = [xy[0], xy[1]]

    out_dir.mkdir(parents=True, exist_ok=True)
    if fast_mode:
        K_est, dist_est, cal_self = self_calibrate_from_floor_plane(
            calib_markers, (w, h), solve_k1=bool(args.solve_k1)
        )
        intr_self_path = save_intrinsics_json(
            out_dir / "intrinsics_self_calib.json",
            K_est,
            dist_est,
            (w, h),
            extra={
                "self_calibrated": True,
                "solve_k1": bool(args.solve_k1),
                "reproj_rmse_px": cal_self["reproj_rmse_px"],
                "calib_3d_rmse_m": cal_self["calib_3d_rmse_m"],
                "C_w_est": cal_self["C_w"],
                "pitch_deg_est": cal_self["pitch_deg"],
                "roll_deg_est": cal_self["roll_deg"],
            },
        )
        print(
            f"  [Self-Calib] f={cal_self['self_calib_f_px']:.1f} px (FOV_h={cal_self['self_calib_fov_h_deg']:.1f} deg), "
            f"k1={cal_self['self_calib_k1']:.4f}, C_w=({cal_self['C_w'][0]:.3f}, {cal_self['C_w'][1]:.3f}, {cal_self['C_w'][2]:.3f}) m, "
            f"reproj={cal_self['reproj_rmse_px']:.2f} px -> {intr_self_path.name}"
        )

    test_clicks = _click_points_interactive(click_img, "2. Click cac dau kiem thu (3 san, 3 ban/ke)", 1)
    test_markers: List[Dict[str, Any]] = []
    for i, uv in enumerate(test_clicks, start=1):
        tid = f"T{i}"
        grp_in = input(f"  Dau {tid} la 'floor' hay 'elevated'? [floor/elevated]: ").strip().lower()
        grp = "elevated" if grp_in.startswith("e") else "floor"
        lbl = input(f"  Nhan be mat {tid} (vd: San / Ban / Ke): ").strip() or ("Bàn/kệ" if grp == "elevated" else "Sàn")
        elev_input_mode: Optional[str] = None
        tile_index_xy: Optional[List[float]] = None
        if grp == "floor":
            xy = _prompt_floor_xy(f"dau kiem thu {tid}", tile_size_m)
            xyz = [xy[0], xy[1], 0.0]
            z_meas = 0.0
        else:
            default_mode = "0" if (tile_size_m is not None or fast_mode) else "1"
            mode_in = (
                input(
                    f"  Cach nhap toa do {tid}: "
                    "[0] Dat thang tren goc gach (ix iy z_do) — 0 thuoc xien, 0 day doi, "
                    "[1] Truc tiep (X Y Z), "
                    f"[2] Giao hoi 2 goc gach thuoc xien (0 day doi) [mac dinh {default_mode}]: "
                ).strip()
                or default_mode
            )
            if mode_in == "0":
                ts_use = tile_size_m
                if ts_use is None:
                    while True:
                        ts_use = _prompt_floats(f"    Buoc gach tile_size_m (m) cho {tid}: ", 1)[0]
                        if ts_use > 0.0:
                            break
                        print("    tile_size_m phai > 0.")
                ix, iy, z_meas = _prompt_floats(
                    f"    Nhap chi so goc gach & do cao (ix iy z_do) cho {tid} [buoc gach = {ts_use:.4f} m]: ",
                    3,
                )
                xyz = elevated_xyz_from_tile_corner(ix, iy, z_meas, ts_use)
                elev_input_mode = "tile_corner"
                tile_index_xy = [float(ix), float(iy)]
                print(f"    -> Goc gach {tid} = ({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}) m")
            elif mode_in == "2":
                elev_input_mode = "slant_trilateration"
                while True:
                    z_meas = _prompt_floats(f"    Do cao mat do z_do cua {tid} (m): ", 1)[0]
                    a_xy = _prompt_anchor_xy("Goc gach neo A", calib_lookup, tile_size_m)
                    b_xy = _prompt_anchor_xy("Goc gach neo B", calib_lookup, tile_size_m)
                    s12 = _prompt_floats("    Khoang cach thuoc xien tu A va B toi tam dau (s1 s2, m): ", 2)
                    side_in = input("    Phia giao hoi (+1 = huong +Y/trai A->B, -1 = nguoc lai) [mac dinh +1]: ").strip()
                    side = -1 if side_in.startswith("-") else 1
                    try:
                        px, py = trilaterate_elevated_xy(a_xy, b_xy, s12[0], s12[1], z_meas, side=side)
                        xyz = [px, py, z_meas]
                        print(f"    -> Giao hoi {tid} = ({px:.4f}, {py:.4f}, {z_meas:.4f}) m")
                        break
                    except ValueError as exc:
                        print(f"    [Loi giao hoi] {exc} — vui long nhap lai.")
            else:
                elev_input_mode = "direct_xyz"
                xyz = _prompt_floats(f"  Toa do thuoc do {tid} (X_w Y_w Z_w): ", 3)
                z_meas_in = _prompt_floats_optional(
                    f"  Do cao mat do z_do cua {tid} (m) [Enter = dung Z_w={xyz[2]:.3f}]: ", 1
                )
                z_meas = xyz[2] if z_meas_in is None else z_meas_in[0]

        entry: Dict[str, Any] = {
            "id": tid,
            "surface_group": grp,
            "surface_label": lbl,
            "uv_px": uv,
            "gt_xyz_m": xyz,
            "z_meas_m": z_meas,
        }
        if elev_input_mode is not None:
            entry["elev_input_mode"] = elev_input_mode
        if tile_index_xy is not None:
            entry["tile_index_xy"] = tile_index_xy
        test_markers.append(entry)

    session = {
        "intrinsics_path": None if fast_mode else str(Path(args.intrinsics).resolve()),
        "image_path": str(Path(args.image).resolve()),
        "fast_tile_calib": fast_mode,
        "solve_k1": bool(args.solve_k1),
        "tile_size_m": tile_size_m,
        "two_a4_offset_m": two_a4_offset_m,
        "a4_orientation": args.a4_orientation,
        "rect_size_m": rect_size_m,
        "coords_are_undistorted": coords_undist,
        "camera_world_xyz_m": cam_xyz,
        "calib_markers": calib_markers,
        "test_markers": test_markers,
    }
    sess_path = out_dir / "real_room_session.json"
    sess_path.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Da luu session: {sess_path}")
    return session


def generate_simple_markers_template(out_path: str | Path) -> Path:
    """Write a ready-to-parse 12-marker markers_simple.txt template."""
    lines = [
        "# FireGrounder W4 - markers_simple.txt template (UTF-8 / UTF-8-BOM safe)",
        "# Remove trailing [u v] to click points interactively with 4x/8x loupe (0 terminal prompts).",
        "tile_size_m = 0.600",
        "image = room_scene.jpg",
        "fast_tile_calib = true",
        "solve_k1 = true",
        "coords_are_undistorted = false",
        "# Optional: intrinsics = intrinsics.json",
        "# Optional: camera_xyz = 0.0 0.0 2.45",
        "",
        "# 6 floor calibration tile corners: <ID> <ix> <iy> [u v]",
        "C1 0 0",
        "C2 2 0",
        "C3 4 0",
        "C4 0 4",
        "C5 2 4",
        "C6 4 4",
        "",
        "# 3 floor test markers: <ID> floor <ix> <iy> [u v] [label=<text>]",
        "T1 floor 1 1 label=San",
        "T2 floor 3 2 label=San",
        "T3 floor 2 3 label=San",
        "",
        "# 1 elevated tile-corner test marker: <ID> elev <ix> <iy> <z_m> [u v] [label=<text>]",
        "T4 elev 1 2 0.750 label=Ban",
        "",
        "# 2 elevated slant-tape markers: <ID> elev_slant <z_m> <A> <B> <s1_m> <s2_m> <+1|-1> [u v] [label=<text>]",
        "# T5 target = (1.800, 1.500, 0.900) from C2(1.2,0) and C3(2.4,0), side=+1",
        "T5 elev_slant 0.900 C2 C3 1.8493 1.8493 +1 label=Ke",
        "# T6 target = (0.600, 1.400, 1.350) from C4(0.0,2.4) and C5(1.2,2.4), side=-1",
        "T6 elev_slant 1.350 C4 C5 1.7840 1.7840 -1 label=Tu",
        "",
    ]
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def _parse_bool_token(val: str) -> bool:
    low = val.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {val!r}")


def _is_float_token(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _extract_label_token(tokens: List[str]) -> Tuple[List[str], Optional[str]]:
    """Strip inline label=<text> token(s) from a marker line."""
    clean: List[str] = []
    label: Optional[str] = None
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.lower().startswith("label="):
            raw_lbl = t[len("label=") :]
            if raw_lbl.startswith('"') and not raw_lbl.endswith('"'):
                parts = [raw_lbl[1:]]
                i += 1
                while i < len(tokens):
                    cur = tokens[i]
                    if cur.endswith('"'):
                        parts.append(cur[:-1])
                        break
                    parts.append(cur)
                    i += 1
                label = " ".join(parts).strip()
            else:
                label = raw_lbl.strip('"').strip("'").replace("_", " ")
        else:
            clean.append(t)
        i += 1
    return clean, label


def parse_markers_simple_file(
    path: str | Path,
    cli_tile_size_m: Optional[float] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse markers_simple.txt (UTF-8-BOM safe) with two-pass anchor resolution."""
    p = Path(path)
    raw_lines = p.read_text(encoding="utf-8-sig").splitlines()

    meta: Dict[str, Any] = {}
    marker_lines: List[Tuple[int, str]] = []
    for lineno, raw in enumerate(raw_lines, start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" in line:
            key_part, val_part = line.split("=", 1)
            key_cand = key_part.strip().lower()
            if key_cand in (
                "tile_size_m",
                "image",
                "intrinsics",
                "camera_xyz",
                "fast_tile_calib",
                "solve_k1",
                "coords_are_undistorted",
                "two_a4_offset",
                "a4_orientation",
                "rect_size_m",
            ):
                val = val_part.strip()
                if key_cand == "tile_size_m":
                    ts = float(val)
                    if ts <= 0.0:
                        raise ValueError(f"Line {lineno}: tile_size_m must be > 0, got {ts}")
                    meta["tile_size_m"] = ts
                elif key_cand in ("image", "intrinsics"):
                    meta[key_cand] = val.strip('"').strip("'")
                elif key_cand == "camera_xyz":
                    nums = [float(x) for x in val.replace(",", " ").split()]
                    if len(nums) != 3:
                        raise ValueError(f"Line {lineno}: camera_xyz expects 3 numbers, got {nums}")
                    meta["camera_xyz"] = nums
                elif key_cand in ("fast_tile_calib", "solve_k1", "coords_are_undistorted"):
                    meta[key_cand] = _parse_bool_token(val)
                elif key_cand == "two_a4_offset":
                    nums = [float(x) for x in val.replace(",", " ").split()]
                    if len(nums) != 2:
                        raise ValueError(f"Line {lineno}: two_a4_offset expects 2 numbers, got {nums}")
                    meta["two_a4_offset"] = nums
                elif key_cand == "a4_orientation":
                    ori = val.lower()
                    if ori not in ("landscape", "portrait"):
                        raise ValueError(f"Line {lineno}: a4_orientation must be 'landscape' or 'portrait', got {val!r}")
                    meta["a4_orientation"] = ori
                elif key_cand == "rect_size_m":
                    nums = [float(x) for x in val.replace(",", " ").split()]
                    if len(nums) != 2:
                        raise ValueError(f"Line {lineno}: rect_size_m expects 2 numbers, got {nums}")
                    meta["rect_size_m"] = nums
                continue
        marker_lines.append((lineno, line))

    if cli_tile_size_m is not None:
        ts_cli = float(cli_tile_size_m)
        if ts_cli <= 0.0:
            raise ValueError(f"--tile-size-m must be > 0, got {ts_cli}")
        meta["tile_size_m"] = ts_cli
    tile_size_m: Optional[float] = meta.get("tile_size_m")

    calib_markers: List[Dict[str, Any]] = []
    calib_lookup: Dict[str, List[float]] = {}
    deferred_test: List[Tuple[int, List[str], Optional[str]]] = []

    # Pass 1: parse calibration markers and collect test marker lines
    for lineno, line in marker_lines:
        raw_toks = line.split()
        toks, lbl = _extract_label_token(raw_toks)
        if not toks:
            continue
        t0_low = toks[0].lower()
        is_explicit_calib = t0_low == "calib"
        is_implicit_calib = len(toks) in (3, 5) and _is_float_token(toks[1]) and _is_float_token(toks[2])
        if is_explicit_calib or is_implicit_calib:
            if is_explicit_calib:
                if len(toks) not in (4, 6):
                    raise ValueError(f"Line {lineno}: calib expects `calib <ID> <x> <y> [u v]`, got {toks}")
                cid, x_s, y_s = toks[1], toks[2], toks[3]
                uv_toks = toks[4:6] if len(toks) == 6 else None
            else:
                cid, x_s, y_s = toks[0], toks[1], toks[2]
                uv_toks = toks[3:5] if len(toks) == 5 else None
            x_v, y_v = float(x_s), float(y_s)
            if tile_size_m is not None:
                xy = [x_v * tile_size_m, y_v * tile_size_m]
                tile_idx: Optional[List[float]] = [x_v, y_v]
            else:
                xy = [x_v, y_v]
                tile_idx = None
            uv_px = [float(uv_toks[0]), float(uv_toks[1])] if uv_toks is not None else None
            c_entry: Dict[str, Any] = {
                "id": str(cid),
                "uv_px": uv_px,
                "gt_xyz_m": [xy[0], xy[1], 0.0],
            }
            if tile_idx is not None:
                c_entry["tile_index_xy"] = tile_idx
            calib_markers.append(c_entry)
            calib_lookup[str(cid).upper()] = [xy[0], xy[1]]
        else:
            deferred_test.append((lineno, toks, lbl))

    # Pass 2: parse test markers using populated calib_lookup
    test_markers: List[Dict[str, Any]] = []
    for lineno, toks, lbl in deferred_test:
        if len(toks) < 2:
            raise ValueError(f"Line {lineno}: invalid marker line {toks}")
        tid = str(toks[0])
        kind = toks[1].lower()
        if kind == "floor":
            if len(toks) not in (4, 6):
                raise ValueError(f"Line {lineno}: floor expects `<ID> floor <x> <y> [u v]`, got {toks}")
            x_v, y_v = float(toks[2]), float(toks[3])
            uv_px = [float(toks[4]), float(toks[5])] if len(toks) == 6 else None
            if tile_size_m is not None:
                xyz = [x_v * tile_size_m, y_v * tile_size_m, 0.0]
                t_idx: Optional[List[float]] = [x_v, y_v]
            else:
                xyz = [x_v, y_v, 0.0]
                t_idx = None
            t_entry: Dict[str, Any] = {
                "id": tid,
                "surface_group": "floor",
                "surface_label": lbl or "Sàn",
                "uv_px": uv_px,
                "gt_xyz_m": xyz,
                "z_meas_m": 0.0,
            }
            if t_idx is not None:
                t_entry["tile_index_xy"] = t_idx
            test_markers.append(t_entry)
        elif kind in ("elev", "elevated", "elev_m"):
            if len(toks) not in (5, 7):
                raise ValueError(f"Line {lineno}: {kind} expects `<ID> {kind} <x> <y> <z_m> [u v]`, got {toks}")
            x_v, y_v, z_m = float(toks[2]), float(toks[3]), float(toks[4])
            uv_px = [float(toks[5]), float(toks[6])] if len(toks) == 7 else None
            if kind != "elev_m" and tile_size_m is not None:
                xyz = elevated_xyz_from_tile_corner(x_v, y_v, z_m, tile_size_m)
                elev_mode = "tile_corner"
                t_idx = [x_v, y_v]
            else:
                xyz = [x_v, y_v, z_m]
                elev_mode = "direct_xyz"
                t_idx = None
            t_entry = {
                "id": tid,
                "surface_group": "elevated",
                "surface_label": lbl or "Bàn/kệ",
                "uv_px": uv_px,
                "gt_xyz_m": xyz,
                "z_meas_m": z_m,
                "elev_input_mode": elev_mode,
            }
            if t_idx is not None:
                t_entry["tile_index_xy"] = t_idx
            test_markers.append(t_entry)
        elif kind == "elev_slant":
            if len(toks) not in (8, 10):
                raise ValueError(
                    f"Line {lineno}: elev_slant expects `<ID> elev_slant <z_m> <A> <B> <s1_m> <s2_m> <+1|-1> [u v]`, got {toks}"
                )
            z_m = float(toks[2])
            a_ref, b_ref = toks[3].upper(), toks[4].upper()
            if a_ref not in calib_lookup:
                raise ValueError(f"Line {lineno}: unknown anchor {toks[3]!r} in calib_lookup {sorted(calib_lookup)}")
            if b_ref not in calib_lookup:
                raise ValueError(f"Line {lineno}: unknown anchor {toks[4]!r} in calib_lookup {sorted(calib_lookup)}")
            s1_m, s2_m = float(toks[5]), float(toks[6])
            side_tok = toks[7].strip()
            if side_tok not in ("+1", "1", "-1"):
                raise ValueError(f"Line {lineno}: side must be +1 or -1, got {toks[7]!r}")
            side = -1 if side_tok == "-1" else 1
            uv_px = [float(toks[8]), float(toks[9])] if len(toks) == 10 else None
            px, py = trilaterate_elevated_xy(calib_lookup[a_ref], calib_lookup[b_ref], s1_m, s2_m, z_m, side=side)
            test_markers.append(
                {
                    "id": tid,
                    "surface_group": "elevated",
                    "surface_label": lbl or "Bàn/kệ",
                    "uv_px": uv_px,
                    "gt_xyz_m": [px, py, z_m],
                    "z_meas_m": z_m,
                    "elev_input_mode": "slant_trilateration",
                }
            )
        else:
            raise ValueError(f"Line {lineno}: unsupported marker type {toks[1]!r}")

    return meta, calib_markers, test_markers


def run_markers_file_session(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    """Build session JSON from markers_simple.txt (headless if all uv_px present, click-only with loupe otherwise)."""
    meta, calib_markers, test_markers = parse_markers_simple_file(
        args.markers_file, cli_tile_size_m=args.tile_size_m
    )
    markers_dir = Path(args.markers_file).resolve().parent

    def _resolve_rel(raw_p: Optional[str]) -> Optional[str]:
        if not raw_p:
            return None
        pp = Path(raw_p)
        if not pp.is_absolute() and not pp.exists():
            cand = markers_dir / pp
            if cand.exists():
                return str(cand.resolve())
        return str(pp.resolve()) if pp.exists() else str(pp)

    img_path = _resolve_rel(args.image or meta.get("image"))
    if not img_path:
        raise ValueError("Missing image path: specify --image or `image = ...` in markers file.")
    intr_path = _resolve_rel(args.intrinsics or meta.get("intrinsics"))

    two_a4_offset = args.two_a4_offset or meta.get("two_a4_offset")
    two_a4_offset_m = [float(two_a4_offset[0]), float(two_a4_offset[1])] if two_a4_offset is not None else None
    a4_orientation = str(meta.get("a4_orientation", args.a4_orientation))
    rect_raw = args.rect_size_m or meta.get("rect_size_m")
    rect_size_m = [float(rect_raw[0]), float(rect_raw[1])] if rect_raw is not None else None

    fast_mode = bool(
        (args.fast_tile_calib or meta.get("fast_tile_calib", False) or two_a4_offset_m is not None or not intr_path)
        and not intr_path
    )
    solve_k1 = bool(args.solve_k1) if args.fast_tile_calib else bool(meta.get("solve_k1", args.solve_k1))
    coords_undist = bool(meta.get("coords_are_undistorted", not fast_mode))

    img_raw = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
    if img_raw is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    h, w = img_raw.shape[:2]

    missing_calib = [m for m in calib_markers if m.get("uv_px") is None]
    missing_test = [m for m in test_markers if m.get("uv_px") is None]

    if missing_calib or missing_test:
        if fast_mode:
            click_img = img_raw
        else:
            K_c, dist_c, _, _ = load_intrinsics_and_dist(intr_path, dist_override=args.dist, target_size=(w, h))
            click_img = undistort_image(img_raw, K_c, dist_c)
            coords_undist = True

        if missing_calib:
            c_labels = [str(m["id"]) for m in missing_calib]
            c_clicks = _click_points_interactive(
                click_img,
                "1. Click calibration markers",
                len(c_labels),
                expected_labels=c_labels,
            )
            for m, uv in zip(missing_calib, c_clicks):
                m["uv_px"] = uv
            if two_a4_offset_m is not None and len(calib_markers) == 8:
                if not validate_floor_quad_winding_uv([m["uv_px"] for m in calib_markers[0:4]]):
                    raise ValueError("Thu tu click To A4 #1 (C1-C4) bi nguoc/cheo!")
                if not validate_floor_quad_winding_uv([m["uv_px"] for m in calib_markers[4:8]]):
                    raise ValueError("Thu tu click To A4 #2 (C5-C8) bi nguoc/cheo!")

        if missing_test:
            t_labels = [str(m["id"]) for m in missing_test]
            t_clicks = _click_points_interactive(
                click_img,
                "2. Click test markers",
                len(t_labels),
                expected_labels=t_labels,
            )
            for m, uv in zip(missing_test, t_clicks):
                m["uv_px"] = uv

    out_dir.mkdir(parents=True, exist_ok=True)
    if fast_mode:
        K_est, dist_est, cal_self = self_calibrate_from_floor_plane(
            calib_markers, (w, h), solve_k1=solve_k1
        )
        intr_self_path = save_intrinsics_json(
            out_dir / "intrinsics_self_calib.json",
            K_est,
            dist_est,
            (w, h),
            extra={
                "self_calibrated": True,
                "solve_k1": solve_k1,
                "reproj_rmse_px": cal_self["reproj_rmse_px"],
                "calib_3d_rmse_m": cal_self["calib_3d_rmse_m"],
                "C_w_est": cal_self["C_w"],
                "pitch_deg_est": cal_self["pitch_deg"],
                "roll_deg_est": cal_self["roll_deg"],
            },
        )
        print(
            f"  [Self-Calib] f={cal_self['self_calib_f_px']:.1f} px (FOV_h={cal_self['self_calib_fov_h_deg']:.1f} deg), "
            f"k1={cal_self['self_calib_k1']:.4f}, C_w=({cal_self['C_w'][0]:.3f}, {cal_self['C_w'][1]:.3f}, {cal_self['C_w'][2]:.3f}) m, "
            f"reproj={cal_self['reproj_rmse_px']:.2f} px -> {intr_self_path.name}"
        )

    session = {
        "intrinsics_path": None if fast_mode else intr_path,
        "image_path": img_path,
        "fast_tile_calib": fast_mode,
        "solve_k1": solve_k1,
        "tile_size_m": meta.get("tile_size_m"),
        "two_a4_offset_m": two_a4_offset_m,
        "a4_orientation": a4_orientation,
        "rect_size_m": rect_size_m,
        "coords_are_undistorted": coords_undist,
        "camera_world_xyz_m": meta.get("camera_xyz"),
        "calib_markers": calib_markers,
        "test_markers": test_markers,
    }
    sess_path = out_dir / "real_room_session.json"
    sess_path.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Da luu session: {sess_path}")
    return session


def _build_camera_extrinsics(C_w: np.ndarray, pitch_deg: float, roll_deg: float, yaw_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_cam = floor_normal_from_tilt(pitch_deg, roll_deg)
    u_z = n_cam / np.linalg.norm(n_cam)
    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u_x = ex - float(np.dot(ex, u_z)) * u_z
    u_x /= np.linalg.norm(u_x)
    u_y = np.cross(u_z, u_x)
    R0 = np.vstack([u_x, u_y, u_z])
    yr = math.radians(yaw_deg)
    Rz = np.array([[math.cos(yr), -math.sin(yr), 0.0], [math.sin(yr), math.cos(yr), 0.0], [0.0, 0.0, 1.0]])
    R_w_from_c = Rz @ R0
    R_cw = R_w_from_c.T
    t_cw = -R_cw @ C_w
    return R_cw, t_cw, R_w_from_c


def _draw_synthetic_room_distorted(
    W: int,
    H: int,
    K: np.ndarray,
    dist: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    calib_pts: Sequence[Dict[str, Any]],
    test_pts: Sequence[Dict[str, Any]],
) -> np.ndarray:
    """Render synthetic indoor room canvas and warp cleanly into radially distorted raw image."""
    clean = np.full((H, W, 3), 232, dtype=np.uint8)
    rvec, _ = cv2.Rodrigues(R_cw)

    def _proj(pts: np.ndarray, d_vec: Optional[np.ndarray]) -> np.ndarray:
        out, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), rvec, t_cw, K, d_vec)
        return out.reshape(-1, 2)

    # Floor perspective grid (Z=0)
    for x in np.linspace(-2.5, 4.5, 15):
        p = _proj(np.array([[x, 2.0, 0.0], [x, 8.0, 0.0]]), None)
        cv2.line(clean, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), (195, 195, 195), 1)
    for y in np.linspace(2.0, 8.0, 13):
        p = _proj(np.array([[-2.5, y, 0.0], [4.5, y, 0.0]]), None)
        cv2.line(clean, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), (195, 195, 195), 1)

    # Elevated boxes (table @ z=0.75, cabinet @ z=0.90 & z=1.35)
    for cx, cy, wx, wy, hz, col in (
        (-0.55, 4.10, 0.90, 0.70, 0.75, (180, 200, 220)),
        (1.05, 4.80, 0.85, 0.65, 0.90, (175, 215, 190)),
        (0.25, 5.50, 0.80, 0.60, 1.35, (210, 190, 175)),
    ):
        top = np.array([[cx - wx / 2, cy - wy / 2, hz], [cx + wx / 2, cy - wy / 2, hz],
                        [cx + wx / 2, cy + wy / 2, hz], [cx - wx / 2, cy + wy / 2, hz]])
        poly = np.round(_proj(top, None)).astype(np.int32)
        cv2.fillPoly(clean, [poly], col)
        cv2.polylines(clean, [poly], True, (90, 90, 90), 2)

    # Warp pinhole canvas into raw distorted image using forward pixel remapping
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    pts_norm = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1]], axis=-1).reshape(-1, 1, 2)
    pts_undist = cv2.undistortPoints(pts_norm.astype(np.float64), np.eye(3), dist, P=K)
    map_x = pts_undist[:, 0, 0].reshape(H, W).astype(np.float32)
    map_y = pts_undist[:, 0, 1].reshape(H, W).astype(np.float32)
    return cv2.remap(clean, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=(220, 220, 220))


def run_self_test(out_dir: Path) -> int:
    """Run synthetic distorted-room self-test verifying exactness + undistortion + outputs."""
    W, H = 1280, 720
    K = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([-0.22, 0.06, 0.001, -0.001, 0.0], dtype=np.float64)
    C_w_gt = np.array([0.30, -0.20, 2.45], dtype=np.float64)
    R_cw, t_cw, _ = _build_camera_extrinsics(C_w_gt, pitch_deg=22.0, roll_deg=-2.5, yaw_deg=18.0)
    rvec, _ = cv2.Rodrigues(R_cw)

    calib_spec = [
        ("C1", [-1.05, 3.20, 0.0]),
        ("C2", [1.35, 3.35, 0.0]),
        ("C3", [-1.25, 5.20, 0.0]),
        ("C4", [1.75, 5.35, 0.0]),
    ]
    test_spec = [
        ("T1", "floor", "Sàn", [-0.35, 3.75, 0.0], 0.0),
        ("T2", "floor", "Sàn", [0.85, 4.30, 0.0], 0.0),
        ("T3", "floor", "Sàn", [0.15, 5.90, 0.0], 0.0),
        ("T4", "elevated", "Bàn", [-0.55, 4.10, 0.75], 0.75),
        ("T5", "elevated", "Kệ", [1.05, 4.80, 0.90], 0.90),
        ("T6", "elevated", "Tủ", [0.25, 5.50, 1.35], 1.35),
    ]

    def _make_markers(spec: Sequence[Tuple[Any, ...]], is_calib: bool) -> List[Dict[str, Any]]:
        pts_w = np.array([row[1 if is_calib else 3] for row in spec], dtype=np.float64).reshape(-1, 1, 3)
        proj_raw, _ = cv2.projectPoints(pts_w, rvec, t_cw, K, dist)
        uv_raw = proj_raw.reshape(-1, 2)
        items: List[Dict[str, Any]] = []
        for idx, row in enumerate(spec):
            if is_calib:
                items.append({"id": row[0], "uv_px": [float(uv_raw[idx, 0]), float(uv_raw[idx, 1])], "gt_xyz_m": list(row[1])})
            else:
                items.append({"id": row[0], "surface_group": row[1], "surface_label": row[2],
                              "uv_px": [float(uv_raw[idx, 0]), float(uv_raw[idx, 1])], "gt_xyz_m": list(row[3]), "z_meas_m": float(row[4])})
        return items

    calib_exact = _make_markers(calib_spec, is_calib=True)
    test_exact = _make_markers(test_spec, is_calib=False)

    # Check A: Noise-free exactness on raw distorted pixels with apply_undistort=True
    rep_exact = run_verification_pipeline(
        K, dist, (W, H), C_w_gt.tolist(), calib_exact, test_exact, apply_undistort=True, coords_are_undistorted=False
    )
    err_2pt_max = float(rep_exact["evaluations"]["2pt_floor"]["summary"]["all"]["max_m"])
    err_4pt_max = float(rep_exact["evaluations"]["4pt_pnp"]["summary"]["all"]["max_m"])
    assert err_2pt_max < 1e-5, f"Noise-free 2-pt max error too high: {err_2pt_max}"
    assert err_4pt_max < 1e-5, f"Noise-free 4-pt PnP max error too high: {err_4pt_max}"

    # Check B: Realistic click (±1.5 px) and tape (±0.01 m) jitter comparing undistort vs raw
    rng = np.random.default_rng(2026)
    cam_noisy = (C_w_gt + rng.uniform(-0.01, 0.01, size=3)).tolist()
    calib_noisy = []
    for m in calib_exact:
        mc = dict(m)
        mc["uv_px"] = [m["uv_px"][0] + float(rng.normal(0, 0.9)), m["uv_px"][1] + float(rng.normal(0, 0.9))]
        mc["gt_xyz_m"] = [m["gt_xyz_m"][0] + float(rng.uniform(-0.008, 0.008)), m["gt_xyz_m"][1] + float(rng.uniform(-0.008, 0.008)), 0.0]
        calib_noisy.append(mc)
    test_noisy = []
    for m in test_exact:
        mt = dict(m)
        mt["uv_px"] = [m["uv_px"][0] + float(rng.normal(0, 0.9)), m["uv_px"][1] + float(rng.normal(0, 0.9))]
        dz = float(rng.uniform(-0.01, 0.01)) if m["surface_group"] == "elevated" else 0.0
        mt["z_meas_m"] = max(0.0, float(m["z_meas_m"]) + dz)
        test_noisy.append(mt)

    rep_undist = run_verification_pipeline(
        K, dist, (W, H), cam_noisy, calib_noisy, test_noisy, apply_undistort=True, coords_are_undistorted=False
    )
    rep_raw = run_verification_pipeline(
        K, dist, (W, H), cam_noisy, calib_noisy, test_noisy, apply_undistort=False, coords_are_undistorted=False
    )
    u_mae = float(rep_undist["evaluations"]["2pt_floor"]["summary"]["all"]["mae_m"])
    r_mae = float(rep_raw["evaluations"]["2pt_floor"]["summary"]["all"]["mae_m"])
    assert u_mae < r_mae, f"Expected undistorted MAE ({u_mae}) < raw distorted MAE ({r_mae})"

    img_dist = _draw_synthetic_room_distorted(W, H, K, dist, R_cw, t_cw, calib_exact, test_exact)
    img_undist = undistort_image(img_dist, K, dist)

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cmp = {
        "undistort_summary": rep_undist["evaluations"]["2pt_floor"]["summary"],
        "raw_summary": rep_raw["evaluations"]["2pt_floor"]["summary"],
        "method_label": "2 dấu sàn",
    }
    json_path = write_verification_json(out_dir / "real_room_verification.json", rep_undist)
    md_path = write_supplementary_markdown(out_dir / "real_room_supplementary_table.md", rep_undist, raw_comparison=raw_cmp)
    png_path = render_markers_overlay_png(out_dir / "real_room_markers_overlay.png", img_undist, rep_undist)

    # Check C: 2-anchor slant-tape trilateration unit test (eliminates plumb line for elevated T4-T6)
    a_anc = (-1.20, 3.00)
    b_anc = (0.60, 3.00)
    gt_elev = (-0.55, 4.10, 0.75)
    s1_gt = math.sqrt((gt_elev[0] - a_anc[0]) ** 2 + (gt_elev[1] - a_anc[1]) ** 2 + gt_elev[2] ** 2)
    s2_gt = math.sqrt((gt_elev[0] - b_anc[0]) ** 2 + (gt_elev[1] - b_anc[1]) ** 2 + gt_elev[2] ** 2)
    px_pos, py_pos = trilaterate_elevated_xy(a_anc, b_anc, s1_gt, s2_gt, gt_elev[2], side=1)
    tri_err_pos = math.hypot(px_pos - gt_elev[0], py_pos - gt_elev[1])
    assert tri_err_pos < 1e-12, f"Trilateration side=+1 error too high: {tri_err_pos}"

    gt_elev_neg = (-0.55, 1.90, 0.75)
    px_neg, py_neg = trilaterate_elevated_xy(a_anc, b_anc, s1_gt, s2_gt, gt_elev[2], side=-1)
    tri_err_neg = math.hypot(px_neg - gt_elev_neg[0], py_neg - gt_elev_neg[1])
    assert tri_err_neg < 1e-12, f"Trilateration side=-1 error too high: {tri_err_neg}"

    for bad_args, label in (
        ((a_anc, b_anc, 0.50, 1.50, 0.75, 1), "s1 < z"),
        ((a_anc, b_anc, 0.85, 0.85, 0.75, 1), "impossible triangle"),
    ):
        try:
            trilaterate_elevated_xy(*bad_args)
            raise AssertionError(f"Expected ValueError for {label}")
        except ValueError:
            pass

    # Check D: 6-corner Fast Zero-Checkerboard + Zero-Plumb-Line mode (k1=-0.22, 1.0 px click noise)
    dist_fast_gt = np.array([-0.22, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    calib_6_spec = [
        ("C1", [-1.15, 2.90, 0.0]),
        ("C2", [0.30, 2.90, 0.0]),
        ("C3", [1.75, 2.90, 0.0]),
        ("C4", [-1.45, 5.40, 0.0]),
        ("C5", [0.30, 5.40, 0.0]),
        ("C6", [2.05, 5.40, 0.0]),
    ]
    pts6_w = np.array([row[1] for row in calib_6_spec], dtype=np.float64).reshape(-1, 1, 3)
    uv6_raw = cv2.projectPoints(pts6_w, rvec, t_cw, K, dist_fast_gt)[0].reshape(-1, 2)
    ptst_w = np.array([row[3] for row in test_spec], dtype=np.float64).reshape(-1, 1, 3)
    uvt_raw = cv2.projectPoints(ptst_w, rvec, t_cw, K, dist_fast_gt)[0].reshape(-1, 2)

    rng_fast = np.random.default_rng(202612)
    calib_fast_noisy: List[Dict[str, Any]] = []
    for idx, row in enumerate(calib_6_spec):
        calib_fast_noisy.append(
            {
                "id": row[0],
                "uv_px": [
                    float(uv6_raw[idx, 0] + rng_fast.normal(0.0, 1.0)),
                    float(uv6_raw[idx, 1] + rng_fast.normal(0.0, 1.0)),
                ],
                "gt_xyz_m": list(row[1]),
            }
        )
    test_fast_noisy: List[Dict[str, Any]] = []
    for idx, row in enumerate(test_spec):
        test_fast_noisy.append(
            {
                "id": row[0],
                "surface_group": row[1],
                "surface_label": row[2],
                "uv_px": [
                    float(uvt_raw[idx, 0] + rng_fast.normal(0.0, 1.0)),
                    float(uvt_raw[idx, 1] + rng_fast.normal(0.0, 1.0)),
                ],
                "gt_xyz_m": list(row[3]),
                "z_meas_m": float(row[4]),
            }
        )

    rep_fast = run_verification_pipeline(
        K=None,
        dist=None,
        image_size=(W, H),
        cam_xyz_m=None,
        calib_markers=calib_fast_noisy,
        test_markers=test_fast_noisy,
        apply_undistort=True,
        coords_are_undistorted=False,
        solve_k1=True,
    )
    rep_fast_raw = run_verification_pipeline(
        K=None,
        dist=None,
        image_size=(W, H),
        cam_xyz_m=None,
        calib_markers=calib_fast_noisy,
        test_markers=test_fast_noisy,
        apply_undistort=False,
        coords_are_undistorted=False,
        solve_k1=False,
    )
    cal_fast = rep_fast["calibrations"]["4pt_pnp"]
    eval_fast = rep_fast["evaluations"]["4pt_pnp"]
    fast_floor_mae = float(eval_fast["summary"]["floor"]["mae_m"])
    fast_elev_mae = float(eval_fast["summary"]["elevated"]["mae_m"])
    fast_all_mae = float(eval_fast["summary"]["all"]["mae_m"])
    f_est = float(cal_fast["self_calib_f_px"])
    k1_est = float(cal_fast["self_calib_k1"])
    f_rel_err_pct = 100.0 * abs(f_est - float(K[0, 0])) / float(K[0, 0])
    cw_fast_err = float(np.linalg.norm(np.asarray(cal_fast["C_w"], dtype=np.float64) - C_w_gt))

    assert fast_floor_mae < 0.05, f"Fast mode Floor MAE too high: {fast_floor_mae:.4f} m"
    assert fast_elev_mae < 0.06, f"Fast mode Elevated MAE too high: {fast_elev_mae:.4f} m"
    assert f_rel_err_pct < 5.0, f"Fast mode focal error too high: {f_rel_err_pct:.2f}%"
    assert cw_fast_err < 0.12, f"Fast mode C_w error too high: {cw_fast_err:.4f} m"
    assert rep_fast["common_comparison"].get("all", {}).get("n_common", 0) == len(test_spec), (
        "common_comparison must stay populated when eval_2pt is None"
    )

    fast_raw_cmp = {
        "undistort_summary": eval_fast["summary"],
        "raw_summary": rep_fast_raw["evaluations"]["4pt_pnp"]["summary"],
        "method_label": "Tự hiệu chuẩn sàn PnP",
    }
    K_fast_est = np.asarray(rep_fast["K"], dtype=np.float64)
    dist_fast_est = np.asarray(rep_fast["dist"], dtype=np.float64)
    img_dist_fast = _draw_synthetic_room_distorted(W, H, K, dist_fast_gt, R_cw, t_cw, calib_fast_noisy, test_fast_noisy)
    img_undist_fast = undistort_image(img_dist_fast, K_fast_est, dist_fast_est)

    fast_intr_path = save_intrinsics_json(
        out_dir / "intrinsics_self_calib.json",
        K_fast_est,
        dist_fast_est,
        (W, H),
        extra={"self_calibrated": True, "reproj_rmse_px": cal_fast["reproj_rmse_px"]},
    )
    fast_json_path = write_verification_json(out_dir / "real_room_verification_fast.json", rep_fast)
    fast_md_path = write_supplementary_markdown(
        out_dir / "real_room_supplementary_table_fast.md", rep_fast, raw_comparison=fast_raw_cmp
    )
    fast_png_path = render_markers_overlay_png(out_dir / "real_room_markers_overlay_fast.png", img_undist_fast, rep_fast)
    fast_md_text = fast_md_path.read_text(encoding="utf-8")
    assert "N_common=" in fast_md_text and "Bàn/kệ" in fast_md_text and "Tự hiệu chuẩn sàn PnP" in fast_md_text, (
        "Fast-mode supplementary markdown table is empty or missing expected summary rows."
    )

    # Check E (Upgrade 1 & 2): elevated tile-corner helper + 2-sheet A4 floor self-calib
    elev_pt = elevated_xyz_from_tile_corner(2, 3, 0.75, 0.600)
    assert np.allclose(elev_pt, [1.200, 1.800, 0.750], atol=1e-12), f"Unexpected elevated_xyz_from_tile_corner: {elev_pt}"
    pts_a4_default = build_two_a4_floor_points(1.5, 1.8, orientation="landscape")
    assert len(pts_a4_default) == 8
    assert np.allclose(pts_a4_default[1], [0.297, 0.0, 0.0], atol=1e-12)
    assert np.allclose(pts_a4_default[4], [1.5, 1.8, 0.0], atol=1e-12)

    a4_origin = (-0.95, 3.00)
    pts_a4_land = build_two_a4_floor_points(1.5, 1.8, orientation="landscape", origin_xy=a4_origin)
    pts_a4_land_w = np.asarray(pts_a4_land, dtype=np.float64).reshape(-1, 1, 3)
    uv_a4_land_raw = cv2.projectPoints(pts_a4_land_w, rvec, t_cw, K, dist_fast_gt)[0].reshape(-1, 2)
    assert validate_floor_quad_winding_uv(uv_a4_land_raw[0:4]), "Sheet 1 valid winding rejected"
    assert validate_floor_quad_winding_uv(uv_a4_land_raw[4:8]), "Sheet 2 valid winding rejected"
    assert not validate_floor_quad_winding_uv(uv_a4_land_raw[0:4][::-1]), "Reversed winding must be rejected"

    calib_a4_exact = [
        {"id": f"C{i + 1}", "uv_px": [float(uv_a4_land_raw[i, 0]), float(uv_a4_land_raw[i, 1])], "gt_xyz_m": list(pts_a4_land[i])}
        for i in range(8)
    ]
    test_a4_exact = [
        {
            "id": row[0],
            "surface_group": row[1],
            "surface_label": row[2],
            "uv_px": [float(uvt_raw[idx, 0]), float(uvt_raw[idx, 1])],
            "gt_xyz_m": list(row[3]),
            "z_meas_m": float(row[4]),
        }
        for idx, row in enumerate(test_spec)
    ]
    rep_a4_exact = run_verification_pipeline(
        K=None,
        dist=None,
        image_size=(W, H),
        cam_xyz_m=None,
        calib_markers=calib_a4_exact,
        test_markers=test_a4_exact,
        apply_undistort=True,
        coords_are_undistorted=False,
        solve_k1=True,
    )
    a4_exact_max = float(rep_a4_exact["evaluations"]["4pt_pnp"]["summary"]["all"]["max_m"])
    assert a4_exact_max < 1e-5, f"Noise-free 2-A4 max error too high: {a4_exact_max}"

    def _run_two_a4_noisy(orientation: str, sigma_px: float, seed: int) -> Dict[str, Any]:
        rng_a4 = np.random.default_rng(seed)
        pts_a4 = build_two_a4_floor_points(1.5, 1.8, orientation=orientation, origin_xy=a4_origin)
        uv_c_raw = cv2.projectPoints(np.asarray(pts_a4, dtype=np.float64).reshape(-1, 1, 3), rvec, t_cw, K, dist_fast_gt)[0].reshape(-1, 2)
        c_m = [
            {
                "id": f"C{i + 1}",
                "uv_px": [float(uv_c_raw[i, 0] + rng_a4.normal(0.0, sigma_px)), float(uv_c_raw[i, 1] + rng_a4.normal(0.0, sigma_px))],
                "gt_xyz_m": list(pts_a4[i]),
            }
            for i in range(8)
        ]
        t_m = [
            {
                "id": row[0],
                "surface_group": row[1],
                "surface_label": row[2],
                "uv_px": [float(uvt_raw[idx, 0] + rng_a4.normal(0.0, sigma_px)), float(uvt_raw[idx, 1] + rng_a4.normal(0.0, sigma_px))],
                "gt_xyz_m": list(row[3]),
                "z_meas_m": float(row[4]),
            }
            for idx, row in enumerate(test_spec)
        ]
        rep_a4 = run_verification_pipeline(
            K=None,
            dist=None,
            image_size=(W, H),
            cam_xyz_m=None,
            calib_markers=c_m,
            test_markers=t_m,
            apply_undistort=True,
            coords_are_undistorted=False,
            solve_k1=True,
        )
        cal_a4 = rep_a4["calibrations"]["4pt_pnp"]
        sum_a4 = rep_a4["evaluations"]["4pt_pnp"]["summary"]
        f_rel = 100.0 * abs(float(cal_a4["self_calib_f_px"]) - float(K[0, 0])) / float(K[0, 0])
        k1_err = abs(float(cal_a4["self_calib_k1"]) - (-0.22))
        cw_err = float(np.linalg.norm(np.asarray(cal_a4["C_w"], dtype=np.float64) - C_w_gt))
        return {
            "floor_mae": float(sum_a4["floor"]["mae_m"]),
            "elev_mae": float(sum_a4["elevated"]["mae_m"]),
            "all_mae": float(sum_a4["all"]["mae_m"]),
            "f_rel_err_pct": f_rel,
            "k1_err": k1_err,
            "cw_err": cw_err,
        }

    a4_land_05 = _run_two_a4_noisy("landscape", 0.5, 20261231)
    a4_port_05 = _run_two_a4_noisy("portrait", 0.5, 20261231)
    a4_land_10 = _run_two_a4_noisy("landscape", 1.0, 20261231)
    for tag_a4, st_a4 in (("landscape@0.5px", a4_land_05), ("portrait@0.5px", a4_port_05)):
        assert st_a4["floor_mae"] < 0.03, f"2-A4 {tag_a4} floor MAE too high: {st_a4['floor_mae']:.4f} m"
        assert st_a4["elev_mae"] < 0.05, f"2-A4 {tag_a4} elev MAE too high: {st_a4['elev_mae']:.4f} m"
        assert st_a4["all_mae"] < 0.04, f"2-A4 {tag_a4} all MAE too high: {st_a4['all_mae']:.4f} m"
        assert st_a4["f_rel_err_pct"] < 5.0, f"2-A4 {tag_a4} f err too high: {st_a4['f_rel_err_pct']:.2f}%"
        assert st_a4["k1_err"] < 0.05, f"2-A4 {tag_a4} k1 err too high: {st_a4['k1_err']:.4f}"
        assert st_a4["cw_err"] < 0.15, f"2-A4 {tag_a4} cw err too high: {st_a4['cw_err']:.4f} m"
    assert a4_land_10["all_mae"] < 0.05, f"2-A4 landscape@1.0px all MAE too high: {a4_land_10['all_mae']:.4f} m"

    # Check F (Upgrade 3): Loupe inset helpers + markers_simple.txt template & headless round-trip
    synth_canvas = np.full((H, W, 3), 128, dtype=np.uint8)
    for corner_xy in ((0.0, 0.0), (float(W - 1), float(H - 1))):
        for z_val in (4, 8):
            expected_side = (51 * 4 if z_val == 4 else 25 * 8) + 4  # +2px cyan border on each side
            expected_h = (51 * 4 if z_val == 4 else 25 * 8) + 24 + 4
            inset_test = _compose_loupe_inset(synth_canvas, corner_xy[0], corner_xy[1], z_val, pts_full=[corner_xy])
            assert inset_test.shape == (expected_h, expected_side, 3), (
                f"Unexpected loupe shape {inset_test.shape} for zoom={z_val}"
            )
    vis_test = np.zeros((480, 640, 3), dtype=np.uint8)
    inset_4x = _compose_loupe_inset(synth_canvas, 100.0, 100.0, 4)
    pos_right = _paste_loupe_inset(vis_test.copy(), inset_4x, 50, 300)
    pos_left = _paste_loupe_inset(vis_test.copy(), inset_4x, 600, 60)
    assert pos_right[0] > 320, f"Expected loupe default top-right, got {pos_right}"
    assert pos_left[0] == 12, f"Expected loupe auto-flip top-left, got {pos_left}"
    pos_tiny = _paste_loupe_inset(np.zeros((100, 100, 3), dtype=np.uint8), inset_4x, 10, 10)
    assert pos_tiny == (-1, -1), f"Expected (-1, -1) on tiny display, got {pos_tiny}"

    tpl_simple_path = generate_simple_markers_template(out_dir / "markers_simple_template.txt")
    meta_tpl, c_tpl, t_tpl = parse_markers_simple_file(tpl_simple_path)
    assert len(c_tpl) == 6 and len(t_tpl) == 6, f"Template expected 6+6 markers, got {len(c_tpl)}+{len(t_tpl)}"
    assert meta_tpl.get("tile_size_m") == 0.600

    # Synthetic full headless markers_simple.txt round-trip (noise-free < 1e-5 m)
    simple_lines = [
        "tile_size_m = 0.600",
        "fast_tile_calib = true",
        "solve_k1 = true",
        "coords_are_undistorted = false",
    ]
    c_grid = [(-2, 5), (0, 5), (2, 5), (-2, 9), (0, 9), (2, 9)]
    c_xyz_map: Dict[str, Tuple[float, float]] = {}
    for idx_c, (ix, iy) in enumerate(c_grid, start=1):
        cid = f"C{idx_c}"
        xw, yw = ix * 0.600, iy * 0.600
        c_xyz_map[cid] = (xw, yw)
        uv_c = cv2.projectPoints(np.array([[[xw, yw, 0.0]]], dtype=np.float64), rvec, t_cw, K, dist_fast_gt)[0].reshape(2)
        simple_lines.append(f"{cid} {ix} {iy} {uv_c[0]:.6f} {uv_c[1]:.6f}")

    # 3 floor + 1 elev (tile corner) + 2 elev_slant
    for idx_f, (ix, iy) in enumerate(((-1, 6), (1, 7), (0, 8)), start=1):
        xw, yw = ix * 0.600, iy * 0.600
        uv_t = cv2.projectPoints(np.array([[[xw, yw, 0.0]]], dtype=np.float64), rvec, t_cw, K, dist_fast_gt)[0].reshape(2)
        simple_lines.append(f"T{idx_f} floor {ix} {iy} {uv_t[0]:.6f} {uv_t[1]:.6f} label=San")

    uv_t4 = cv2.projectPoints(np.array([[[-0.600, 4.200, 0.750]]], dtype=np.float64), rvec, t_cw, K, dist_fast_gt)[0].reshape(2)
    simple_lines.append(f"T4 elev -1 7 0.750 {uv_t4[0]:.6f} {uv_t4[1]:.6f} label=Ban")

    for tid, z_m, a_id, b_id, target_xy, side_s, lbl_s in (
        ("T5", 0.900, "C2", "C3", (0.600, 4.200), "+1", "Ke"),
        ("T6", 1.350, "C4", "C5", (-0.600, 4.800), "-1", "Tu"),
    ):
        ax, ay = c_xyz_map[a_id]
        bx, by = c_xyz_map[b_id]
        tx, ty = target_xy
        s1 = math.sqrt((tx - ax) ** 2 + (ty - ay) ** 2 + z_m ** 2)
        s2 = math.sqrt((tx - bx) ** 2 + (ty - by) ** 2 + z_m ** 2)
        uv_ts = cv2.projectPoints(np.array([[[tx, ty, z_m]]], dtype=np.float64), rvec, t_cw, K, dist_fast_gt)[0].reshape(2)
        simple_lines.append(f"{tid} elev_slant {z_m:.3f} {a_id} {b_id} {s1:.8f} {s2:.8f} {side_s} {uv_ts[0]:.6f} {uv_ts[1]:.6f} label={lbl_s}")

    synth_simple_path = out_dir / "markers_simple_selftest.txt"
    synth_simple_path.write_text("\n".join(simple_lines) + "\n", encoding="utf-8")
    _, c_simp, t_simp = parse_markers_simple_file(synth_simple_path)
    rep_simple = run_verification_pipeline(
        K=None,
        dist=None,
        image_size=(W, H),
        cam_xyz_m=None,
        calib_markers=c_simp,
        test_markers=t_simp,
        apply_undistort=True,
        coords_are_undistorted=False,
        solve_k1=True,
    )
    simple_max_err = float(rep_simple["evaluations"]["4pt_pnp"]["summary"]["all"]["max_m"])
    assert simple_max_err < 1e-5, f"markers_simple.txt round-trip max error too high: {simple_max_err}"

    # Check G (Upgrade 4): Lazy-imported H_bg prior evaluation + calib_cov + conformal 3D + section 5 MD
    from real_room_hbg_eval import (
        build_synthetic_hbg_selftest_priors,
        evaluate_hbg_on_markers,
        resolve_moge2_model_id,
    )
    assert resolve_moge2_model_id("vits") == ("microsoft/moge-2-vits-normal", "MoGe-2-ViT-S-Normal")
    assert resolve_moge2_model_id("vitb") == ("microsoft/moge-2-vitb-normal", "MoGe-2-ViT-B-Normal")
    assert resolve_moge2_model_id("vitl") == ("microsoft/moge-2-vitl-normal", "MoGe-2-ViT-L-Normal")

    boxes_spec = [
        {"xy_center": (-0.55, 4.10), "size_xy": (0.90, 0.70), "z": 0.75},
        {"xy_center": (1.05, 4.80), "size_xy": (0.85, 0.65), "z": 0.90},
        {"xy_center": (0.25, 5.50), "size_xy": (0.80, 0.60), "z": 1.35},
    ]
    prior_moge_s, prior_dart_s = build_synthetic_hbg_selftest_priors(
        K, R_cw, t_cw, C_w_gt, (W, H), boxes_spec, seed=20261231
    )
    conf_v2_path = ROOT / "models" / "Depth3D_Localizer" / "weights" / "mondrian_conformal_3d_v2.json"
    z0_elev_mae_fast = float(rep_fast["common_comparison"]["elevated"]["floor_Z0_baseline"]["mae_m"])
    hbg_evals: Dict[str, Any] = {}
    for b_key, p_obj in (("moge2_synth", prior_moge_s), ("depthart_synth", prior_dart_s)):
        he = evaluate_hbg_on_markers(
            p_obj,
            cal_fast,
            K_fast_est,
            eval_fast,
            calib_fast_noisy,
            infer_time_sec=0.05,
            conformal_json_path=conf_v2_path,
            sigma_click_px=1.0,
        )
        ccov = np.asarray(he["calib_cov_3x3"], dtype=np.float64)
        eigs = np.linalg.eigvalsh(0.5 * (ccov + ccov.T))
        assert np.all(eigs > 0.0), f"{b_key} calib_cov must be SPD, got eigs={eigs}"
        if b_key == "moge2_synth":
            assert he["prior_quality"]["has_clean_far_floor_alignment"] is True, f"{b_key} clean_far must be True"
            assert float(he["elev_cls_acc_pct"]) == 100.0, f"{b_key} elev_cls_acc != 100%: {he['elev_cls_acc_pct']}"
        else:
            assert float(he["elev_cls_acc_pct"]) >= 80.0, f"{b_key} elev_cls_acc too low: {he['elev_cls_acc_pct']}"
        assert float(he["h_bg_mae_m"]["all"]) < 0.08, f"{b_key} h_bg_mae too high: {he['h_bg_mae_m']['all']}"
        el_mae = float(he["summary"]["elevated"]["mae_m"])
        assert el_mae < 0.10 and el_mae < 0.25 * z0_elev_mae_fast, (
            f"{b_key} elev_mae={el_mae:.4f} m failed threshold (<0.10 and <0.25*{z0_elev_mae_fast:.4f})"
        )
        assert float(he["conformal_summary"]["coverage_pct"]) >= 80.0, (
            f"{b_key} cov95_conf too low: {he['conformal_summary']['coverage_pct']}"
        )
        hbg_evals[b_key] = he

    rep_fast["hbg_evaluations"] = hbg_evals
    fast_json_path = write_verification_json(out_dir / "real_room_verification_fast.json", rep_fast)
    fast_md_path = write_supplementary_markdown(
        out_dir / "real_room_supplementary_table_fast.md", rep_fast, raw_comparison=fast_raw_cmp
    )
    fast_md_text = fast_md_path.read_text(encoding="utf-8")
    assert "## 5." in fast_md_text, "Expected Section 5 (H_bg & Conformal 3D) in supplementary markdown!"

    print("=== W4 Real-Room Self-Test PASS ===")
    print(f"  [Classic] Noise-free max error: 2-pt={err_2pt_max:.2e} m, 4-pt PnP={err_4pt_max:.2e} m")
    print(f"  [Classic] Noisy (+/-1.5px, +/-0.01m) undistorted 2-pt MAE={u_mae:.4f} m vs raw distorted MAE={r_mae:.4f} m")
    print(f"  [Classic] Noisy 4-pt PnP MAE={rep_undist['evaluations']['4pt_pnp']['summary']['all']['mae_m']:.4f} m")
    print(f"  [Classic] Noisy Z=0 baseline elevated MAE={rep_undist['common_comparison']['elevated']['floor_Z0_baseline']['mae_m']:.4f} m")
    print(f"  [Trilaterate] Exact XY recovery err: side+1={tri_err_pos:.2e} m, side-1={tri_err_neg:.2e} m (invalid inputs rejected)")
    print(
        f"  [Fast 6-corner, 0-checkerboard, 0-plumb-line, k1=-0.22, 1.0px noise] "
        f"Floor MAE={fast_floor_mae:.4f} m, Elevated MAE={fast_elev_mae:.4f} m, All MAE={fast_all_mae:.4f} m"
    )
    print(
        f"  [Fast Self-Calib] f_est={f_est:.1f} px (err={f_rel_err_pct:.2f}%), "
        f"k1_est={k1_est:.4f} (gt=-0.2200), C_w err={cw_fast_err:.4f} m, "
        f"Z=0 baseline elevated MAE={z0_elev_mae_fast:.4f} m"
    )
    print(
        f"  [2-A4 Mode] Exact max={a4_exact_max:.2e} m | "
        f"land@0.5px all={a4_land_05['all_mae']:.4f}m (f_err={a4_land_05['f_rel_err_pct']:.2f}%, k1_err={a4_land_05['k1_err']:.4f}) | "
        f"port@0.5px all={a4_port_05['all_mae']:.4f}m (f_err={a4_port_05['f_rel_err_pct']:.2f}%, k1_err={a4_port_05['k1_err']:.4f}) | "
        f"land@1.0px all={a4_land_10['all_mae']:.4f}m"
    )
    print(f"  [Loupe + markers_simple.txt] Round-trip max err={simple_max_err:.2e} m (template={tpl_simple_path.name})")
    for b_key, he in hbg_evals.items():
        print(
            f"  [H_bg {b_key}] h_bg_mae={he['h_bg_mae_m']['all']:.4f} m, "
            f"elev_cls={he['elev_cls_acc_pct']:.1f}%, "
            f"elev_mae={he['summary']['elevated']['mae_m']:.4f} m, "
            f"cov95_conf={he['conformal_summary']['coverage_pct']:.1f}%, "
            f"clean_far={he['prior_quality']['has_clean_far_floor_alignment']}"
        )
    print(f"  Outputs saved to: {out_dir}")
    print(
        f"    - {json_path.name}\n    - {md_path.name}\n    - {png_path.name}\n"
        f"    - {fast_intr_path.name}\n    - {fast_json_path.name}\n    - {fast_md_path.name}\n    - {fast_png_path.name}"
    )
    return 0


def _parse_xyz_arg(raw: Optional[str]) -> Optional[List[float]]:
    if not raw or not str(raw).strip():
        return None
    parts = [p for p in str(raw).replace(",", " ").split() if p]
    if len(parts) != 3:
        raise ValueError(f"--fire-gt-xyz expects 3 numbers (X,Y,Z), got {raw!r}")
    return [float(x) for x in parts]


def run_config_session(cfg_path: str | Path, args: argparse.Namespace, out_dir: Path) -> int:
    """Execute headless reproducible verification from a saved session JSON (classic or fast self-calib)."""
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    intr_path = args.intrinsics or cfg.get("intrinsics_path")
    img_path = args.image or cfg["image_path"]
    fast_mode = bool(args.fast_tile_calib or cfg.get("fast_tile_calib", False) or not intr_path)
    solve_k1 = bool(args.solve_k1) if args.fast_tile_calib else bool(cfg.get("solve_k1", args.solve_k1))

    # Upgrade 1: auto-populate gt_xyz_m when missing/None and tile_index_xy + tile_size_m provided
    sess_tile_size = cfg.get("tile_size_m")
    test_markers: List[Dict[str, Any]] = []
    for m in cfg["test_markers"]:
        mc = dict(m)
        ts_m = mc.get("tile_size_m", sess_tile_size)
        if mc.get("gt_xyz_m") is None and mc.get("tile_index_xy") is not None and ts_m is not None:
            ix, iy = float(mc["tile_index_xy"][0]), float(mc["tile_index_xy"][1])
            z_m = float(mc.get("z_meas_m", 0.0)) if mc.get("surface_group") == "elevated" else 0.0
            mc["gt_xyz_m"] = elevated_xyz_from_tile_corner(ix, iy, z_m, float(ts_m))
        test_markers.append(mc)

    img_raw = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
    if img_raw is None:
        raise FileNotFoundError(f"Cannot read room image: {img_path}")
    h, w = img_raw.shape[:2]

    raw_cmp = None
    out_dir.mkdir(parents=True, exist_ok=True)
    if fast_mode and not intr_path:
        report = run_verification_pipeline(
            K=None,
            dist=None,
            image_size=(w, h),
            cam_xyz_m=cfg.get("camera_world_xyz_m"),
            calib_markers=cfg["calib_markers"],
            test_markers=test_markers,
            apply_undistort=True,
            coords_are_undistorted=False,
            solve_k1=solve_k1,
        )
        K_use = np.asarray(report["K"], dtype=np.float64)
        dist_use = np.asarray(report["dist"], dtype=np.float64)
        cal_self = report["calibrations"]["4pt_pnp"]
        save_intrinsics_json(
            out_dir / "intrinsics_self_calib.json",
            K_use,
            dist_use,
            (w, h),
            extra={
                "self_calibrated": True,
                "solve_k1": solve_k1,
                "reproj_rmse_px": cal_self["reproj_rmse_px"] if cal_self else None,
                "calib_3d_rmse_m": cal_self["calib_3d_rmse_m"] if cal_self else None,
                "C_w_est": cal_self["C_w"] if cal_self else None,
            },
        )
        img_undist = undistort_image(img_raw, K_use, dist_use) if float(np.linalg.norm(dist_use)) > 1e-12 else img_raw
        if solve_k1 and float(np.linalg.norm(dist_use)) > 1e-9:
            rep_raw = run_verification_pipeline(
                K=None,
                dist=None,
                image_size=(w, h),
                cam_xyz_m=cfg.get("camera_world_xyz_m"),
                calib_markers=cfg["calib_markers"],
                test_markers=test_markers,
                apply_undistort=False,
                coords_are_undistorted=False,
                solve_k1=False,
            )
            if rep_raw["evaluations"].get("4pt_pnp") and report["evaluations"].get("4pt_pnp"):
                raw_cmp = {
                    "undistort_summary": report["evaluations"]["4pt_pnp"]["summary"],
                    "raw_summary": rep_raw["evaluations"]["4pt_pnp"]["summary"],
                    "method_label": "Tự hiệu chuẩn sàn PnP",
                }
    else:
        K_use, dist_use, _, _ = load_intrinsics_and_dist(intr_path, dist_override=args.dist, target_size=(w, h))
        img_undist = undistort_image(img_raw, K_use, dist_use)
        coords_undist = bool(cfg.get("coords_are_undistorted", True))
        report = run_verification_pipeline(
            K_use,
            dist_use,
            (w, h),
            cfg.get("camera_world_xyz_m"),
            cfg["calib_markers"],
            test_markers,
            apply_undistort=True,
            coords_are_undistorted=coords_undist,
        )
        if not coords_undist and float(np.linalg.norm(dist_use)) > 1e-9:
            rep_raw = run_verification_pipeline(
                K_use,
                dist_use,
                (w, h),
                cfg.get("camera_world_xyz_m"),
                cfg["calib_markers"],
                test_markers,
                apply_undistort=False,
                coords_are_undistorted=False,
            )
            key = "2pt_floor" if (rep_raw["evaluations"].get("2pt_floor") and report["evaluations"].get("2pt_floor")) else "4pt_pnp"
            if rep_raw["evaluations"].get(key) and report["evaluations"].get(key):
                raw_cmp = {
                    "undistort_summary": report["evaluations"][key]["summary"],
                    "raw_summary": rep_raw["evaluations"][key]["summary"],
                    "method_label": "2 dấu sàn" if key == "2pt_floor" else "4 dấu PnP",
                }

    # Upgrade 4: Lazy-imported optional --eval-hbg and --fire-image hooks
    eval_hbg_mode = str(getattr(args, "eval_hbg", "none") or "none").lower()
    fire_image_path = getattr(args, "fire_image", None)
    if eval_hbg_mode != "none" or fire_image_path:
        from real_room_hbg_eval import (
            build_prior_depthart,
            build_prior_moge2,
            compute_calibration_cov_3x3,
            evaluate_fire_frame_4layer,
            evaluate_hbg_on_markers,
        )

        primary_key = "2pt_floor" if report["evaluations"].get("2pt_floor") else "4pt_pnp"
        primary_calib = report["calibrations"][primary_key]
        primary_eval = report["evaluations"][primary_key]
        h_cam = float(primary_calib["C_w"][2])
        n_cam = np.asarray(primary_calib["n_cam"], dtype=np.float64)
        hbg_device = str(getattr(args, "hbg_device", "cpu"))
        hbg_res_level = int(getattr(args, "hbg_res_level", 5))
        conf_json = getattr(args, "conformal_json", None)
        sigma_click = float(getattr(args, "sigma_click_px", 1.0))

        priors_built: Dict[str, Tuple[Any, float]] = {}
        if eval_hbg_mode in ("moge2", "both"):
            priors_built["moge2"] = build_prior_moge2(
                img_undist,
                K_use,
                h_cam,
                n_cam,
                model_id=str(getattr(args, "moge_model", "vits")),
                resolution_level=hbg_res_level,
                device=hbg_device,
                save_path=out_dir / "hbg_prior_moge2.npz",
            )
        if eval_hbg_mode in ("depthart", "both"):
            priors_built["depthart"] = build_prior_depthart(
                img_undist,
                K_use,
                h_cam,
                n_cam,
                device=hbg_device,
                save_path=out_dir / "hbg_prior_depthart.npz",
            )

        if priors_built:
            hbg_evals: Dict[str, Any] = {}
            for b_key, (p_obj, t_sec) in priors_built.items():
                hbg_evals[b_key] = evaluate_hbg_on_markers(
                    p_obj,
                    primary_calib,
                    K_use,
                    primary_eval,
                    cfg["calib_markers"],
                    infer_time_sec=t_sec,
                    conformal_json_path=conf_json,
                    sigma_click_px=sigma_click,
                )
            report["hbg_evaluations"] = hbg_evals

        if fire_image_path:
            fire_bgr = cv2.imdecode(np.fromfile(str(fire_image_path), np.uint8), cv2.IMREAD_COLOR)
            if fire_bgr is None:
                raise FileNotFoundError(f"Cannot read fire image: {fire_image_path}")
            fire_gt_xyz = _parse_xyz_arg(getattr(args, "fire_gt_xyz", None))
            calib_cov = compute_calibration_cov_3x3(
                primary_calib,
                K_use,
                cfg["calib_markers"],
                sigma_click_px=sigma_click,
                dist=dist_use,
            )
            chosen_prior = None
            if "moge2" in priors_built:
                chosen_prior = priors_built["moge2"][0]
            elif "depthart" in priors_built:
                chosen_prior = priors_built["depthart"][0]
            report["fire_frame_4layer"] = evaluate_fire_frame_4layer(
                fire_bgr,
                K_use,
                dist_use,
                primary_calib,
                elevation_prior=chosen_prior,
                calib_cov=calib_cov,
                conformal_json_path=conf_json,
                fire_gt_xyz_m=fire_gt_xyz,
                layer1_onnx_path=getattr(args, "layer1_onnx", None),
            )

    write_verification_json(out_dir / "real_room_verification.json", report)
    write_supplementary_markdown(out_dir / "real_room_supplementary_table.md", report, raw_comparison=raw_cmp)
    render_markers_overlay_png(out_dir / "real_room_markers_overlay.png", img_undist, report)
    print(f"Real-room verification complete -> {out_dir}")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FireGrounder W4: Real-room marker geometry verifier")
    p.add_argument("--intrinsics", help="Path to calibrate_camera.py JSON (optional when --fast-tile-calib is set)")
    p.add_argument("--dist", default=None, help="Optional CSV distortion coeffs override k1,k2,p1,p2,k3")
    p.add_argument("--image", help="Real-room snapshot path")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Directory for JSON, MD table, and overlay PNG")
    p.add_argument("--interactive", action="store_true", help="Click markers on room image and enter coords")
    p.add_argument(
        "--fast-tile-calib",
        action="store_true",
        help="Zero-checkerboard, zero-plumb-line fast mode: recover (f, k1) and 6-DOF pose from >=6 floor tile corners",
    )
    p.add_argument(
        "--tile-size-m",
        type=float,
        default=None,
        help="Optional floor tile step in meters (e.g. 0.602) so user can enter grid indices (ix iy)",
    )
    p.add_argument(
        "--two-a4-offset",
        nargs=2,
        type=float,
        default=None,
        metavar=("DX_M", "DY_M"),
        help="2-sheet A4 floor self-calibration mode with Sheet2 origin offset (dx_m, dy_m) relative to Sheet1",
    )
    p.add_argument(
        "--a4-orientation",
        choices=("landscape", "portrait"),
        default="landscape",
        help="Orientation of the two A4 sheets (default: landscape 0.297x0.210 m)",
    )
    p.add_argument(
        "--rect-size-m",
        nargs=2,
        type=float,
        default=None,
        metavar=("W_X_M", "D_Y_M"),
        help="Optional custom rectangle size (width_x_m depth_y_m) overriding A4 dimensions in --two-a4-offset mode",
    )
    p.add_argument(
        "--solve-k1",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Solve radial distortion k1 jointly with focal length f in --fast-tile-calib mode (default: True)",
    )
    p.add_argument("--markers-file", default=None, help="Parse markers_simple.txt (headless or click-only with loupe)")
    p.add_argument("--template-simple", default=None, help="Write ready-to-parse 12-marker markers_simple.txt template")
    p.add_argument("--config", help="Run reproducible headless check from saved session JSON")
    p.add_argument("--generate-template", help="Write ready-to-fill session JSON template")
    p.add_argument("--self-test", action="store_true", help="Run synthetic distorted-room self-test (classic + fast + 2-A4 + loupe + H_bg)")
    # Upgrade 4 optional hooks (lazy-imported only when requested)
    p.add_argument("--eval-hbg", choices=("none", "moge2", "depthart", "both"), default="none", help="Evaluate 1-shot H_bg prior(s) on test markers")
    p.add_argument("--moge-model", choices=("vits", "vitb", "vitl"), default="vits", help="MoGe-2 backbone: vits (~24s CPU), vitb (~1min CPU), vitl (~3-4min CPU, best real-room H_bg)")
    p.add_argument("--hbg-device", choices=("cpu", "cuda"), default="cpu", help="Device for H_bg prior inference (default: cpu)")
    p.add_argument("--hbg-res-level", type=int, default=5, help="MoGe-2 resolution_level (default: 5)")
    p.add_argument("--conformal-json", default=None, help="Optional path to Mondrian conformal 3D JSON")
    p.add_argument("--sigma-click-px", type=float, default=1.0, help="Estimated marker click std in pixels for calib_cov (default: 1.0)")
    p.add_argument("--fire-image", default=None, help="Optional real fire image to run full 4-layer CCTV pipeline")
    p.add_argument("--fire-gt-xyz", default=None, help="Optional fire GT world XYZ 'X,Y,Z' (m)")
    p.add_argument("--layer1-onnx", default=None, help="Optional Layer 1 FlameFoot ONNX checkpoint path")
    return p.parse_args()


def main() -> int:
    _configure_utf8_stdout()
    args = parse_args()
    out_dir = Path(args.out_dir)

    if args.generate_template:
        tpl = generate_session_template(args.generate_template)
        print(f"Template written: {tpl}")
        return 0
    if args.template_simple:
        tpl = generate_simple_markers_template(args.template_simple)
        print(f"Simple markers template written: {tpl}")
        return 0
    if args.self_test:
        return run_self_test(out_dir)
    if args.markers_file:
        run_markers_file_session(args, out_dir)
        return run_config_session(out_dir / "real_room_session.json", args, out_dir)
    if args.interactive:
        run_interactive_session(args, out_dir)
        return run_config_session(out_dir / "real_room_session.json", args, out_dir)
    if args.config:
        return run_config_session(args.config, args, out_dir)

    print(
        "Specify one of: --self-test, --generate-template <json>, --template-simple <txt>, "
        "--markers-file <txt>, --interactive, or --config <json>."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
