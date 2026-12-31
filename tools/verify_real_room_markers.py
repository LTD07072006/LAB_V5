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
    load_intrinsics_and_dist,
    run_verification_pipeline,
    save_intrinsics_json,
    self_calibrate_from_floor_plane,
    trilaterate_elevated_xy,
    undistort_image,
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


def _click_points_interactive(img_bgr: np.ndarray, title: str, min_points: int) -> List[List[float]]:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1280.0 / float(max(w, h)))
    pts_full: List[List[float]] = []

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            pts_full.append([float(x) / scale, float(y) / scale])

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, _on_mouse)

    while True:
        vis = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale)))) if scale < 1.0 else img_bgr.copy()
        for idx, pt in enumerate(pts_full, start=1):
            px, py = int(round(pt[0] * scale)), int(round(pt[1] * scale))
            cv2.circle(vis, (px, py), 6, (0, 255, 0), -1)
            cv2.putText(vis, f"#{idx}", (px + 8, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        msg = f"{title}: {len(pts_full)} pts (u=undo, Enter=done >= {min_points}, q=quit)"
        cv2.putText(vis, msg, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow(title, vis)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("u"), ord("U")) and pts_full:
            pts_full.pop()
        elif key in (13, 32) and len(pts_full) >= min_points:
            break
        elif key in (ord("q"), ord("Q"), 27):
            cv2.destroyWindow(title)
            raise KeyboardInterrupt("User aborted interactive selection.")
    cv2.destroyWindow(title)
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
    """Run interactive OpenCV clicker (classic chessboard or fast zero-checkerboard tile mode)."""
    if not args.image:
        raise ValueError("--interactive requires --image.")
    fast_mode = bool(args.fast_tile_calib and not args.intrinsics)
    if not fast_mode and not args.intrinsics:
        raise ValueError("--interactive requires --intrinsics (or pass --fast-tile-calib for zero-checkerboard mode).")

    img_raw = cv2.imdecode(np.fromfile(str(args.image), np.uint8), cv2.IMREAD_COLOR)
    if img_raw is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    h, w = img_raw.shape[:2]

    tile_size_m = float(args.tile_size_m) if args.tile_size_m is not None else None
    if tile_size_m is not None and tile_size_m <= 0.0:
        raise ValueError(f"--tile-size-m must be > 0, got {tile_size_m}")

    if fast_mode:
        click_img = img_raw
        coords_undist = False
        min_calib = 4
        calib_win = "1. Click >=6 (toi thieu 4) goc gach san hieu chuan [0 ban co]"
        print("=== CHE DO NHANH (--fast-tile-calib): 0 ban co, 0 day doi ===")
        if tile_size_m is not None:
            print(f"  Dang bat che do dem o gach: --tile-size-m = {tile_size_m:.4f} m")
    else:
        K, dist, _, _ = load_intrinsics_and_dist(args.intrinsics, dist_override=args.dist, target_size=(w, h))
        click_img = undistort_image(img_raw, K, dist)
        coords_undist = True
        min_calib = 2
        calib_win = "1. Click >=2 (khuyen nghi 4) dau san hieu chuan"

    print("Nhap toa do camera trong phong (X_w, Y_w, Z_w/chieu cao m) — nhan Enter de bo qua (tu giai bang PnP):")
    cam_xyz = _prompt_floats_optional("  camera_world_xyz (X Y Z) [Enter = auto PnP]: ", 3)

    calib_clicks = _click_points_interactive(click_img, calib_win, min_calib)
    calib_markers: List[Dict[str, Any]] = []
    calib_lookup: Dict[str, List[float]] = {}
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
        if grp == "floor":
            xy = _prompt_floor_xy(f"dau kiem thu {tid}", tile_size_m)
            xyz = [xy[0], xy[1], 0.0]
            z_meas = 0.0
        else:
            default_mode = "2" if fast_mode else "1"
            mode_in = (
                input(
                    f"  Cach nhap toa do {tid}: [1] Truc tiep (X Y Z), "
                    f"[2] Giao hoi 2 goc gach thuoc xien (0 day doi) [mac dinh {default_mode}]: "
                ).strip()
                or default_mode
            )
            if mode_in == "2":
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
                xyz = _prompt_floats(f"  Toa do thuoc do {tid} (X_w Y_w Z_w): ", 3)
                z_meas_in = _prompt_floats_optional(
                    f"  Do cao mat do z_do cua {tid} (m) [Enter = dung Z_w={xyz[2]:.3f}]: ", 1
                )
                z_meas = xyz[2] if z_meas_in is None else z_meas_in[0]

        test_markers.append(
            {
                "id": tid,
                "surface_group": grp,
                "surface_label": lbl,
                "uv_px": uv,
                "gt_xyz_m": xyz,
                "z_meas_m": z_meas,
            }
        )

    session = {
        "intrinsics_path": None if fast_mode else str(Path(args.intrinsics).resolve()),
        "image_path": str(Path(args.image).resolve()),
        "fast_tile_calib": fast_mode,
        "solve_k1": bool(args.solve_k1),
        "tile_size_m": tile_size_m,
        "coords_are_undistorted": coords_undist,
        "camera_world_xyz_m": cam_xyz,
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
        f"Z=0 baseline elevated MAE={rep_fast['common_comparison']['elevated']['floor_Z0_baseline']['mae_m']:.4f} m"
    )
    print(f"  Outputs saved to: {out_dir}")
    print(
        f"    - {json_path.name}\n    - {md_path.name}\n    - {png_path.name}\n"
        f"    - {fast_intr_path.name}\n    - {fast_json_path.name}\n    - {fast_md_path.name}\n    - {fast_png_path.name}"
    )
    return 0


def run_config_session(cfg_path: str | Path, args: argparse.Namespace, out_dir: Path) -> int:
    """Execute headless reproducible verification from a saved session JSON (classic or fast self-calib)."""
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    intr_path = args.intrinsics or cfg.get("intrinsics_path")
    img_path = args.image or cfg["image_path"]
    fast_mode = bool(args.fast_tile_calib or cfg.get("fast_tile_calib", False) or not intr_path)
    solve_k1 = bool(args.solve_k1) if args.fast_tile_calib else bool(cfg.get("solve_k1", args.solve_k1))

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
            test_markers=cfg["test_markers"],
            apply_undistort=True,
            coords_are_undistorted=False,
            solve_k1=solve_k1,
        )
        K_est = np.asarray(report["K"], dtype=np.float64)
        dist_est = np.asarray(report["dist"], dtype=np.float64)
        cal_self = report["calibrations"]["4pt_pnp"]
        save_intrinsics_json(
            out_dir / "intrinsics_self_calib.json",
            K_est,
            dist_est,
            (w, h),
            extra={
                "self_calibrated": True,
                "solve_k1": solve_k1,
                "reproj_rmse_px": cal_self["reproj_rmse_px"] if cal_self else None,
                "calib_3d_rmse_m": cal_self["calib_3d_rmse_m"] if cal_self else None,
                "C_w_est": cal_self["C_w"] if cal_self else None,
            },
        )
        img_undist = undistort_image(img_raw, K_est, dist_est) if float(np.linalg.norm(dist_est)) > 1e-12 else img_raw
        if solve_k1 and float(np.linalg.norm(dist_est)) > 1e-9:
            rep_raw = run_verification_pipeline(
                K=None,
                dist=None,
                image_size=(w, h),
                cam_xyz_m=cfg.get("camera_world_xyz_m"),
                calib_markers=cfg["calib_markers"],
                test_markers=cfg["test_markers"],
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
        K, dist, _, _ = load_intrinsics_and_dist(intr_path, dist_override=args.dist, target_size=(w, h))
        img_undist = undistort_image(img_raw, K, dist)
        coords_undist = bool(cfg.get("coords_are_undistorted", True))
        report = run_verification_pipeline(
            K,
            dist,
            (w, h),
            cfg.get("camera_world_xyz_m"),
            cfg["calib_markers"],
            cfg["test_markers"],
            apply_undistort=True,
            coords_are_undistorted=coords_undist,
        )
        if not coords_undist and float(np.linalg.norm(dist)) > 1e-9:
            rep_raw = run_verification_pipeline(
                K,
                dist,
                (w, h),
                cfg.get("camera_world_xyz_m"),
                cfg["calib_markers"],
                cfg["test_markers"],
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
        "--solve-k1",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Solve radial distortion k1 jointly with focal length f in --fast-tile-calib mode (default: True)",
    )
    p.add_argument("--config", help="Run reproducible headless check from saved session JSON")
    p.add_argument("--generate-template", help="Write ready-to-fill session JSON template")
    p.add_argument("--self-test", action="store_true", help="Run synthetic distorted-room self-test (classic + fast mode)")
    return p.parse_args()


def main() -> int:
    _configure_utf8_stdout()
    args = parse_args()
    out_dir = Path(args.out_dir)

    if args.generate_template:
        tpl = generate_session_template(args.generate_template)
        print(f"Template written: {tpl}")
        return 0
    if args.self_test:
        return run_self_test(out_dir)
    if args.interactive:
        session = run_interactive_session(args, out_dir)
        return run_config_session(out_dir / "real_room_session.json", args, out_dir)
    if args.config:
        return run_config_session(args.config, args, out_dir)

    print("Specify one of: --self-test, --generate-template <json>, --interactive, or --config <json>.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
