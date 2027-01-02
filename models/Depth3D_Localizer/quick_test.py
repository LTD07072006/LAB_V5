# -*- coding: utf-8 -*-
"""
quick_test.py - Quick test cho Depth3D_Localizer (không cần model/GPU)
=======================================================================

Chạy: python quick_test.py

Phạm vi kiểm thử:
  - localizer_3d: zone, batch, xyz_normalized, xyz_metric, pinhole
  - CameraIntrinsics: from_fov, scale, save/load JSON
  - HỢP ĐỒNG metric vs relative depth (đảo chiều zone) — mục dễ sai nhất
  - metric_depth / calibrate_camera / pipeline: import + validate (không tải model)

Cố tình KHÔNG test phần cần model nặng (DepthART, YOLO) — dùng benchmark.py.
"""
import io
import sys
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace"
    )

import numpy as np

# Test localizer_3d.py không cần GPU/model
sys.path.insert(0, str(Path(__file__).parent))
from localizer_3d import CameraIntrinsics, FireLocalizer3D, FireLocation3D

PASSED = 0


def check(cond: bool, msg: str):
    global PASSED
    assert cond, msg
    PASSED += 1
    print(f"  [PASS] {msg}")


print("=" * 60)
print("  Depth3D_Localizer — Quick Unit Test")
print("=" * 60)

# --- Test 1: Basic localization (relative depth) ---
print("\n[Test 1] Basic localization voi depth_map gia")
H, W = 480, 640

# Giả lập depth map: vùng giữa gần, rìa xa
depth_map = np.zeros((H, W), dtype=np.float32)
for i in range(H):
    for j in range(W):
        dist_center = np.sqrt((i - H / 2) ** 2 + (j - W / 2) ** 2)
        depth_map[i, j] = 1.0 - dist_center / np.sqrt((H / 2) ** 2 + (W / 2) ** 2)

localizer = FireLocalizer3D(near_thresh=0.70, far_thresh=0.30)

loc_near = localizer.localize(depth_map, kx=320, ky=240, img_w=W, img_h=H, model_name="mock")
print(f"\n  Diem giua (320, 240): zone={loc_near.zone}, depth_norm={loc_near.depth_normalized:.3f}")
check(loc_near.zone == "NEAR", "Diem giua -> NEAR")

loc_far = localizer.localize(depth_map, kx=0, ky=0, img_w=W, img_h=H, model_name="mock")
print(f"  Diem goc (0, 0): zone={loc_far.zone}, depth_norm={loc_far.depth_normalized:.3f}")
check(loc_far.zone == "FAR", "Diem goc -> FAR")

# --- Test 2: CameraIntrinsics tu FOV ---
print("\n[Test 2] CameraIntrinsics tu FOV")
intr = CameraIntrinsics.from_fov(width=640, height=480, fov_h_deg=90.0)
print(f"  fx={intr.fx:.1f}, fy={intr.fy:.1f}, cx={intr.cx}, cy={intr.cy}")
check(abs(intr.fx - 320.0) < 1.0, "fx ~ 320 (dung cho FOV=90 do, W=640)")
check(not intr.is_calibrated, "from_fov -> is_calibrated = False")
check(intr.source == "fov_estimate", "from_fov -> source='fov_estimate'")

# --- Test 3: xyz_metric CHI co khi metric_depth=True ---
print("\n[Test 3] xyz_metric — chi co voi METRIC depth + intrinsics")
loc_rel = localizer.localize(
    depth_map, kx=400, ky=300, img_w=W, img_h=H, intrinsics=intr, model_name="mock"
)
check(loc_rel.xyz_metric is None,
      "RELATIVE depth -> xyz_metric = None (khong du scale de doi sang met)")

# Tạo depth map METRIC đơn vị mét
print("\n[Test 4] METRIC depth -> xyz_metric don vi MET")
mH, mW = 100, 100
metric_map = np.tile(np.linspace(1.0, 9.0, mH).reshape(mH, 1), (1, mW)).astype(np.float32)
# QUAN TRỌNG: metric depth giá trị THẤP = GẦN (ngược relative depth)
m_intr = CameraIntrinsics.from_fov(width=mW, height=mH, fov_h_deg=90.0)

loc_m_near = localizer.localize(
    metric_map, kx=50, ky=5, img_w=mW, img_h=mH,
    intrinsics=m_intr, metric_depth=True, model_name="mock",
)
print(f"  Diem gan (y=5):  Z={loc_m_near.depth_m:.2f}m zone={loc_m_near.zone} "
      f"xyz={tuple(round(v, 2) for v in loc_m_near.xyz_metric)}")
check(loc_m_near.zone == "NEAR",
      "metric depth: diem GAN (1m) -> zone NEAR (dung quy uoc)")

loc_m_far = localizer.localize(
    metric_map, kx=50, ky=95, img_w=mW, img_h=mH,
    intrinsics=m_intr, metric_depth=True, model_name="mock",
)
print(f"  Diem xa  (y=95): Z={loc_m_far.depth_m:.2f}m zone={loc_m_far.zone} "
      f"xyz={tuple(round(v, 2) for v in loc_m_far.xyz_metric)}")
check(loc_m_far.zone == "FAR",
      "metric depth: diem XA (9m) -> zone FAR (dung quy uoc)")

check(loc_m_near.depth_m < loc_m_far.depth_m,
      "metric: depth_m cua diem GAN < depth_m cua diem XA")
check(loc_m_far.xyz_metric is not None, "metric depth -> xyz_metric khac None")

# Điểm CHÍNH GIỮA ảnh (50,50) → X,Y phải ~ 0
loc_center = localizer.localize(
    metric_map, kx=50, ky=50, img_w=mW, img_h=mH,
    intrinsics=m_intr, metric_depth=True, model_name="mock",
)
check(abs(loc_center.xyz_metric[0]) < 1e-6 and abs(loc_center.xyz_metric[1]) < 1e-6,
      "metric: diem CHINH GUA -> X,Y ~ 0")
check(loc_center.zone == "MID", "metric: diem chinh giua -> zone MID")

# Dấu của X, Y theo quy ước ảnh: X tăng sang phải, Y tăng xuống dưới
check(loc_m_near.xyz_metric[1] < 0,
      "metric: diem o PHAI TREN -> Y < 0 (dương = hướng xuống)")
check(loc_m_far.xyz_metric[1] > 0,
      "metric: diem o PHAI DUOI -> Y > 0")
# X tính theo khoảng cách tới tâm: cùng X pixel (50) → X = 0
check(abs(loc_m_near.xyz_metric[0]) < 1e-6,
      "metric: cùng cột pixel (x=50 = cx) -> X = 0")

# --- Test 5: validate input metric_depth ---
print("\n[Test 5] Validate input metric_depth")
try:
    localizer.localize(metric_map, kx=50, ky=50, img_w=mW, img_h=mH, metric_depth=True)
    check(False, "phai raise ValueError khi thieu intrinsics")
except ValueError as e:
    check("CameraIntrinsics" in str(e),
          "metric_depth=True thieu intrinsics -> ValueError ro rang")

try:
    localizer.localize(
        np.zeros((10, 10), np.float32), kx=5, ky=5,
        intrinsics=CameraIntrinsics.from_fov(10, 10), metric_depth=True,
    )
    check(False, "phai raise ValueError khi depth <= 0")
except ValueError:
    check(True, "metric depth <= 0 -> ValueError (khong chia 0)")

# --- Test 6: Batch localize ---
print("\n[Test 6] Batch localize")
kpts = [(320, 240), (100, 100), (600, 400)]
locs = localizer.localize_batch(depth_map, kpts, img_w=W, img_h=H)
check(len(locs) == 3, "batch 3 keypoints -> 3 ket qua")
print(f"  Zone: {[l.zone for l in locs]}")

locs_m = localizer.localize_batch(
    metric_map, [(50, 5), (50, 95)], img_w=mW, img_h=mH,
    intrinsics=m_intr, metric_depth=True,
)
check([l.zone for l in locs_m] == ["NEAR", "FAR"],
      "localize_batch + metric_depth -> [NEAR, FAR]")

# --- Test 7: Output formats ---
print("\n[Test 7] Output formats")
d = loc_near.to_dict()
check("zone" in d and "xyz_normalized" in d, "to_dict() co 'zone' va 'xyz_normalized'")
check("depth_m" in d and "xyz_metric" in d, "to_dict() co 'depth_m' va 'xyz_metric'")
print(f"  JSON keys: {list(d.keys())}")
print(f"\n  Str output:\n{loc_m_near}")

# --- Test 8: Intrinsics save/load + scale + pinhole ---
print("\n[Test 8] CameraIntrinsics save/load/scale/pinhole")
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "intr.json"
    intr.save(p)
    back = CameraIntrinsics.load(p)
    check(abs(back.fx - intr.fx) < 1e-9 and abs(back.cx - intr.cx) < 1e-9,
          "save/load JSON giu nguyen gia tri fx/cx")

scaled = intr.scaled(1280, 960)
check(abs(scaled.fx - intr.fx * 2) < 1e-6, "scaled(2x) -> fx nhan 2")
check(abs(scaled.cx - intr.cx * 2) < 1e-6, "scaled(2x) -> cx nhan 2")
check(scaled.width == 1280 and scaled.height == 960,
      "scaled(2x) -> luu kich thuoc moi")

ray = intr.pixel_to_ray(320.0, 240.0)
check(abs(ray[0]) < 1e-9 and abs(ray[1]) < 1e-9 and abs(ray[2] - 1) < 1e-9,
      "pixel_to_ray(principal point) -> (0,0,1)")

xyz = intr.pixel_to_metric_xyz(640.0, 240.0, 2.0)
check(xyz[0] > 0 and abs(xyz[2] - 2.0) < 1e-9,
      "pixel_to_metric_xyz: Z=depth, X>0 khi pixel o ben phai")

xyz_left = intr.pixel_to_metric_xyz(0.0, 240.0, 2.0)
check(xyz_left[0] < 0, "pixel_to_metric_xyz: X<0 khi pixel o ben trai")

# --- Test 9: Import metric_depth + validate args ---
print("\n[Test 9] Import module metric_depth + validate args")
try:
    import metric_depth
    check(hasattr(metric_depth, "MetricDepthBackend"),
          "metric_depth.MetricDepthBackend import duoc")

    try:
        metric_depth.MetricDepthBackend(intrinsics=None)
        check(False, "phai raise khi thieu intrinsics")
    except ValueError:
        check(True, "MetricDepthBackend thieu intrinsics -> ValueError")

    try:
        metric_depth.MetricDepthBackend(intrinsics=intr, domain="banana")
        check(False, "phai raise khi domain sai")
    except ValueError:
        check(True, "MetricDepthBackend domain sai -> ValueError")

    try:
        # Metric DepthART chỉ hỗ trợ TinyViM S/B/L, không có MobileNetV4
        metric_depth.MetricDepthBackend(intrinsics=intr, encoder="MNV4-S")
        check(False, "phai raise khi encoder khong ho tro")
    except ValueError:
        check(True, "MetricDepthBackend encoder khong ho tro -> ValueError")
except ImportError as e:
    check(False, f"import metric_depth that bai: {e}")

# --- Test 10: Import calibrate_camera / pipeline ---
print("\n[Test 10] Import module calibrate_camera / pipeline")
try:
    import calibrate_camera
    check("9x6" in calibrate_camera.CHESSBOARD_PATTERNS,
          "calibrate_camera co bang CHESSBOARD_PATTERNS")
    # OpenCV dùng số GÓC TRONG, không phải số ô vuông
    cols, rows = calibrate_camera.CHESSBOARD_PATTERNS["9x6"]
    check(cols == 9 and rows == 6,
          "pattern '9x6' = 9x6 GOC TRONG (dung chuan OpenCV)")
except ImportError as e:
    check(False, f"import calibrate_camera that bai: {e}")

try:
    import pipeline
    check(hasattr(pipeline, "FirePipeline3D"), "pipeline.FirePipeline3D import duoc")
    kp = pipeline.parse_keypoints("112,150 224,160")
    check(kp == [(112, 150), (224, 160)],
          "parse_keypoints('x,y x,y') tra ve danh sach diem")
    check(pipeline.parse_keypoints(None) is None, "parse_keypoints(None) -> None")
except ImportError as e:
    check(False, f"import pipeline that bai: {e}")

# --- Test 11: Multi-Fire Saliency Ranking (Huong 3 - Step 1) ---
print("\n[Test 11] Multi-Fire Saliency Ranking (Step 1)")
try:
    import pipeline
    # Check empty list
    check(pipeline.select_primary_fire([], 480, 640) is None, "select_primary_fire([]) -> None")

    # Tạo 2 detections:
    # d_ceiling: Lua phan chieu tren tran (y=40, nho, conf=0.80)
    # d_floor:   Lua that tren san (y=420, lon, conf=0.82)
    d_ceiling = pipeline.Detection(
        bbox=(200, 20, 240, 50), conf=0.80, keypoint=(220.0, 45.0)
    )
    d_floor = pipeline.Detection(
        bbox=(250, 350, 350, 430), conf=0.82, keypoint=(300.0, 425.0)
    )

    s_ceiling = pipeline.compute_saliency(d_ceiling.bbox, d_ceiling.conf, d_ceiling.keypoint, 480, 640)
    s_floor = pipeline.compute_saliency(d_floor.bbox, d_floor.conf, d_floor.keypoint, 480, 640)
    check(s_floor > s_ceiling, "Floor fire saliency > ceiling reflection saliency")

    ranked = pipeline.rank_detections_by_saliency([d_ceiling, d_floor], 480, 640)
    check(len(ranked) == 2, "rank_detections_by_saliency tra ve du 2 detections")
    check(ranked[0].is_primary is True, "Phan tu dung dau co is_primary = True")
    check(ranked[0].rank == 1, "Phan tu dung dau co rank = 1")
    check(ranked[1].rank == 2, "Phan tu thu hai co rank = 2")
    check(ranked[0] == d_floor, "Primary fire la d_floor (nguon chay sat san)")

    pri = pipeline.select_primary_fire([d_ceiling, d_floor], 480, 640)
    check(pri == d_floor, "select_primary_fire chon chinh xac d_floor")
except Exception as e:
    check(False, f"Test 11 Saliency Ranking that bai: {e}")

# --- Test 12: Multi-Instance 3D Array Output (Huong 3 - Step 2) ---
print("\n[Test 12] Multi-Instance 3D Array Output (Step 2)")
try:
    import pipeline
    localizer = FireLocalizer3D()
    mock_depth = np.full((480, 640), 0.5, dtype=np.float32)

    d1 = pipeline.Detection(bbox=(250, 350, 350, 430), conf=0.85, keypoint=(300.0, 400.0))
    d2 = pipeline.Detection(bbox=(100, 50, 150, 100), conf=0.75, keypoint=(125.0, 75.0))
    ranked_dets = pipeline.rank_detections_by_saliency([d1, d2], 480, 640)

    # Localize batch
    kpts = [(int(d.keypoint[0]), int(d.keypoint[1])) for d in ranked_dets]
    locs = localizer.localize_batch(mock_depth, kpts, img_w=640, img_h=480, model_name="mock")
    check(len(locs) == 2, "localize_batch tra ve 2 vi tri 3D")

    for d, loc in zip(ranked_dets, locs):
        d.location = loc

    check(ranked_dets[0].location is not None, "Primary fire co 3D location gan truc tiep")
    check(ranked_dets[1].location is not None, "Secondary fire co 3D location gan truc tiep")

    # Mock FrameResult
    cfg = pipeline.PipelineConfig(depth_mode="relative")
    pipe = pipeline.FirePipeline3D(cfg=cfg)
    frame_res = pipeline.FrameResult(
        detections=ranked_dets,
        locations=locs,
        depth_map=mock_depth,
        timings={"detect": 2.0, "depth": 5.0, "localize": 1.0, "annotate": 1.0},
        annotated=np.zeros((480, 640, 3), dtype=np.uint8)
    )

    summ = pipe.summary(frame_res)
    check(summ["fire_count"] == 2, "summary co fire_count = 2")
    check(summ["primary_fire"] is not None, "summary co primary_fire hop le")
    check(summ["primary_fire"]["rank"] == 1, "primary_fire co rank = 1")
    check(summ["primary_fire"]["location"] is not None, "primary_fire co du lieu 3D location")
    check(len(summ["secondary_fires"]) == 1, "summary co 1 secondary_fire")
    check(len(summ["all_fires_3d"]) == 2, "summary co mang all_fires_3d gom 2 ngọn lua")
    check(summ["all_fires_3d"][0]["rank"] == 1, "all_fires_3d sap xep dung thu tu uu tien")
except Exception as e:
    check(False, f"Test 12 Multi-Instance 3D Array that bai: {e}")

# --- Test 13: 2-Point Field Calibration (Zero-Chessboard Layer 2) ---
print("\n[Test 13] 2-Point Field Calibration (Layer 2)")
try:
    from cctv_geometry_3d import calibrate_from_two_floor_points, floor_normal_from_tilt

    K_gt = np.array([[650.0, 0.0, 320.0], [0.0, 650.0, 320.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h_gt, pitch_gt, roll_gt = 2.85, 11.5, -1.8
    n_gt = floor_normal_from_tilt(pitch_gt, roll_gt)
    uv1 = (160.0, 500.0)
    uv2 = (480.0, 445.0)
    d1 = np.array([(uv1[0] - 320.0) / 650.0, (uv1[1] - 320.0) / 650.0, 1.0])
    d2 = np.array([(uv2[0] - 320.0) / 650.0, (uv2[1] - 320.0) / 650.0, 1.0])
    X1 = (-h_gt / float(np.dot(n_gt, d1))) * d1
    X2 = (-h_gt / float(np.dot(n_gt, d2))) * d2
    D1 = float(np.sqrt(np.dot(X1, X1) - h_gt * h_gt))
    D2 = float(np.sqrt(np.dot(X2, X2) - h_gt * h_gt))
    L12 = float(np.linalg.norm(X1 - X2))

    # 13a: Known K -> recover pitch & roll
    _, _, p_hat, r_hat, rms = calibrate_from_two_floor_points(uv1, uv2, K_gt, h_gt, D1, D2, L12, solve_focal=False)
    check(abs(p_hat - pitch_gt) < 1e-3, f"2-pt calib (known K) pitch err={abs(p_hat - pitch_gt):.5f} < 1e-3 deg")
    check(abs(r_hat - roll_gt) < 1e-3, f"2-pt calib (known K) roll err={abs(r_hat - roll_gt):.5f} < 1e-3 deg")
    check(rms < 1e-4, f"2-pt calib (known K) rms={rms:.6f} < 1e-4 m")

    # 13b: Blind K -> recover pitch, roll, AND fx jointly
    K_wrong = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 320.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    _, K_hat, p_b, r_b, rms_b = calibrate_from_two_floor_points(uv1, uv2, K_wrong, h_gt, D1, D2, L12, solve_focal=True)
    check(abs(p_b - pitch_gt) < 1e-2, f"2-pt blind-FOV pitch err={abs(p_b - pitch_gt):.5f} < 1e-2 deg")
    check(abs(r_b - roll_gt) < 1e-2, f"2-pt blind-FOV roll err={abs(r_b - roll_gt):.5f} < 1e-2 deg")
    check(abs(K_hat[0, 0] - 650.0) < 0.5, f"2-pt blind-FOV fx={K_hat[0, 0]:.2f} vs 650.0")
except Exception as e:
    check(False, f"Test 13 2-Point Field Calibration that bai: {e}")

# --- Test 14: 1-Shot Static Background Elevation Prior (Scale-Drift + Clutter + Runtime) ---
print("\n[14] Test 1-Shot Static Background Elevation Prior (pure NumPy runtime)")
try:
    import time as _t
    import tempfile as _tf
    from static_elevation_prior import StaticRoomElevationPrior
    from cctv_geometry_3d import CCTVGroundPlaneLocalizer, floor_normal_from_tilt

    H_s, W_s = 240, 320
    K_s = np.array([[320.0, 0.0, 160.0], [0.0, 320.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h_s = 2.8
    n_s = floor_normal_from_tilt(20.0, 0.0)
    uu_s, vv_s = np.meshgrid(np.arange(W_s, dtype=np.float64), np.arange(H_s, dtype=np.float64))
    rx_s = (uu_s - 160.0) / 320.0
    ry_s = (vv_s - 120.0) / 320.0
    denom_s = n_s[0] * rx_s + n_s[1] * ry_s + n_s[2]
    # True room depth: floor plane + two elevated furniture blocks (0.90m desk, 1.50m shelf)
    z_true = np.where(denom_s < -0.05, -h_s / np.minimum(denom_s, -0.05), 18.0)
    z_true = np.clip(z_true, 0.5, 18.0)
    # Block 1: desk top at H=0.90m occupying ~15% of lower frame
    z_desk = -(h_s - 0.90) / np.minimum(denom_s, -0.05)
    m_desk = (vv_s >= 130) & (vv_s <= 175) & (uu_s >= 50) & (uu_s <= 135)
    z_true = np.where(m_desk, z_desk, z_true)
    # Block 2: cabinet top at H=1.45m occupying ~15% of lower frame
    z_cab = -(h_s - 1.45) / np.minimum(denom_s, -0.05)
    m_cab = (vv_s >= 115) & (vv_s <= 160) & (uu_s >= 195) & (uu_s <= 275)
    z_true = np.where(m_cab, z_cab, z_true)

    # Corrupt with severe DAv2-like affine inverse-depth drift (scale 1.85x, shift -0.04, 1.5% noise)
    rng_s = np.random.default_rng(7)
    inv_corrupt = (1.0 / z_true - (-0.04)) / 1.85
    inv_corrupt = inv_corrupt * (1.0 + rng_s.normal(0.0, 0.015, size=inv_corrupt.shape))
    raw_corrupt = 1.0 / np.clip(inv_corrupt, 0.01, 5.0)

    prior = StaticRoomElevationPrior.from_raw_depth_map(
        raw_corrupt, K_s, h_s, n_s, is_disparity=False, backend_name="unit_test"
    )
    check(prior.floor_inlier_ratio >= 0.45, f"floor inlier ratio={prior.floor_inlier_ratio:.2f} >= 0.45")
    q_flr = prior.query(160.0, 210.0)
    q_dsk = prior.query(92.0, 152.0)
    q_cab = prior.query(235.0, 138.0)
    check(not q_flr.is_elevated and q_flr.z_elev_m < 0.08, f"floor H_bg={q_flr.z_elev_m:.3f}m < 0.08m")
    check(q_dsk.is_elevated and abs(q_dsk.z_elev_m - 0.90) < 0.08, f"desk H_bg={q_dsk.z_elev_m:.3f}m vs 0.90m")
    check(q_cab.is_elevated and abs(q_cab.z_elev_m - 1.45) < 0.08, f"cabinet H_bg={q_cab.z_elev_m:.3f}m vs 1.45m")

    # Save / Load roundtrip + runtime speed (< 0.5 ms per query)
    with _tf.TemporaryDirectory() as td:
        p_npz = prior.save(Path(td) / "room_prior.npz")
        prior2 = StaticRoomElevationPrior.load(p_npz)
    t0 = _t.perf_counter()
    for _ in range(200):
        _ = prior2.query(92.0, 152.0)
    dt_ms = (_t.perf_counter() - t0) * 1000.0 / 200.0
    check(dt_ms < 0.5, f"prior query latency={dt_ms:.4f}ms < 0.5ms")

    # Integrate with CCTVGroundPlaneLocalizer (standalone prior, zero lifting head)
    loc_p = CCTVGroundPlaneLocalizer(height_m=h_s, K=K_s, n_cam=n_s, elevation_prior=prior2)
    res_dsk = loc_p.localize(92.0, 152.0, use_temporal_filter=False)
    z_gt_dsk = float(z_desk[152, 92])
    check(res_dsk is not None and abs(res_dsk.xyz_cam[2] - z_gt_dsk) < 0.15,
          f"standalone prior 3D Z={res_dsk.xyz_cam[2]:.3f}m vs GT={z_gt_dsk:.3f}m ({res_dsk.source})")
except Exception as e:
    check(False, f"Test 14 StaticRoomElevationPrior that bai: {e}")

# --- Test 15: A2 Motion-Gated Tier-0 Layer 1 Scheduler ---
print("\n[15] Test A2 Motion-Gated Tier-0 Layer 1 Scheduler")
try:
    import time as _t2
    from cctv_4layer_pipeline import AdaptiveLayer1Config, MotionGatedLayer1Gate

    gate = MotionGatedLayer1Gate(AdaptiveLayer1Config(heartbeat_interval=5))
    bg = np.full((360, 640, 3), 80, dtype=np.uint8)
    s1, r1 = gate.check(bg, has_active_track=False)
    check(s1 and r1 == "first_frame", f"frame 1 triggers scan ({r1})")
    s2, r2 = gate.check(bg, has_active_track=False)
    check((not s2) and r2 == "skip_idle", f"identical frame 2 skips idle ({r2})")
    # Dynamic flickering flame triggers scan; completely static warm porch lamp skips idle!
    bg_fire = bg.copy()
    bg_fire[140:190, 280:330] = (20, 140, 245)  # BGR orange-red flame
    s3, r3 = gate.check(bg_fire, has_active_track=False)
    check(s3 and r3 in ("motion", "warm_cue"), f"flame onset triggers ({r3})")
    s4, r4 = gate.check(bg_fire, has_active_track=False)
    check((not s4) and r4 == "skip_idle", f"frozen static warm lamp skips idle ({r4})")
    # Subtle warm flicker (delta=14 < motion_thr=18, >= warm_diff_thr=10) still triggers warm_cue!
    bg_flicker = bg_fire.copy()
    bg_flicker[140:190, 280:330] = (20, 126, 231)
    s4b, r4b = gate.check(bg_flicker, has_active_track=False)
    check(s4b and r4b in ("warm_cue", "heartbeat"), f"subtle warm flicker triggers ({r4b})")
    # Sudden flashover white-clipping burst triggers direct Tier-2 escalation
    bg_flash = bg.copy()
    bg_flash[100:220, 220:380] = (252, 252, 252)
    s_fl, r_fl = gate.check(bg_flash, has_active_track=False)
    check(s_fl and r_fl == "flashover_direct", f"flashover white burst triggers ({r_fl})")
    # Heartbeat triggers on frame 5 even if 100% static dark frame
    gate.reset()
    for _ in range(4):
        gate.check(bg, has_active_track=False)
    s5, r5 = gate.check(bg, has_active_track=False)
    check(s5 and r5 == "heartbeat", f"frame 5 triggers safety heartbeat ({r5})")
    # Active track always forces scan
    s6, r6 = gate.check(bg, has_active_track=True)
    check(s6 and r6 == "active_track", f"active track forces scan ({r6})")
    # Latency check (< 2.0 ms)
    t0 = _t2.perf_counter()
    for _ in range(100):
        gate.check(bg, has_active_track=False)
    dt_g = (_t2.perf_counter() - t0) * 1000.0 / 100.0
    check(dt_g < 2.0, f"Tier-0 gate latency={dt_g:.3f}ms < 2.0ms")
except Exception as e:
    check(False, f"Test 15 MotionGatedLayer1Gate that bai: {e}")

# --- Test 16: 1-Shot Static Background Foreground Gate (Frame-1 Static-FP Veto) ---
print("\n[16] Test 1-Shot Static Background Foreground Gate (Frame-1 Veto + Illumination + Fail-Safe)")
try:
    import time as _t3
    import tempfile as _tf3
    from static_bg_foreground_gate import StaticBackgroundForegroundGate

    rng_fg = np.random.default_rng(123)
    # Build textured indoor room with a static red carpet/lamp distractor at (120..210, 140..220)
    bg_room = rng_fg.integers(55, 95, size=(360, 640, 3), dtype=np.uint8)
    # Add non-periodic room landmarks (left cabinet, right window, floor split) so global NCC detects camera bump
    bg_room[200:, :, :] = np.clip(bg_room[200:, :, :].astype(np.int32) + 35, 0, 255).astype(np.uint8)
    bg_room[30:190, 20:110, :] = 35
    bg_room[40:170, 460:610, :] = 195
    # Pre-existing red-orange LED lamp / distractor inside bg_room
    bg_room[145:215, 130:200] = (30, 85, 225)
    bg_room[160:200, 145:185] = (60, 165, 250)

    fg_gate = StaticBackgroundForegroundGate(bg_room)
    box_dist = [125.0, 140.0, 205.0, 220.0]

    # 1) Same static distractor under sensor noise + 25% room dimming -> MUST VETO AT FRAME 1!
    fr_dim = np.clip(bg_room.astype(np.float32) * 0.75 + rng_fg.normal(0, 3.0, bg_room.shape), 0, 255).astype(np.uint8)
    dec_dim = fg_gate.evaluate_detection(fr_dim, box_dist, conf=0.92)
    check((not dec_dim.keep) and dec_dim.reason == "veto_static_bg",
          f"dimmed static distractor vetoed at Frame 1 (ncc={dec_dim.roi_ncc}, mad={dec_dim.excess_fg_mad})")

    # 2) Same static distractor under 25% room brightening -> MUST VETO AT FRAME 1!
    fr_brt = np.clip(bg_room.astype(np.float32) * 1.25 + rng_fg.normal(0, 3.0, bg_room.shape), 0, 255).astype(np.uint8)
    dec_brt = fg_gate.evaluate_detection(fr_brt, box_dist, conf=0.92)
    check((not dec_brt.keep) and dec_brt.reason == "veto_static_bg",
          f"brightened static distractor vetoed at Frame 1 (ncc={dec_brt.roi_ncc}, mad={dec_brt.excess_fg_mad})")

    # 3) Real newly-ignited flame on clean floor region -> MUST PASS AT FRAME 1!
    fr_fire = bg_room.copy()
    fr_fire[220:290, 380:440] = (20, 145, 250)
    fr_fire[235:275, 395:425] = (180, 235, 255)
    dec_fire = fg_gate.evaluate_detection(fr_fire, [375.0, 215.0, 445.0, 295.0], conf=0.80)
    check(dec_fire.keep and dec_fire.reason == "fg_emerged",
          f"new fire passed at Frame 1 (ncc={dec_fire.roi_ncc}, mad={dec_fire.excess_fg_mad}, lgain={dec_fire.luma_gain})")

    # 4) Camera bumped / panned (90px horizontal + 50px vertical shift) -> MUST FAIL-SAFE PASS!
    fr_shift = np.roll(np.roll(bg_room, 90, axis=1), 50, axis=0)
    dec_sh = fg_gate.evaluate_detection(fr_shift, box_dist, conf=0.80)
    check(dec_sh.keep and dec_sh.reason == "failsafe_bg_mismatch",
          f"camera bump triggers fail-safe pass (gncc={dec_sh.global_ncc})")

    # 5) Save/load roundtrip + < 1.5 ms/det latency
    with _tf3.TemporaryDirectory() as td3:
        p_fg = fg_gate.save(Path(td3) / "bg_ref.npz")
        fg2 = StaticBackgroundForegroundGate.load(p_fg)
    t0 = _t3.perf_counter()
    for _ in range(100):
        _ = fg2.evaluate_detection(fr_dim, box_dist, conf=0.90)
    dt_fg = (_t3.perf_counter() - t0) * 1000.0 / 100.0
    check(dt_fg < 1.5, f"ForegroundGate latency={dt_fg:.3f}ms < 1.5ms")
except Exception as e:
    check(False, f"Test 16 StaticBackgroundForegroundGate that bai: {e}")

# --- Test 17: Closed-Loop DSNT Sigma_2D -> Analytical 3D Jacobian & Precision-Weighted Temporal ---
print("\n[17] Test Closed-Loop DSNT Sigma_2D -> J Sigma_2D J^T & Uncertainty-Weighted Layer 4")
try:
    from dsnt_uncertainty import DEFAULT_DSNT_ONNX, DSNTUncertaintyEstimator, compute_heatmap_covariance_px
    from pfire_bridge import propagate_pfire_covariance_3d
    from cctv_geometry_3d import CCTVGroundPlaneLocalizer, floor_normal_from_tilt

    # 1) Exact heatmap moment check: tight peak vs vertically blurred smoky heatmap
    yy, xx = np.meshgrid(np.arange(32, dtype=np.float64), np.arange(32, dtype=np.float64), indexing="ij")
    h_tight = np.exp(-((xx - 16.0) ** 2 + (yy - 20.0) ** 2) / (2.0 * 1.2 ** 2))
    h_tight /= h_tight.sum()
    h_smoke = np.exp(-((xx - 16.0) ** 2 / (2.0 * 2.0 ** 2) + (yy - 20.0) ** 2 / (2.0 * 7.5 ** 2)))
    h_smoke /= h_smoke.sum()
    bounds_t = (100, 100, 228, 228)
    _, _, cov_tight, ent_t, _ = compute_heatmap_covariance_px(h_tight, bounds_t, 166.0, 182.0)
    _, _, cov_smoke, ent_s, _ = compute_heatmap_covariance_px(h_smoke, bounds_t, 166.0, 182.0)
    sv_t, sv_s = float(np.sqrt(cov_tight[1, 1])), float(np.sqrt(cov_smoke[1, 1]))
    check(sv_s > 3.0 * sv_t and ent_s > ent_t, f"smoke sigma_v={sv_s:.2f}px > 3x tight={sv_t:.2f}px (ent {ent_s:.2f}>{ent_t:.2f})")

    # 2) Anisotropic 3D Jacobian propagation: vertical sigma_v amplifies Z much more than horizontal sigma_u
    K_u = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 320.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n_u = floor_normal_from_tilt(12.0, 0.0)
    c3_u, s3_u = propagate_pfire_covariance_3d(320.0, 400.0, K_u, n_u, 2.8, cov_2d_px=np.diag([100.0, 1.0]))
    c3_v, s3_v = propagate_pfire_covariance_3d(320.0, 400.0, K_u, n_u, 2.8, cov_2d_px=np.diag([1.0, 100.0]))
    check(s3_v[2] > 5.0 * s3_u[2], f"vertical pixel var amplifies sigma_Z={s3_v[2]:.3f}m > 5x horiz={s3_u[2]:.3f}m")
    eig_min = float(np.min(np.linalg.eigvalsh(c3_v)))
    check(eig_min >= -1e-9, f"Sigma_3D is symmetric PSD (min eig={eig_min:.2e})")

    # 3) Closed-loop uncertainty-weighted temporal EMA resists smoky outlier frame!
    loc_fixed = CCTVGroundPlaneLocalizer(height_m=2.8, K=K_u, n_cam=n_u, jump_gate_m=None, ema_alpha=0.65)
    loc_unc = CCTVGroundPlaneLocalizer(height_m=2.8, K=K_u, n_cam=n_u, jump_gate_m=None, ema_alpha=0.65)
    r0_f = loc_fixed.localize(320.0, 420.0, use_temporal_filter=True)
    r0_u = loc_unc.localize(320.0, 420.0, use_temporal_filter=True, cov_2d_px=cov_tight)
    # Next frame: sudden smoke shifts detected ky upward by 12px AND spikes cov_smoke!
    r1_f = loc_fixed.localize(320.0, 408.0, use_temporal_filter=True)
    r1_u = loc_unc.localize(320.0, 408.0, use_temporal_filter=True, cov_2d_px=cov_smoke)
    drift_f = float(np.linalg.norm(r1_f.xyz_cam - r0_f.xyz_cam))
    drift_u = float(np.linalg.norm(r1_u.xyz_cam - r0_u.xyz_cam))
    check(drift_u < 0.55 * drift_f, f"uncertainty-weighted EMA cuts smoke spike drift: {drift_u:.3f}m < 0.55*{drift_f:.3f}m")

    # 4) Real ONNX DSNTUncertaintyEstimator smoke test (if v6_dsnt_refiner.onnx present)
    if DEFAULT_DSNT_ONNX.exists():
        est = DSNTUncertaintyEstimator(DEFAULT_DSNT_ONNX)
        dummy_fire = np.full((360, 640, 3), 40, dtype=np.uint8)
        dummy_fire[150:230, 280:340] = (30, 150, 250)
        ures = est.estimate(dummy_fire, [280.0, 150.0, 340.0, 230.0], 310.0, 220.0)
        check(ures is not None and ures.cov_2d_px.shape == (2, 2) and ures.sigma_v_px >= 1.5,
              f"real DSNT ONNX returns valid Sigma_2D (su={ures.sigma_u_px:.2f}px, sv={ures.sigma_v_px:.2f}px)")
except Exception as e:
    check(False, f"Test 17 Closed-Loop DSNT Uncertainty that bai: {e}")

# --- Test 18: Stage-2 Context ROI Verifier (4-Ch MobileNetV3-Small on 2.5x Context) ---
print("\n[18] Test Stage-2 Context ROI Verifier (4-Ch RGB + M_box @ 160x160)")
try:
    import time as _time
    from stage2_roi_verifier import (
        DEFAULT_STAGE2_VERIFIER_ONNX,
        Stage2ContextROIVerifier,
        Stage2VerifierConfig,
        extract_context_crop_4ch,
    )
    from temporal_layer4 import Layer1Detection

    # 1) 4-channel tensor geometry & M_box alignment test (including border clipping!)
    img_t = np.full((360, 640, 3), 100, dtype=np.uint8)
    x4_mid = extract_context_crop_4ch(img_t, [280.0, 140.0, 340.0, 210.0], crop_size=160, ctx_scale=2.5)
    check(x4_mid is not None and x4_mid.shape == (1, 4, 160, 160) and x4_mid.dtype == np.float32,
          f"4ch tensor shape={None if x4_mid is None else x4_mid.shape} float32")
    m_area = float(x4_mid[0, 3].mean())
    check(0.08 <= m_area <= 0.25, f"M_box occupies expected 2.5x context fraction ({m_area:.3f})")

    x4_edge = extract_context_crop_4ch(img_t, [0.0, 0.0, 35.0, 40.0], crop_size=160, ctx_scale=2.5)
    check(x4_edge is not None and x4_edge.shape == (1, 4, 160, 160) and float(x4_edge[0, 3].max()) == 1.0,
          "border-padded corner bbox produces valid 4ch tensor with M_box=1.0")

    # 2) Real ONNX inference + latency + filter_detections test (if weights exported)
    if DEFAULT_STAGE2_VERIFIER_ONNX.exists():
        ver = Stage2ContextROIVerifier(DEFAULT_STAGE2_VERIFIER_ONNX, cfg=Stage2VerifierConfig(ver_thr=0.50))
        _ = ver.score_roi(img_t, [280.0, 140.0, 340.0, 210.0])  # warmup
        t0 = _time.perf_counter()
        p_neg = ver.score_roi(img_t, [280.0, 140.0, 340.0, 210.0])
        lat_ms = (_time.perf_counter() - t0) * 1000.0
        check(0.0 <= p_neg <= 1.0 and lat_ms < 40.0,
              f"Stage-2 ONNX valid prob={p_neg:.3f}, CPU latency={lat_ms:.2f}ms (<40ms)")
        d_list = [Layer1Detection(box_xyxy=[280.0, 140.0, 340.0, 210.0], conf=0.35, kx=310.0, ky=205.0, kpt_vis=0.9)]
        kept, decs = ver.filter_detections(img_t, d_list)
        check(len(decs) == 1 and ver.stats["checked"] == 1,
              f"filter_detections ran cleanly (kept={len(kept)}, reason={decs[0].reason})")
except Exception as e:
    check(False, f"Test 18 Stage-2 Context ROI Verifier that bai: {e}")

# --- Test 19: Full Anisotropic 3D Information/Kalman Filter (J Sigma_2D J^T) ---
print("\n[19] Test Full Anisotropic 3D Information/Kalman Filter (J Sigma_2D J^T)")
try:
    import time as _time
    from anisotropic_3d_filter import (
        Anisotropic3DInformationFilter,
        AnisotropicFilterConfig,
        build_full_rank_measurement_cov,
        ensure_spd,
    )
    from cctv_geometry_3d import CCTVGroundPlaneLocalizer, floor_normal_from_tilt
    from pfire_bridge import propagate_pfire_covariance_3d

    # 1) Rank-2 J Sigma_2D J^T is lifted to a symmetric, strictly SPD covariance
    n_cam = floor_normal_from_tilt(18.0, 0.0)
    xyz_ref = np.array([0.35, -0.20, 3.10], dtype=np.float64)
    J = np.array([[0.020, 0.004], [0.003, 0.015], [0.010, -0.006]], dtype=np.float64)
    sigma_2d = np.diag([2.0 ** 2, 16.0 ** 2])
    rank2_cov = J @ sigma_2d @ J.T
    for elevated in (False, True):
        cfg = AnisotropicFilterConfig()
        R = build_full_rank_measurement_cov(rank2_cov, n_cam, xyz_ref, is_elevated=elevated, cfg=cfg)
        eig = np.linalg.eigvalsh(R)
        check(
            R.shape == (3, 3)
            and np.allclose(R, R.T, atol=1e-12)
            and float(eig.min()) > 0.0
            and int(np.linalg.matrix_rank(R, tol=1e-12)) == 3,
            f"full-rank measurement cov is symmetric SPD (elevated={elevated}, min_eig={eig.min():.3e}, rank=3)",
        )
        iso_cfg = AnisotropicFilterConfig(isotropic_r_ablation=True)
        R_iso = build_full_rank_measurement_cov(rank2_cov, n_cam, xyz_ref, is_elevated=elevated, cfg=iso_cfg)
        check(
            np.allclose(np.trace(R_iso), np.trace(R), rtol=1e-10, atol=1e-12)
            and np.allclose(R_iso - np.diag(np.diag(R_iso)), 0.0, atol=1e-12),
            f"isotropic-r ablation preserves trace and zeros off-diagonals (elevated={elevated})",
        )

    # 2) Directional decoupling under simultaneous lateral spread (+25px) + vertical smoke blur (-12px, sigma_v=16px)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 320.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cov_crisp = np.diag([2.0 ** 2, 2.0 ** 2])
    cov_smoke = np.diag([2.0 ** 2, 16.0 ** 2])
    aniso = CCTVGroundPlaneLocalizer(2.8, K, pitch_deg=18.0, jump_gate_m=None, temporal_mode="anisotropic_info")
    scalar = CCTVGroundPlaneLocalizer(2.8, K, pitch_deg=18.0, jump_gate_m=None, temporal_mode="scalar_ema")
    r0_a = aniso.localize(320.0, 420.0, cov_2d_px=cov_crisp)
    r0_s = scalar.localize(320.0, 420.0, cov_2d_px=cov_crisp)
    r1_aniso = aniso.localize(345.0, 408.0, cov_2d_px=cov_smoke)
    r1_scalar = scalar.localize(345.0, 408.0, cov_2d_px=cov_smoke)
    r_lat_gt = aniso.localize(345.0, 420.0, cov_2d_px=cov_crisp, use_temporal_filter=False)
    lateral_err_aniso = abs(float(r1_aniso.xyz_cam[0]) - float(r_lat_gt.xyz_cam[0]))
    lateral_err_scalar = abs(float(r1_scalar.xyz_cam[0]) - float(r_lat_gt.xyz_cam[0]))
    depth_spike_aniso = abs(float(r1_aniso.xyz_cam[2]) - float(r0_a.xyz_cam[2]))
    check(
        r1_aniso.k_lateral is not None
        and r1_aniso.k_depth is not None
        and r1_aniso.k_lateral > 2.5 * r1_aniso.k_depth,
        f"directional gain decoupling k_lat={r1_aniso.k_lateral:.4f} > 2.5*k_depth={r1_aniso.k_depth:.4f}",
    )
    check(
        lateral_err_aniso < lateral_err_scalar,
        f"anisotropic lateral X error smaller (aniso={lateral_err_aniso:.4f}m < scalar={lateral_err_scalar:.4f}m)",
    )
    check(
        depth_spike_aniso < 0.45,
        f"anisotropic depth spike remains suppressed (dZ={depth_spike_aniso:.4f}m < 0.45m)",
    )

    # 3) Moderate in-gate outlier activates Mahalanobis Huber inflation & preserves symmetric PSD covariance
    cfg = AnisotropicFilterConfig()
    filt = Anisotropic3DInformationFilter(cfg)
    z0 = np.array([0.0, 0.0, 3.0])
    R0 = np.diag([0.01 ** 2, 0.01 ** 2, 0.01 ** 2])
    filt.update(z0, R0, n_cam)
    out = filt.update(np.array([0.50, 0.0, 3.0]), R0, n_cam, jump_gate_m=0.85)
    eig_out = np.linalg.eigvalsh(out.cov_3d)
    check(
        out.huber_scale > 1.0
        and np.allclose(out.cov_3d, out.cov_3d.T, atol=1e-12)
        and float(eig_out.min()) >= -1e-12,
        f"Mahalanobis Huber inflation preserves symmetric PSD cov (scale={out.huber_scale:.3f}, min_eig={eig_out.min():.3e})",
    )

    # 4) Hard outlier holds on frame 1 and accepts after confirm_frames=2 consecutive frames
    gated = Anisotropic3DInformationFilter(cfg)
    gated.update(z0, R0, n_cam)
    z_far = np.array([2.0, 0.0, 3.0])
    hold = gated.update(z_far, R0, n_cam, jump_gate_m=0.85, confirm_frames=2)
    confirm = gated.update(z_far, R0, n_cam, jump_gate_m=0.85, confirm_frames=2)
    check(
        hold.source == "gated_hold" and confirm.source != "gated_hold",
        f"hard gate holds frame 1 and resets on frame 2 (sources={hold.source},{confirm.source})",
    )

    # 5) Warmed-up CPU update latency < 500 us
    bench = Anisotropic3DInformationFilter(cfg)
    bench.update(z0, R0, n_cam)
    t0 = _time.perf_counter()
    for _ in range(100):
        bench.update(z0 + np.array([0.001, 0.0, 0.0]), R0, n_cam)
    mean_us = (_time.perf_counter() - t0) * 1.0e6 / 100.0
    check(mean_us < 500.0, f"anisotropic filter CPU update latency={mean_us:.1f}us (<500us)")
except Exception as e:
    check(False, f"Test 19 Full Anisotropic 3D Information/Kalman Filter that bai: {e}")

# --- Test 20: Monocular Ray-Plane Theory (Theorems 1 & 2) & Conformalized Anisotropic 3D Ellipsoids (Theorem 3) ---
print("\n[20] Test Monocular Ray-Plane Theory (Theorems 1 & 2) & Conformalized Anisotropic 3D Ellipsoids (Theorem 3)")
try:
    import tempfile as _tempfile20
    import time as _time20

    from cctv_geometry_3d import floor_normal_from_tilt
    from monocular_fire_theory import (
        analyze_elevation_identifiability,
        compute_crlb_3d,
        compute_ray_plane_jacobians,
        run_monte_carlo_theory_validation,
        verify_jacobians_finite_diff,
    )
    from conformal_3d_ellipsoid import (
        MondrianConformal3DCalibrator,
        SplitConformal3DCalibrator,
        mahalanobis_score,
    )

    rng20 = np.random.default_rng(20250320)
    K20 = np.array(
        [[720.0, 0.0, 320.0], [0.0, 720.0, 240.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    tilt20, roll20, h20 = 18.0, 2.5, 2.8
    n20 = floor_normal_from_tilt(tilt20, roll20)
    uv20 = (365.0, 430.0)

    fd20 = verify_jacobians_finite_diff(
        uv20[0], uv20[1], K20, tilt20, roll20, h20
    )
    check(
        fd20["rel_err_J_pix"] < 1e-6
        and fd20["rel_err_J_alpha"] < 1e-6
        and fd20["rel_err_J_h"] < 1e-6,
        f"Theorem 1 analytical Jacobians match central finite differences "
        f"(pix={fd20['rel_err_J_pix']:.2e}, alpha={fd20['rel_err_J_alpha']:.2e}, h={fd20['rel_err_J_h']:.2e})",
    )

    a20 = compute_ray_plane_jacobians(
        uv20[0], uv20[1], K20, n20, h20, roll_deg=roll20
    )
    crlb20 = compute_crlb_3d(
        a20,
        np.diag([1.25 ** 2, 1.25 ** 2]),
        sigma_pitch_rad=np.deg2rad(0.15),
        sigma_h_m=0.025,
    )
    shares20 = (
        crlb20["pix_share_pct"]
        + crlb20["pitch_share_pct"]
        + crlb20["height_share_pct"]
    )
    check(
        abs(a20.anisotropy_ratio_exact - a20.anisotropy_ratio_asymptotic)
        / a20.anisotropy_ratio_asymptotic
        < 0.15
        and np.allclose(crlb20["cov_total"], crlb20["cov_total"].T, atol=1e-12)
        and float(np.min(np.linalg.eigvalsh(crlb20["cov_total"]))) >= -1e-12
        and abs(shares20 - 100.0) <= 1e-6,
        f"Theorem 1 anisotropy/CRLB valid (ratio={a20.anisotropy_ratio_exact:.3f}, "
        f"PSD min eig={np.min(np.linalg.eigvalsh(crlb20['cov_total'])):.2e}, shares={shares20:.9f}%)",
    )

    mc20 = run_monte_carlo_theory_validation(
        K20, height_m=h20, tilt_deg=tilt20, pixel_sigma_px=1.0,
        n_trials=1500, seed=20250320
    )
    linear_rows20 = [
        row for row in mc20["sweep"] if row["grazing_angle_deg"] >= 10.0
    ]
    max_mc_diff20 = max(row["relative_difference_pct"] for row in linear_rows20)
    check(
        max_mc_diff20 < 5.0,
        f"non-linear Monte Carlo agrees with Theorem 1 in linear regime "
        f"(max relative RMSE error={max_mc_diff20:.2f}%)",
    )

    elev20 = analyze_elevation_identifiability(
        uv20[0], uv20[1], K20, n20, h20, true_z_elev_m=0.75,
        sigma_z_elev_m=0.10
    )
    check(
        abs(elev20.overshoot_m - elev20.theoretical_overshoot_r) < 1e-10
        and abs(elev20.overshoot_m - elev20.theoretical_overshoot_sin) < 1e-10
        and elev20.strict_gain_condition_met,
        f"Theorem 2 overshoot identity and strict gain hold "
        f"(overshoot={elev20.overshoot_m:.9f}m)",
    )

    df20, n_cal20, n_test20 = 3.0, 400, 1000
    scale20 = np.array([1.0, 1.0, 6.0], dtype=np.float64)
    cov20 = np.diag(scale20 ** 2)
    def student_t20(n):
        z = rng20.normal(size=(n, 3))
        chi = rng20.chisquare(df20, size=n)
        return z * scale20 / np.sqrt(chi[:, None] / df20)

    errors_cal20 = student_t20(n_cal20)
    errors_test20 = student_t20(n_test20)
    covs_cal20 = np.repeat(cov20[None, :, :], n_cal20, axis=0)
    covs_test20 = np.repeat(cov20[None, :, :], n_test20, axis=0)
    cal20 = SplitConformal3DCalibrator(reg_sigma_m=0.10).fit(
        errors_cal20, covs_cal20
    )
    eval20 = cal20.evaluate(errors_test20, covs_test20, alpha=0.05)
    check(
        eval20["coverage_pct"] >= 93.0
        and eval20["coverage_pct"] > eval20["parametric_coverage_pct"],
        f"Theorem 3 Student-t coverage is valid and beats Gaussian "
        f"(conformal={eval20['coverage_pct']:.2f}%, Gaussian={eval20['parametric_coverage_pct']:.2f}%)",
    )

    check(
        eval20["volume_reduction_ratio"] > 2.5,
        f"anisotropic conformal ellipsoid is smaller than isotropic ball "
        f"(reduction ratio={eval20['volume_reduction_ratio']:.3f})",
    )

    center20 = np.array([0.2, -0.1, 4.0], dtype=np.float64)
    ell20 = cal20.predict_ellipsoid(center20, cov20, alpha=0.05)
    xyz_gt20 = center20 + errors_test20[0]
    score20 = mahalanobis_score(
        xyz_gt20 - center20, cov20, reg_sigma=0.10
    )
    check(
        ell20.contains(xyz_gt20) == (score20 <= ell20.q_radius),
        "ellipsoid.contains agrees with Mahalanobis score threshold "
        f"(score={score20:.6f}, q={ell20.q_radius:.6f})",
    )

    floor20 = rng20.normal(0.0, 0.8, size=(40, 3))
    elevated20 = rng20.normal(0.0, 2.0, size=(40, 3))
    errors_m20 = np.vstack([floor20, elevated20])
    covs_m20 = np.repeat(np.eye(3)[None, :, :], 80, axis=0)
    groups20 = np.array(["floor"] * 40 + ["elevated"] * 40)
    mond20 = MondrianConformal3DCalibrator(
        reg_sigma_m=0.10, min_group_size=8
    ).fit(errors_m20, covs_m20, groups20)
    q_floor20 = mond20.group_q["floor"][0.05]
    q_elev20 = mond20.group_q["elevated"][0.05]
    with _tempfile20.TemporaryDirectory() as td20:
        p20 = Path(td20) / "mondrian.json"
        mond20.save_json(p20)
        mond_back20 = MondrianConformal3DCalibrator.load_json(p20)
    check(
        q_elev20 > q_floor20
        and abs(mond_back20.group_q["floor"][0.05] - q_floor20) < 1e-12
        and abs(mond_back20.group_q["elevated"][0.05] - q_elev20) < 1e-12,
        f"Mondrian strata separate and JSON round-trip preserves quantiles "
        f"(floor={q_floor20:.6f}, elevated={q_elev20:.6f})",
    )

    t0_20 = _time20.perf_counter()
    for _ in range(500):
        _ = mahalanobis_score(errors_test20[0], cov20, reg_sigma=0.10)
        _ = cal20.predict_ellipsoid(center20, cov20, alpha=0.05)
    mean_us20 = (_time20.perf_counter() - t0_20) * 1.0e6 / 500.0
    check(
        mean_us20 < 250.0,
        f"CPU Mahalanobis + ellipsoid query latency={mean_us20:.1f}us/query (<250us)",
    )
except Exception as e:
    check(False, f"Test 20 Monocular Theory and Conformal 3D that bai: {e}")

# --- Test 21: Priority-1 Pipeline Wiring (dist_coeffs, default anisotropic_info, Conformal 3D) ---
print("\n[21] Test Priority-1 Pipeline Wiring (dist_coeffs, default anisotropic_info, Conformal 3D)")
try:
    import json as _json21
    import tempfile as _tempfile21
    import cv2 as _cv2_21
    from cctv_geometry_3d import CCTVGroundPlaneLocalizer, floor_normal_from_tilt
    from cctv_4layer_pipeline import CameraCalibrationProfile
    from conformal_3d_ellipsoid import DEFAULT_CONFORMAL_CALIBRATOR_PATH, MondrianConformal3DCalibrator
    from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine

    K21 = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h21 = 2.8
    pitch21, roll21 = 20.0, 2.0
    n21 = floor_normal_from_tilt(pitch21, roll21)
    dist21 = np.array([-0.28, 0.08, 0.0, 0.0, -0.01], dtype=np.float64)

    check(
        CCTVGroundPlaneLocalizer(h21, K21).temporal_mode == "anisotropic_info",
        "CCTVGroundPlaneLocalizer default temporal_mode is anisotropic_info",
    )
    check(
        Layer4Config().temporal_3d_mode == "anisotropic_info",
        "Layer4Config default temporal_3d_mode is anisotropic_info",
    )

    # Known off-axis 3D floor point projected with radial distortion
    r_gt = np.array([(980.0 - 640.0) / 900.0, (520.0 - 360.0) / 900.0, 1.0], dtype=np.float64)
    X_gt = (-h21 / float(np.dot(n21, r_gt))) * r_gt
    uv_d, _ = _cv2_21.projectPoints(
        X_gt.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K21, dist21
    )
    u_d, v_d = float(uv_d[0, 0, 0]), float(uv_d[0, 0, 1])

    X_undist, _ = CCTVGroundPlaneLocalizer(h21, K21, n_cam=n21, dist_coeffs=dist21).intersect_floor(u_d, v_d)
    X_raw, _ = CCTVGroundPlaneLocalizer(h21, K21, n_cam=n21).intersect_floor(u_d, v_d)
    err_undist = float(np.linalg.norm(X_undist - X_gt))
    err_raw = float(np.linalg.norm(X_raw - X_gt))
    check(err_undist < 1e-6, f"single-point undistort intersect_floor err={err_undist:.2e}m (<1e-6m)")
    check(err_raw > 0.02, f"raw distorted ray err={err_raw:.4f}m (>0.02m without dist_coeffs)")

    # 2-point field calibration with dist_coeffs + JSON round-trip
    r1 = np.array([(320.0 - 640.0) / 900.0, (510.0 - 360.0) / 900.0, 1.0], dtype=np.float64)
    r2 = np.array([(960.0 - 640.0) / 900.0, (560.0 - 360.0) / 900.0, 1.0], dtype=np.float64)
    X1 = (-h21 / float(np.dot(n21, r1))) * r1
    X2 = (-h21 / float(np.dot(n21, r2))) * r2
    p12_d, _ = _cv2_21.projectPoints(
        np.vstack([X1, X2]).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K21, dist21
    )
    d1_horiz = float(np.sqrt(max(0.0, float(np.dot(X1, X1)) - h21 * h21)))
    d2_horiz = float(np.sqrt(max(0.0, float(np.dot(X2, X2)) - h21 * h21)))
    pair_d = float(np.linalg.norm(X1 - X2))
    prof_2pt = CameraCalibrationProfile.from_two_floor_points(
        1280, 720, h21,
        p12_d[0, 0].tolist(), p12_d[1, 0].tolist(),
        d1_horiz, d2_horiz, pair_dist_m=pair_d, K_prior=K21, dist_coeffs=dist21,
    )
    check(
        abs(prof_2pt.pitch_deg - pitch21) < 0.05 and abs(prof_2pt.roll_deg - roll21) < 0.05,
        f"2-pt field calib with dist_coeffs recovers pitch={prof_2pt.pitch_deg:.3f} roll={prof_2pt.roll_deg:.3f}",
    )
    with _tempfile21.TemporaryDirectory() as td21:
        jp21 = Path(td21) / "calib.json"
        jp21.write_text(_json21.dumps({
            "K": prof_2pt.K.tolist(),
            "height_m": prof_2pt.height_m,
            "pitch_deg": prof_2pt.pitch_deg,
            "roll_deg": prof_2pt.roll_deg,
            "n_cam": prof_2pt.floor_normal().tolist(),
            "dist_coeffs": prof_2pt.dist_coeffs.tolist(),
        }), encoding="utf-8")
        prof_back = CameraCalibrationProfile.from_json(jp21)
    check(
        prof_back.dist_coeffs is not None and float(np.max(np.abs(prof_back.dist_coeffs - dist21))) < 1e-12,
        "CameraCalibrationProfile.from_json preserves dist_coeffs",
    )

    # Layer4TemporalEngine + MondrianConformal3DCalibrator end-to-end 2-frame check
    cal21 = MondrianConformal3DCalibrator.load_json(DEFAULT_CONFORMAL_CALIBRATOR_PATH)
    cfg21 = Layer4Config(
        min_hits=2, enable_static_filter=False,
        enable_pfire_footprint_clamp=False, enable_horizon_ceiling_filter=False,
    )
    eng21 = Layer4TemporalEngine(
        cfg=cfg21, default_K=K21, default_height_m=h21, default_n_cam=n21,
        default_dist_coeffs=dist21, conformal_calibrator=cal21,
    )
    det21 = Layer1Detection(
        box_xyxy=[u_d - 20.0, v_d - 50.0, u_d + 20.0, v_d + 5.0],
        conf=0.90, kx=u_d, ky=v_d, cov_2d_px=np.diag([4.0, 4.0]),
    )
    outs21 = []
    for _ in range(2):
        outs21 = eng21.step([det21], image_size=(1280, 720))
    loc21 = outs21[0].location_3d
    ell21 = loc21.conformal_ellipsoid
    check(
        ell21 is not None
        and ell21.stratum == "floor"
        and ell21.q_radius > 0.0
        and ell21.volume_m3 > 0.0
        and ell21.contains(X_gt),
        f"Layer4 conformal ellipsoid valid (stratum={ell21.stratum}, q={ell21.q_radius:.3f}, vol={ell21.volume_m3:.4f}m3)",
    )
except Exception as e:
    check(False, f"Test 21 Priority-1 Pipeline Wiring that bai: {e}")

# --- Test 22: Priority-2 Heteroscedastic Lifting Head & Bayesian Mixture of Planes ---
print("\n[22] Test Priority-2 Heteroscedastic Lifting Head & Bayesian Mixture of Planes")
try:
    import tempfile as _tempfile22
    import time as _time22
    from cctv_geometry_3d import (
        CCTVDirectLiftingHead,
        CCTVGroundPlaneLocalizer,
        DEFAULT_LIFTING_WEIGHTS,
        LEGACY_CTX_LIFTING_WEIGHTS,
        floor_normal_from_tilt,
    )
    from static_elevation_prior import (
        ElevationPriorQuery,
        PlaneMixturePosterior,
        PlaneMode,
        StaticRoomElevationPrior,
    )

    K22 = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 320.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h22 = 2.8
    n22 = floor_normal_from_tilt(22.0, 0.0)
    box22 = [300.0, 290.0, 340.0, 370.0]

    def _make_synth_head(td_path: Path, name: str, out_dim: int, b2_vals, in_dim: int = 22) -> CCTVDirectLiftingHead:
        p = td_path / name
        hid = 8
        np.savez(
            str(p),
            feat_mean=np.zeros(in_dim, dtype=np.float32),
            feat_std=np.ones(in_dim, dtype=np.float32),
            w0=np.zeros((hid, in_dim), dtype=np.float32),
            b0=np.zeros(hid, dtype=np.float32),
            w1=np.zeros((hid, hid), dtype=np.float32),
            b1=np.zeros(hid, dtype=np.float32),
            w2=np.zeros((out_dim, hid), dtype=np.float32),
            b2=np.asarray(b2_vals, dtype=np.float32),
            elev_thresh=np.array([0.5], dtype=np.float32),
            log_var_ze_bounds=np.array([-6.0, 0.5], dtype=np.float32),
            log_var_lz_bounds=np.array([-6.5, 0.0], dtype=np.float32),
        )
        return CCTVDirectLiftingHead(p, elev_thresh=None)

    with _tempfile22.TemporaryDirectory() as td22_s:
        td22 = Path(td22_s)

        # 1. Legacy 3-output head (real legacy ctx weights if available, else synthetic)
        if Path(LEGACY_CTX_LIFTING_WEIGHTS).exists():
            hd_leg = CCTVDirectLiftingHead(LEGACY_CTX_LIFTING_WEIGHTS)
        else:
            hd_leg = _make_synth_head(td22, "leg3.npz", 3, [2.0, 1.1, np.log(5.0)])
        t3 = hd_leg.predict(320.0, 360.0, box22, 640, 640, K22, h22, n22, frame_bgr=None)
        t5 = hd_leg.predict_with_uncertainty(320.0, 360.0, box22, 640, 640, K22, h22, n22, frame_bgr=None)
        check(
            (not hd_leg.is_heteroscedastic)
            and len(t3) == 3
            and len(t5) == 5
            and t5[3] is None
            and t5[4] is None
            and all(abs(float(t3[i]) - float(t5[i])) < 1e-12 for i in range(3)),
            f"legacy 3-out head: is_hetero={hd_leg.is_heteroscedastic}, sigmas=({t5[3]}, {t5[4]})",
        )

        # 2. Synthetic 5-output head: positive and bounded sigmas
        hd_het = _make_synth_head(td22, "het5.npz", 5, [3.0, 1.20, np.log(5.0), -20.0, 20.0])
        ep_h, ze_h, zd_h, sig_ze, sig_zd = hd_het.predict_with_uncertainty(
            320.0, 360.0, box22, 640, 640, K22, h22, n22, frame_bgr=None
        )
        sig_ze_lo = float(np.exp(0.5 * (-6.0)))
        sig_lz_hi = float(np.exp(0.5 * 0.0))
        check(
            hd_het.is_heteroscedastic
            and sig_ze is not None
            and sig_zd is not None
            and sig_ze > 0.0
            and sig_zd > 0.0
            and abs(sig_ze - sig_ze_lo) < 1e-5
            and abs(sig_zd - zd_h * sig_lz_hi) < 1e-4,
            f"synthetic 5-out head bounded sigmas: sig_ze={sig_ze:.4f} (lo={sig_ze_lo:.4f}), sig_zd={sig_zd:.4f}",
        )

        # 3. extract_plane_modes recovers floor 0.0, desk 0.90, cabinet 1.35 while suppressing steep wall ramp
        H22, W22 = 120, 120
        elev_map = np.zeros((H22, W22), dtype=np.float32)
        elev_map[60:95, 10:55] = 0.90
        elev_map[20:55, 65:110] = 1.35
        # Steep vertical wall ramp (0.25 m/px > 0.12 m/px) across a narrow strip spanning 0.35..2.35 m
        ramp_cols = np.linspace(0.35, 2.35, 8, dtype=np.float32)
        elev_map[10:110, 56:64] = ramp_cols[None, :]
        depth_map = np.full((H22, W22), 5.0, dtype=np.float32)
        prior22 = StaticRoomElevationPrior(
            elevation_map_m=elev_map,
            depth_map_m=depth_map,
            fit_scale_a=1.0,
            fit_shift_b=0.0,
            floor_inlier_ratio=0.80,
            floor_rel_mae=0.01,
            backend_name="synth_test22",
        )
        modes22 = prior22.extract_plane_modes()
        m_heights = [m.height_m for m in modes22]
        has_floor = any(abs(h - 0.0) <= 0.06 for h in m_heights)
        has_desk = any(abs(h - 0.90) <= 0.06 for h in m_heights)
        has_cab = any(abs(h - 1.35) <= 0.06 for h in m_heights)
        check(
            has_floor and has_desk and has_cab and len(modes22) <= 4,
            f"extract_plane_modes recovered modes={[round(h, 3) for h in m_heights]}",
        )

        # 3b. save()/load() round-trip + h_iqr_m on flat vs ramp
        p_npz22 = prior22.save(td22 / "prior22.npz")
        prior22_rt = StaticRoomElevationPrior.load(p_npz22)
        q_flat = prior22_rt.query(85.0, 35.0, patch_radius=2)
        q_ramp = prior22_rt.query(60.0, 60.0, patch_radius=2)
        check(
            q_flat.h_iqr_m < 0.01 and q_ramp.h_iqr_m > 0.15 and len(prior22_rt.extract_plane_modes()) == len(modes22),
            f"prior save/load + h_iqr_m: flat={q_flat.h_iqr_m:.3f}, ramp={q_ramp.h_iqr_m:.3f}",
        )

        # 4. infer_elevation_posterior snaps z_pred=1.12, sigma_z=0.12 toward 1.35 m when clean/confident
        post_snap = prior22.infer_elevation_posterior(1.12, 0.12, prior_q=q_flat)
        check(
            isinstance(post_snap, PlaneMixturePosterior)
            and abs(post_snap.z_mean_m - 1.35) < 0.08
            and post_snap.outlier_weight < 0.35,
            f"MoP snap clean: 1.12 -> {post_snap.z_mean_m:.3f}m (w_out={post_snap.outlier_weight:.3f})",
        )

        # 5. infer_elevation_posterior rejects corrupted H_bg (only mode at 2.6 m)
        elev_bad = np.full((60, 60), 2.60, dtype=np.float32)
        prior_bad = StaticRoomElevationPrior(
            elevation_map_m=elev_bad,
            depth_map_m=np.full((60, 60), 5.0, dtype=np.float32),
            fit_scale_a=1.0,
            fit_shift_b=0.0,
            floor_inlier_ratio=0.40,
            floor_rel_mae=0.05,
            backend_name="synth_corrupt",
        )
        q_bad = prior_bad.query(30.0, 30.0, patch_radius=2)
        post_rej = prior_bad.infer_elevation_posterior(1.12, 0.10, prior_q=q_bad)
        check(
            post_rej.outlier_weight > 0.80 and abs(post_rej.z_mean_m - 1.12) < 0.15,
            f"MoP reject corrupt 2.6m: 1.12 -> {post_rej.z_mean_m:.3f}m (w_out={post_rej.outlier_weight:.3f})",
        )

        # 6. Heteroscedastic IV-fusion shifts weight away from plane when sigma_z_elev is huge vs sigma_z_direct huge
        # Choose pixel where z_plane != z_direct (both within 4 m)
        kx_iv, ky_iv = 320.0, 320.0
        ray_iv = np.linalg.solve(K22, np.array([kx_iv, ky_iv, 1.0], dtype=np.float64))
        denom_iv = float(np.dot(n22, ray_iv))
        z_elev_iv = 1.15
        z_plane_iv = -(h22 - z_elev_iv) / denom_iv
        z_direct_iv = z_plane_iv + 1.5
        hd_big_ze = _make_synth_head(td22, "big_ze.npz", 5, [6.0, z_elev_iv, np.log(z_direct_iv), 0.5, -6.5])
        hd_big_zd = _make_synth_head(td22, "big_zd.npz", 5, [6.0, z_elev_iv, np.log(z_direct_iv), -6.0, 0.0])
        loc_big_ze = CCTVGroundPlaneLocalizer(h22, K22, n_cam=n22, lifting_head=hd_big_ze, use_heteroscedastic_fusion=True)
        loc_big_zd = CCTVGroundPlaneLocalizer(h22, K22, n_cam=n22, lifting_head=hd_big_zd, use_heteroscedastic_fusion=True)
        r_big_ze = loc_big_ze.localize(kx_iv, ky_iv, box_xyxy=box22, image_size=(640, 640), use_temporal_filter=False)
        r_big_zd = loc_big_zd.localize(kx_iv, ky_iv, box_xyxy=box22, image_size=(640, 640), use_temporal_filter=False)
        z_out_big_ze = float(r_big_ze.xyz_cam[2])
        z_out_big_zd = float(r_big_zd.xyz_cam[2])
        check(
            abs(z_out_big_ze - z_direct_iv) < abs(z_out_big_zd - z_direct_iv)
            and abs(z_out_big_zd - z_plane_iv) < abs(z_out_big_ze - z_plane_iv)
            and (z_out_big_ze - z_out_big_zd) > 0.5,
            f"IV-fusion shift: z_plane={z_plane_iv:.3f}, z_dir={z_direct_iv:.3f} | big_zd->{z_out_big_zd:.3f}, big_ze->{z_out_big_ze:.3f}",
        )

        # 7. CPU latency of infer_elevation_posterior < 200 us
        for _ in range(100):
            prior22.infer_elevation_posterior(1.12, 0.12, prior_q=q_flat)
        t0_22 = _time22.perf_counter()
        n_lat22 = 2000
        for _ in range(n_lat22):
            prior22.infer_elevation_posterior(1.12, 0.12, prior_q=q_flat)
        lat_us22 = (_time22.perf_counter() - t0_22) * 1e6 / n_lat22
        check(
            lat_us22 < 200.0,
            f"infer_elevation_posterior latency={lat_us22:.2f} us (<200 us)",
        )
except Exception as e:
    check(False, f"Test 22 Priority-2 Hetero+MoP that bai: {e}")

# --- Test 23: Priority-3 ROI Zoom Sub-Pixel & 5-Ch DSNT ---
print("\n[23] Test Priority-3 ROI Zoom Sub-Pixel & 5-Ch DSNT")
try:
    import types as _types23
    import cv2 as _cv2_23
    from cctv_4layer_pipeline import FireCCTV4LayerPipeline, _letterbox
    from cctv_geometry_3d import floor_normal_from_tilt as _fn23
    from dsnt_uncertainty import (
        DEFAULT_DSNT_ONNX,
        DEFAULT_DSNT_PW_ONNX,
        DSNTUncertaintyEstimator,
        DSNTUncertaintyResult,
        build_dsnt_input_tensor,
    )
    from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine

    # 1. build_dsnt_input_tensor -> (1, 5, 64, 64), M_box strictly inside box, G_kpt peak at (kx, ky)
    img23 = np.full((240, 320, 3), 20, dtype=np.uint8)
    box23 = [120.0, 90.0, 170.0, 160.0]
    kx23, ky23 = 148.0, 152.0
    _cv2_23.circle(img23, (145, 130), 22, (40, 190, 255), -1)
    bounds23 = DSNTUncertaintyEstimator.roi_bounds(320, 240, box23, pad=0.30)
    assert bounds23 is not None
    t5_23 = build_dsnt_input_tensor(img23, bounds23, box23, kx23, ky23, crop_size=64, in_channels=5)
    l23, tp23, r23, bt23 = bounds23
    sx23, sy23 = 64.0 / (r23 - l23), 64.0 / (bt23 - tp23)
    m_box23 = t5_23[0, 3]
    g_kpt23 = t5_23[0, 4]
    gy_idx, gx_idx = np.where(m_box23 > 0.5)
    gx_cc = gx_idx + 0.5
    gy_cc = gy_idx + 0.5
    x1c, x2c = (box23[0] - l23) * sx23, (box23[2] - l23) * sx23
    y1c, y2c = (box23[1] - tp23) * sy23, (box23[3] - tp23) * sy23
    m_strict = (
        gx_idx.size > 0
        and float(gx_cc.min()) >= x1c - 1e-4
        and float(gx_cc.max()) <= x2c + 1e-4
        and float(gy_cc.min()) >= y1c - 1e-4
        and float(gy_cc.max()) <= y2c + 1e-4
        and set(np.unique(m_box23).tolist()).issubset({0.0, 1.0})
    )
    pk_y, pk_x = np.unravel_index(int(np.argmax(g_kpt23)), g_kpt23.shape)
    exp_kx_c, exp_ky_c = (kx23 - l23) * sx23, (ky23 - tp23) * sy23
    peak_err = float(np.hypot((pk_x + 0.5) - exp_kx_c, (pk_y + 0.5) - exp_ky_c))
    check(
        t5_23.shape == (1, 5, 64, 64) and t5_23.dtype == np.float32 and m_strict and peak_err <= 1.0,
        f"build_dsnt_input_tensor 5-ch: shape={t5_23.shape}, m_px={gx_idx.size}, peak_err={peak_err:.3f}px",
    )

    # 2. DSNTUncertaintyEstimator(DEFAULT_DSNT_PW_ONNX) auto-detects 5-ch/64, default blend=0.0, blend=0.8 finite+PSD
    if Path(DEFAULT_DSNT_PW_ONNX).exists():
        est_pw0 = DSNTUncertaintyEstimator(DEFAULT_DSNT_PW_ONNX)
        res_pw0 = est_pw0.estimate(img23, box23, kx23, ky23)
        est_pw8 = DSNTUncertaintyEstimator(DEFAULT_DSNT_PW_ONNX, refine_blend=0.8)
        res_pw8 = est_pw8.estimate(img23, box23, kx23, ky23)
        assert res_pw0 is not None and res_pw8 is not None
        cov8 = res_pw8.cov_2d_px
        eigs8 = np.linalg.eigvalsh(cov8)
        check(
            est_pw0.in_channels == 5
            and est_pw0.crop_size == 64
            and est_pw0.refine_blend == 0.0
            and (res_pw0.refinement_applied is False)
            and res_pw0.refined_xy == (kx23, ky23)
            and np.all(np.isfinite(res_pw8.refined_xy))
            and np.all(np.isfinite(cov8))
            and np.allclose(cov8, cov8.T, atol=1e-9)
            and float(eigs8.min()) >= -1e-9,
            f"v7 PW estimator: ch={est_pw0.in_channels}, crop={est_pw0.crop_size}, min_eig={eigs8.min():.3f}, refined={res_pw8.refined_xy}",
        )
    else:
        check(False, f"DEFAULT_DSNT_PW_ONNX missing: {DEFAULT_DSNT_PW_ONNX}")

    # 3. _letterbox returns exact integer (left, top) matching copyMakeBorder (incl. odd-diff aspect ratio)
    lb_ok = True
    lb_info = []
    for h_lb, w_lb, sz_lb in ((720, 1280, 768), (721, 1280, 768), (501, 1000, 768)):
        im_lb = np.full((h_lb, w_lb, 3), (10, 200, 50), dtype=np.uint8)
        chw_lb, r_lb, (pad_l, pad_t) = _letterbox(im_lb, new_shape=sz_lb)
        nw_lb, nh_lb = int(round(w_lb * r_lb)), int(round(h_lb * r_lb))
        exp_l = int(round((sz_lb - nw_lb) / 2.0 - 0.1))
        exp_t = int(round((sz_lb - nh_lb) / 2.0 - 0.1))
        inner_r = float(chw_lb[0, 0, exp_t, exp_l])
        border_ok = (exp_t == 0) or (abs(float(chw_lb[0, 0, exp_t - 1, exp_l]) - 114.0 / 255.0) < 1e-3)
        ok_i = (pad_l == float(exp_l)) and (pad_t == float(exp_t)) and (abs(inner_r - 50.0 / 255.0) < 1e-3) and border_ok
        lb_ok = lb_ok and ok_i
        lb_info.append(f"{w_lb}x{h_lb}->({pad_l:.0f},{pad_t:.0f})")
    check(lb_ok, f"_letterbox exact integer pad: {', '.join(lb_info)}")

    # 4. _refine_small_roi_zoom rejects brighter distractor outside gate, returns original det
    pipe23 = object.__new__(FireCCTV4LayerPipeline)
    pipe23.sess = None
    pipe23.input_name = ""
    pipe23.imgsz = 768
    pipe23.adaptive_gate = None
    det23 = Layer1Detection(box_xyxy=[200.0, 200.0, 240.0, 240.0], conf=0.50, kx=220.0, ky=238.0, kpt_vis=0.9)
    frame23 = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Crop centered at (220, 220), side=320 -> rx1=60, ry1=60; det in crop coords is [140, 140, 180, 180]
    distractor23 = Layer1Detection(box_xyxy=[10.0, 10.0, 50.0, 50.0], conf=0.99, kx=30.0, ky=48.0, kpt_vis=0.99)
    pipe23._run_session = _types23.MethodType(lambda self, s, n, sz, im, thr: [distractor23], pipe23)
    out_rej = pipe23._refine_small_roi_zoom(frame23, det23, 0.25)
    check(
        out_rej is det23 and out_rej.conf == 0.50 and out_rej.kx == 220.0,
        f"_refine_small_roi_zoom rejected far brighter distractor: conf={out_rej.conf}, kx={out_rej.kx}",
    )

    # 5. _refine_small_roi_zoom blends confidence 0.6*det + 0.4*best (no max inflation) when matched
    match23 = Layer1Detection(box_xyxy=[142.0, 141.0, 181.0, 182.0], conf=0.95, kx=161.5, ky=179.0, kpt_vis=0.95)
    pipe23._run_session = _types23.MethodType(lambda self, s, n, sz, im, thr: [distractor23, match23], pipe23)
    out_hit = pipe23._refine_small_roi_zoom(frame23, det23, 0.25)
    exp_conf = 0.6 * 0.50 + 0.4 * 0.95
    check(
        abs(out_hit.conf - exp_conf) < 1e-6 and out_hit.conf < 0.95 and abs(out_hit.kx - 221.5) < 1e-6 and abs(out_hit.ky - 239.0) < 1e-6,
        f"_refine_small_roi_zoom matched blend: conf={out_hit.conf:.4f} (exp {exp_conf:.4f}), kpt=({out_hit.kx:.1f},{out_hit.ky:.1f})",
    )

    # 6. Layer4TemporalEngine.step softly clamps refined (kx, ky) inside d.box_xyxy
    class _MockOOBDsnt:
        def estimate(self, img_bgr, box_xyxy, kx, ky):
            return DSNTUncertaintyResult(
                mu_u=box_xyxy[0] - 50.0,
                mu_v=box_xyxy[3] + 50.0,
                cov_2d_px=np.eye(2, dtype=np.float64) * 4.0,
                sigma_u_px=2.0,
                sigma_v_px=2.0,
                corr_uv=0.0,
                peak_prob=0.8,
                entropy_norm=0.2,
                disagreement_px=10.0,
                refined_xy=(box_xyxy[0] - 50.0, box_xyxy[3] + 50.0),
                refinement_applied=True,
            )

    cfg23 = Layer4Config(
        enable_static_filter=False,
        enable_horizon_ceiling_filter=False,
        enable_pfire_footprint_clamp=False,
    )
    eng23 = Layer4TemporalEngine(cfg=cfg23, dsnt_estimator=_MockOOBDsnt())
    K23 = np.array([[640.0, 0.0, 160.0], [0.0, 640.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n23 = _fn23(25.0, 0.0)
    d_in23 = Layer1Detection(box_xyxy=list(box23), conf=0.90, kx=kx23, ky=ky23, kpt_vis=0.95)
    outs23 = eng23.step([d_in23], frame_bgr=img23, image_size=(320, 240), K=K23, n_cam=n23, height_m=2.8)
    assert len(outs23) == 1 and outs23[0].detection is not None
    cd23 = outs23[0].detection
    check(
        abs(cd23.kx - box23[0]) < 1e-6 and abs(cd23.ky - box23[3]) < 1e-6,
        f"Layer4 clamped OOB refined kpt to bbox: ({cd23.kx:.1f},{cd23.ky:.1f}) == ({box23[0]:.1f},{box23[3]:.1f})",
    )

    # 7. Legacy DSNTUncertaintyEstimator(DEFAULT_DSNT_ONNX) still reports in_channels == 3 and works identically
    if Path(DEFAULT_DSNT_ONNX).exists():
        est_leg = DSNTUncertaintyEstimator(DEFAULT_DSNT_ONNX)
        res_leg = est_leg.estimate(img23, box23, kx23, ky23)
        assert res_leg is not None
        eigs_leg = np.linalg.eigvalsh(res_leg.cov_2d_px)
        check(
            est_leg.in_channels == 3
            and est_leg.crop_size == 128
            and est_leg.refine_blend == 0.0
            and (res_leg.refinement_applied is False)
            and res_leg.refined_xy == (kx23, ky23)
            and float(eigs_leg.min()) >= -1e-9,
            f"legacy v6 estimator: ch={est_leg.in_channels}, crop={est_leg.crop_size}, min_eig={eigs_leg.min():.3f}",
        )
    else:
        check(False, f"DEFAULT_DSNT_ONNX missing: {DEFAULT_DSNT_ONNX}")
except Exception as e:
    check(False, f"Test 23 Priority-3 ROI Zoom + 5-Ch DSNT that bai: {e}")

# --- Test 24: Priority-4 Slow-EMA I_bg + Tracking-by-ROI ---
print("\n[24] Test Priority-4 Slow-EMA I_bg + Tracking-by-ROI (Tier 2)")
try:
    import cv2 as _cv2_24
    from cctv_4layer_pipeline import (
        AdaptiveLayer1Config,
        FireCCTV4LayerPipeline,
        MotionGatedLayer1Gate,
    )
    from static_bg_foreground_gate import ForegroundGateConfig, StaticBackgroundForegroundGate
    from temporal_layer4 import Layer1Detection

    # 1. Backward-compatible defaults
    check(
        (ForegroundGateConfig().ema_enabled is False) and (AdaptiveLayer1Config().enable_track_roi is False),
        "default ForegroundGateConfig.ema_enabled=False and AdaptiveLayer1Config.enable_track_roi=False",
    )

    # Textured empty room background (non-uniform so global NCC is meaningful)
    _rng24 = np.random.default_rng(2026)
    bg24 = _rng24.integers(35, 95, size=(360, 640, 3), dtype=np.uint8)
    _cv2_24.rectangle(bg24, (40, 60), (220, 300), (80, 95, 110), -1)
    _cv2_24.rectangle(bg24, (380, 90), (590, 290), (65, 85, 70), -1)
    _cv2_24.line(bg24, (0, 250), (640, 250), (110, 120, 130), 3)

    # 2. Slow-EMA tracks gradual 1.4x drift AND preserves veto on pre-existing warm lamp under 3.0x drift
    fg_ema = StaticBackgroundForegroundGate(
        bg24, cfg=ForegroundGateConfig(ema_enabled=True, ema_alpha=0.15, ema_update_interval=1)
    )
    init_mean24 = float(fg_ema.bg_gray.mean())
    drifted24 = np.clip(bg24.astype(np.float32) * 1.4, 0, 255).astype(np.uint8)
    target_mean24 = float(_cv2_24.cvtColor(drifted24, _cv2_24.COLOR_BGR2GRAY).mean())
    for _ in range(30):
        ok_u = fg_ema.update(drifted24, force=True)
        assert ok_u
    cur_mean24 = float(fg_ema.bg_gray.mean())
    drift_frac = (cur_mean24 - init_mean24) / max(1e-6, target_mean24 - init_mean24)
    check(
        drift_frac > 0.80 and fg_ema.stats["ema_updates"] == 30,
        f"Slow-EMA tracks 1.4x drift: frac={drift_frac:.3f} (>0.80), updates={fg_ema.stats['ema_updates']}",
    )

    bg_lamp24 = bg24.copy()
    lamp_box24 = [110.0, 120.0, 160.0, 170.0]
    _cv2_24.circle(bg_lamp24, (135, 145), 18, (20, 70, 95), -1)  # bg_rb = 75 >= 30
    fg_lamp24 = StaticBackgroundForegroundGate(
        bg_lamp24, cfg=ForegroundGateConfig(ema_enabled=True, ema_alpha=0.20, ema_update_interval=1)
    )
    for k_d in range(1, 31):
        sc_d = 1.0 + 2.0 * (k_d / 30.0)
        cur_lamp = np.clip(bg_lamp24.astype(np.float32) * sc_d, 0, 255).astype(np.uint8)
        fg_lamp24.update(cur_lamp, active_boxes=[])
    dec_lamp24 = fg_lamp24.evaluate_detection(cur_lamp, lamp_box24, conf=0.65)
    check(
        (not dec_lamp24.keep) and dec_lamp24.reason == "veto_static_bg",
        f"pre-existing warm lamp stays vetoed at 3.0x drift ({dec_lamp24.reason}, luma={dec_lamp24.luma_gain})",
    )

    # 3. Anti-fire-burn-in mask preserves background under active fire box & keeps fire
    fg_fire = StaticBackgroundForegroundGate(
        bg24, cfg=ForegroundGateConfig(ema_enabled=True, ema_alpha=0.25, ema_update_interval=1)
    )
    fire_box24 = [260.0, 140.0, 320.0, 220.0]
    bg_roi_orig = fg_fire.bg_bgr[140:220, 260:320].copy()
    fr_fire24 = bg24.copy()
    _cv2_24.circle(fr_fire24, (290, 180), 26, (25, 165, 255), -1)  # Bright orange fire
    for _ in range(30):
        fg_fire.update(fr_fire24, active_boxes=[fire_box24], force=True)
    roi_diff24 = float(np.max(np.abs(fg_fire.bg_bgr[140:220, 260:320].astype(np.int16) - bg_roi_orig.astype(np.int16))))
    dec_fire24 = fg_fire.evaluate_detection(fr_fire24, fire_box24, conf=0.80)
    check(
        roi_diff24 < 1.0 and dec_fire24.keep and dec_fire24.reason == "fg_emerged",
        f"anti-burn-in mask froze fire ROI (max_diff={roi_diff24:.2f}<1.0) & kept fire ({dec_fire24.reason})",
    )

    # 4. Sudden shift / camera bump skips EMA, then cleanly reseeds after 3 calm frames
    fg_bump = StaticBackgroundForegroundGate(
        bg24,
        cfg=ForegroundGateConfig(
            ema_enabled=True, ema_alpha=0.20, ema_update_interval=1,
            ema_reacquire_frames=3, ema_reacquire_motion_thr=0.01, ema_reacquire_ncc_thr=0.90,
        ),
    )
    shifted24 = np.roll(bg24, shift=120, axis=1)
    shifted24 = 255 - shifted24  # Invert + shift so gncc < min_global_ncc
    ok1 = fg_bump.update(shifted24, active_boxes=[], force=True)
    ok2 = fg_bump.update(shifted24, active_boxes=[], force=True)
    skipped_mid = fg_bump.stats["ema_skipped_ncc"]
    ok3 = fg_bump.update(shifted24, active_boxes=[], force=True)
    gncc_after = fg_bump.check_global_alignment(shifted24)
    check(
        (not ok1) and (not ok2) and skipped_mid >= 2 and ok3 and fg_bump.stats["ema_reacquired"] == 1 and gncc_after >= 0.99,
        f"low-NCC skip & calm reacquire: skipped={skipped_mid}, reacquired={fg_bump.stats['ema_reacquired']}, gncc={gncc_after:.4f}",
    )

    # 5. MotionGatedLayer1Gate populates masks during active track & detects outside-ROI warm/flashover cues
    a2_24 = AdaptiveLayer1Config(enabled=True, enable_track_roi=True)
    gate24 = MotionGatedLayer1Gate(a2_24)
    base_fr = np.full((360, 640, 3), 30, dtype=np.uint8)
    roi_crop24 = [(180, 100, 500, 360)]
    gate24.check(base_fr, has_active_track=True)
    # Motion/warm cue strictly INSIDE ROI
    in_fr = base_fr.copy()
    _cv2_24.circle(in_fr, (320, 220), 35, (30, 170, 250), -1)
    should_in, reason_in = gate24.check(in_fr, has_active_track=True)
    out_false = gate24.has_outside_roi_cue((640, 360), roi_crop24)
    # Cool/gray ambient motion outside ROI -> ignored by has_outside_roi_cue (relies on heartbeat)
    cool_out_fr = in_fr.copy()
    _cv2_24.circle(cool_out_fr, (70, 120), 40, (90, 90, 90), -1)
    gate24.check(cool_out_fr, has_active_track=True)
    out_cool_false = gate24.has_outside_roi_cue((640, 360), roi_crop24)
    # Bright warm cue OUTSIDE ROI (e.g. second fire on left side)
    out_fr = cool_out_fr.copy()
    _cv2_24.circle(out_fr, (70, 260), 40, (20, 175, 255), -1)
    gate24.check(out_fr, has_active_track=True)
    out_true = gate24.has_outside_roi_cue((640, 360), roi_crop24)
    check(
        should_in and reason_in == "active_track"
        and (gate24.last_diff is not None) and (gate24.last_motion_mask is not None)
        and (out_false is False) and (out_cool_false is False) and (out_true is True),
        f"Tier-0 active_track populates masks & outside-ROI cue={out_false}/{out_cool_false}->{out_true}",
    )

    # 6. _run_tier2_track_roi mapping + fallback edge cases (mock session)
    pipe24 = object.__new__(FireCCTV4LayerPipeline)
    pipe24.fast_sess = object()
    pipe24.fast_input_name = "images"
    pipe24.fast_imgsz = 384
    pipe24.iou_thr = 0.45
    pipe24._roi_streak = 0
    pipe24.adaptive_cfg = AdaptiveLayer1Config(
        enabled=True, enable_track_roi=True, roi_expand_scale=2.4,
        roi_min_side_px=320, roi_max_side_ratio=0.78, roi_max_tracks=2,
        roi_fullframe_interval=2, roi_check_outside_cue=True,
    )
    pipe24.adaptive_gate = MotionGatedLayer1Gate(pipe24.adaptive_cfg)
    pipe24.adaptive_gate.check(np.full((720, 1280, 3), 30, dtype=np.uint8), has_active_track=True)
    tbox24 = [560.0, 280.0, 620.0, 360.0]  # center=(590,320), side=320 -> rx1=430, ry1=160
    mock_sub24 = [Layer1Detection(box_xyxy=[130.0, 120.0, 190.0, 200.0], conf=0.88, kx=160.0, ky=195.0)]
    pipe24._run_session = lambda sess, iname, sz, crop, thr: list(mock_sub24)
    img24 = np.full((720, 1280, 3), 30, dtype=np.uint8)

    r_ok = pipe24._run_tier2_track_roi(img24, [tbox24], 0.50)
    r_too_many = pipe24._run_tier2_track_roi(img24, [tbox24, tbox24, tbox24], 0.50)
    huge_box = [100.0, 100.0, 760.0, 700.0]  # bmax=660 >= 0.50 * 1280 (640)
    r_huge = pipe24._run_tier2_track_roi(img24, [huge_box], 0.50)
    r_ok2 = pipe24._run_tier2_track_roi(img24, [tbox24], 0.50)  # streak becomes 2
    r_hb = pipe24._run_tier2_track_roi(img24, [tbox24], 0.50)   # hits interval=2 -> None
    pipe24._roi_streak = 0
    pipe24._run_session = lambda sess, iname, sz, crop, thr: []
    r_lost = pipe24._run_tier2_track_roi(img24, [tbox24], 0.50)

    check(
        r_ok is not None and len(r_ok) == 1
        and abs(r_ok[0].kx - 590.0) < 1e-5 and abs(r_ok[0].ky - 355.0) < 1e-5
        and pipe24.adaptive_gate.stats["tier2_track_roi"] == 2
        and (r_too_many is None) and (r_huge is None) and (r_ok2 is not None)
        and (r_hb is None) and (r_lost is None),
        f"_run_tier2_track_roi mapped=(590,355), streak={pipe24._roi_streak}, fallbacks=True",
    )
except Exception as e:
    check(False, f"Test 24 Priority-4 Slow-EMA + Track-ROI that bai: {e}")

# --- Test 25: P5 Phase-2 Full-Stack Uncertainty, Calib Jacobian, Median-Lock & Online ACI ---
print("\n[25] P5 Full-Stack Uncertainty, Calib Jacobian, Median-Lock & Online ACI")
try:
    from pfire_bridge import compute_calib_jacobian_3d
    from anisotropic_3d_filter import build_full_rank_measurement_cov
    from conformal_3d_ellipsoid import (
        DEFAULT_CONFORMAL_FULLSTACK_PATH,
    )
    from cctv_geometry_3d import (
        CCTVGroundPlaneLocalizer,
        DEFAULT_LIFTING_HETERO_2S_WEIGHTS,
        calibrate_from_two_floor_points,
        floor_normal_from_tilt,
    )
    from cctv_4layer_pipeline import CameraCalibrationProfile, FireCCTV4LayerPipeline
    from temporal_layer4 import Layer4Config, Layer4TemporalEngine

    # 1. Analytical calibration Jacobian vs central finite differences (nonzero pitch & roll)
    K25 = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    p0_deg, r0_deg, h0_m = 22.0, -4.5, 2.8
    kx25, ky25 = 410.0, 330.0
    n25 = floor_normal_from_tilt(p0_deg, r0_deg)
    J_ana = compute_calib_jacobian_3d(kx25, ky25, K25, n25, h0_m)
    ray25 = np.array([(kx25 - 320.0) / 640.0, (ky25 - 240.0) / 640.0, 1.0], dtype=np.float64)

    def _p3d(pd, rd, hm):
        nn = floor_normal_from_tilt(pd, rd)
        return (-hm / float(np.dot(nn, ray25))) * ray25

    eps_rad = 1e-6
    eps_deg = float(np.rad2deg(eps_rad))
    eps_h = 1e-6
    J_fd = np.column_stack([
        (_p3d(p0_deg + eps_deg, r0_deg, h0_m) - _p3d(p0_deg - eps_deg, r0_deg, h0_m)) / (2.0 * eps_rad),
        (_p3d(p0_deg, r0_deg + eps_deg, h0_m) - _p3d(p0_deg, r0_deg - eps_deg, h0_m)) / (2.0 * eps_rad),
        (_p3d(p0_deg, r0_deg, h0_m + eps_h) - _p3d(p0_deg, r0_deg, h0_m - eps_h)) / (2.0 * eps_h),
    ])
    jac_err = float(np.max(np.abs(J_ana - J_fd))) if J_ana is not None else float("inf")
    check(
        J_ana is not None and J_ana.shape == (3, 3) and jac_err < 1e-7,
        f"compute_calib_jacobian_3d matches finite differences (max_err={jac_err:.2e} < 1e-7)",
    )

    # 2. calibrate_from_two_floor_points return_cov=True (6-tuple, SPD 3x3) vs False (5-tuple)
    # Build two consistent synthetic floor points from known (pitch=22, roll=0, h=2.8)
    n_gt25 = floor_normal_from_tilt(22.0, 0.0)
    def _dist_for_uv(u, v):
        r = np.array([(u - 320.0) / 640.0, (v - 240.0) / 640.0, 1.0], dtype=np.float64)
        P = (-h0_m / float(np.dot(n_gt25, r))) * r
        p_floor = P - float(np.dot(P, n_gt25)) * n_gt25
        return float(np.linalg.norm(p_floor))

    uv1_25, uv2_25 = (220.0, 360.0), (460.0, 400.0)
    d1_25, d2_25 = _dist_for_uv(*uv1_25), _dist_for_uv(*uv2_25)
    res5 = calibrate_from_two_floor_points(uv1_25, uv2_25, K25, h0_m, d1_25, d2_25, return_cov=False)
    res6 = calibrate_from_two_floor_points(uv1_25, uv2_25, K25, h0_m, d1_25, d2_25, return_cov=True)
    ccov25 = res6[5]
    eigs_ccov = np.linalg.eigvalsh(ccov25)
    check(
        len(res5) == 5 and len(res6) == 6 and ccov25.shape == (3, 3)
        and np.allclose(ccov25, ccov25.T, atol=1e-12) and float(eigs_ccov.min()) > 0.0,
        f"calibrate_from_two_floor_points 5/6-tuple & SPD calib_cov (min_eig={float(eigs_ccov.min()):.2e})",
    )

    # 3. build_full_rank_measurement_cov scales elevated variance & stays bit-identical when new args None
    xyz25 = _p3d(p0_deg, r0_deg, h0_m)
    cov_ray25 = np.diag([0.04, 0.04, 0.09])
    cov_base_a = build_full_rank_measurement_cov(cov_ray25, n25, xyz25, is_elevated=True)
    cov_base_b = build_full_rank_measurement_cov(
        cov_ray25, n25, xyz25, is_elevated=True,
        sigma_z_elev_m=None, sigma_z_direct_m=None, cov_calib_3d=None, elev_source=None,
    )
    cov_small = build_full_rank_measurement_cov(
        cov_ray25, n25, xyz25, is_elevated=True, sigma_z_elev_m=0.05, cov_calib_3d=np.eye(3) * 0.01
    )
    cov_large = build_full_rank_measurement_cov(
        cov_ray25, n25, xyz25, is_elevated=True, sigma_z_elev_m=0.60, cov_calib_3d=np.eye(3) * 0.01
    )
    check(
        np.array_equal(cov_base_a, cov_base_b)
        and float(np.trace(cov_large)) > float(np.trace(cov_small)),
        f"build_full_rank_measurement_cov bit-identical on None & scales with sigma_z_elev_m "
        f"(tr {np.trace(cov_small):.3f} < {np.trace(cov_large):.3f})",
    )

    # 4. Median-lock bug fix: res.xyz_cam matches locked res.z_elev_m (not raw pre-median prediction)
    z_direct_042 = -(h0_m - 0.42) / float(np.dot(n25, ray25))
    class _MockLiftingHead25:
        elev_thresh = 0.5
        def __init__(self):
            self._seq = [(0.9, 0.40), (0.9, 0.42), (0.9, 1.80)]
            self._i = 0
        def predict_with_uncertainty(self, kx, ky, box_xyxy, W, H, K, height_m, n_cam, frame_bgr=None):
            p, ze = self._seq[min(self._i, len(self._seq) - 1)]
            self._i += 1
            return p, ze, z_direct_042, 0.12, 0.5

    loc25 = CCTVGroundPlaneLocalizer(
        height_m=h0_m, K=K25, n_cam=n25,
        lifting_head=_MockLiftingHead25(),
        elev_median_window=3,
        temporal_mode="ema",
        ema_alpha=1.0,
        jump_gate_m=None,
    )
    box25 = [390.0, 290.0, 430.0, 340.0]
    _ = loc25.localize(kx25, ky25, box_xyxy=box25, image_size=(640, 480), use_temporal_filter=True)
    _ = loc25.localize(kx25, ky25, box_xyxy=box25, image_size=(640, 480), use_temporal_filter=True)
    r3_25 = loc25.localize(kx25, ky25, box_xyxy=box25, image_size=(640, 480), use_temporal_filter=True)
    # Frame 3 raw z_elev=1.80, but median of [0.40, 0.42, 1.80] = 0.42
    expected_h_above_floor = float(np.dot(n25, r3_25.xyz_cam)) + h0_m
    check(
        r3_25 is not None
        and abs(r3_25.z_elev_m - 0.42) < 1e-6
        and abs(expected_h_above_floor - r3_25.z_elev_m) < 1e-5,
        f"median-lock XYZ matches locked z_elev_m ({r3_25.z_elev_m:.2f}m, plane_h={expected_h_above_floor:.2f}m)",
    )

    # 6. CameraCalibrationProfile.from_two_floor_points populates (3,3) calib_cov & P5 factory exists
    cam25 = CameraCalibrationProfile.from_two_floor_points(
        width=640, height=480, height_m=h0_m, uv1=uv1_25, uv2=uv2_25,
        dist1_m=d1_25, dist2_m=d2_25, K_prior=K25,
    )
    l4_25 = Layer4TemporalEngine(
        cfg=Layer4Config(calib_cov=cam25.calib_cov, elev_median_window=5),
        default_K=cam25.K, default_height_m=cam25.height_m, default_n_cam=cam25.floor_normal(),
    )
    spawned25 = l4_25._spawn_localizer(cam25.K, cam25.floor_normal(), cam25.height_m)
    check(
        cam25.calib_cov is not None and cam25.calib_cov.shape == (3, 3)
        and callable(getattr(FireCCTV4LayerPipeline, "from_p5_production_defaults", None))
        and spawned25 is not None and spawned25.calib_cov is not None
        and spawned25.elev_median_window == 5,
        f"CameraCalibrationProfile.calib_cov=(3,3), P5 factory callable, Layer4 forwards calib_cov/median",
    )
except Exception as e:
    check(False, f"Test 25 P5 Phase-2 Full-Stack that bai: {e}")

# --- Test 27: Joint Floor MoP & Roll-Tilt Guard (Streamlined Het-2S) ---
print("\n[27] Joint Floor MoP & Roll-Tilt Guard (Streamlined Het-2S)")
try:
    import time as _t27
    from cctv_geometry_3d import (
        extract_underbase_surface_context,
        floor_normal_from_tilt,
    )
    from static_elevation_prior import ElevationPriorQuery, StaticRoomElevationPrior

    K27 = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h27 = 2.8
    n27_0 = floor_normal_from_tilt(22.0, 0.0)
    box27 = [300.0, 210.0, 340.0, 280.0]

    # Joint Floor MoP rescues borderline ep=0.45 -> > 0.50 on clean elevated mode
    h_map27 = np.zeros((100, 100), dtype=np.float32)
    h_map27[20:65, 20:65] = 1.26
    z_map27 = np.full((100, 100), 5.0, dtype=np.float32)
    prior_clean27 = StaticRoomElevationPrior(
        elevation_map_m=h_map27, depth_map_m=z_map27,
        fit_scale_a=1.0, fit_shift_b=0.0,
        floor_inlier_ratio=0.62, floor_rel_mae=0.02,
        backend_name="unit_test_27",
    )
    q_elev27 = ElevationPriorQuery(z_elev_m=1.26, z_depth_m=5.0, is_elevated=True, confidence=0.90, h_iqr_m=0.03)
    post_rescue27 = prior_clean27.infer_joint_surface_posterior(0.45, 1.20, 0.15, prior_q=q_elev27)
    check(
        post_rescue27.p_elev_post is not None and post_rescue27.p_elev_post > 0.50,
        f"joint MoP rescues borderline ep=0.45 -> {post_rescue27.p_elev_post:.4f} (>0.50)",
    )

    # 4. Joint Floor MoP NEVER flips confident ep=0.95 (even q_z=0.0) or ep=0.05 (even q_z=1.26)
    q_floor27 = ElevationPriorQuery(z_elev_m=0.0, z_depth_m=5.0, is_elevated=False, confidence=0.90, h_iqr_m=0.03)
    post_hi27 = prior_clean27.infer_joint_surface_posterior(0.95, 1.20, 0.15, prior_q=q_floor27)
    post_lo27 = prior_clean27.infer_joint_surface_posterior(0.05, 0.10, 0.15, prior_q=q_elev27)
    check(
        post_hi27.p_elev_post > 0.50 and post_lo27.p_elev_post < 0.50,
        f"joint MoP preserves confident decisions: 0.95->{post_hi27.p_elev_post:.4f}, 0.05->{post_lo27.p_elev_post:.4f}",
    )

    # 5. Joint Floor MoP leaves ep unchanged when H_bg is noisy (h_iqr=0.35 or floor_inlier_ratio=0.30)
    q_noisy27 = ElevationPriorQuery(z_elev_m=1.26, z_depth_m=5.0, is_elevated=True, confidence=0.90, h_iqr_m=0.35)
    prior_low_inl27 = StaticRoomElevationPrior(
        elevation_map_m=h_map27, depth_map_m=z_map27,
        fit_scale_a=1.0, fit_shift_b=0.0,
        floor_inlier_ratio=0.30, floor_rel_mae=0.02,
        backend_name="unit_test_27_low_inl",
    )
    post_iqr27 = prior_clean27.infer_joint_surface_posterior(0.45, 1.20, 0.15, prior_q=q_noisy27)
    post_inl27 = prior_low_inl27.infer_joint_surface_posterior(0.45, 1.20, 0.15, prior_q=q_elev27)
    check(
        abs(post_iqr27.p_elev_post - 0.45) < 1e-9 and abs(post_inl27.p_elev_post - 0.45) < 1e-9,
        f"joint MoP gated on noisy H_bg: h_iqr=0.35 -> {post_iqr27.p_elev_post:.6f}, inl=0.30 -> {post_inl27.p_elev_post:.6f}",
    )

    # 6. Roll-tilt strip guard: bit-identical when abs(n_cam[0]) <= 0.017, shifts cleanly at roll=15 deg
    frame_strip27 = np.full((480, 640, 3), 40, dtype=np.uint8)
    frame_strip27[280:360, 308:333] = np.array([210, 190, 170], dtype=np.uint8)
    # Use kx==cx with same (n[1], n[2]) and |n[0]|=0.015 <= 0.017 so only the strip-guard branch is exercised
    n27_small = np.array([0.015, float(n27_0[1]), float(n27_0[2])], dtype=np.float64)
    n27_r15 = floor_normal_from_tilt(22.0, 15.0)    # |n[0]| ~ 0.24 > 0.017
    ctx_r0 = extract_underbase_surface_context(frame_strip27, 320.0, 275.0, box27, K27, h27, n27_0)
    ctx_small = extract_underbase_surface_context(frame_strip27, 320.0, 275.0, box27, K27, h27, n27_small)
    ctx_r15 = extract_underbase_surface_context(frame_strip27, 320.0, 275.0, box27, K27, h27, n27_r15)
    check(
        abs(float(n27_small[0])) <= 0.017
        and np.array_equal(ctx_r0, ctx_small)
        and np.all(np.isfinite(ctx_r15))
        and not np.allclose(ctx_r0, ctx_r15),
        f"roll-tilt guard: |n_small[0]|={abs(float(n27_small[0])):.4f} bit-identical, roll=15deg shifts cleanly (dv {ctx_r0[0]:.3f}->{ctx_r15[0]:.3f})",
    )

    # CPU runtime: infer_joint_surface_posterior < 250 us/call
    for _ in range(50):
        prior_clean27.infer_joint_surface_posterior(0.45, 1.20, 0.15, prior_q=q_elev27)
    jm_runs27 = []
    for _ in range(3):
        t0_jm27 = _t27.perf_counter()
        for _ in range(500):
            prior_clean27.infer_joint_surface_posterior(0.45, 1.20, 0.15, prior_q=q_elev27)
        jm_runs27.append((_t27.perf_counter() - t0_jm27) * 1e6 / 500)
    jm_us27 = min(jm_runs27)
    check(
        jm_us27 < 250.0,
        f"CPU latency: joint MoP={jm_us27:.1f}us (<250us)",
    )
except Exception as e:
    check(False, f"Test 27 P7 Epistemic+OOD / Joint MoP / Roll-Tilt that bai: {e}")

# --- Test 28: P8 Tier-2.5 DSNT Tracking, CC Outside-ROI Guard & Demo CLI ---
print("\n[28] Test P8 Tier-2.5 DSNT Tracking, CC Outside-ROI Guard & Demo CLI")
try:
    import subprocess as _sp28
    import time as _t28
    import types as _types28
    from cctv_4layer_pipeline import (
        AdaptiveLayer1Config as _A1Cfg28,
        FireCCTV4LayerPipeline as _Pipe28,
        MotionGatedLayer1Gate as _Gate28,
    )

    # 1. Default AdaptiveLayer1Config preserves legacy opt-in defaults
    cfg_def28 = _A1Cfg28()
    check(
        cfg_def28.enable_dsnt_track is False
        and cfg_def28.roi_allow_miss_frames == 0
        and cfg_def28.roi_track_conf is None,
        f"default AdaptiveLayer1Config: enable_dsnt_track={cfg_def28.enable_dsnt_track}, "
        f"roi_allow_miss_frames={cfg_def28.roi_allow_miss_frames}, roi_track_conf={cfg_def28.roi_track_conf}",
    )

    # 2. Connected-component has_outside_roi_cue (RGB & IR grayscale)
    roi28 = [(0, 0, 200, 200)]
    gate_rgb28 = _Gate28(_A1Cfg28(roi_outside_min_cc_px=18))
    bg_rgb28 = np.full((360, 640, 3), (40, 65, 50), dtype=np.uint8)
    gate_rgb28.check(bg_rgb28, has_active_track=True)
    fr_speck_rgb = bg_rgb28.copy()
    # Isolated 1-2px warm speckles (each < 18px on 160x90 mask) spread across right side
    for sy28 in (60, 120, 180, 240, 300):
        for sx28 in (280, 360, 440, 520, 590):
            fr_speck_rgb[sy28:sy28 + 3, sx28:sx28 + 3] = (20, 140, 245)
    gate_rgb28.check(fr_speck_rgb, has_active_track=True)
    speck_rgb_ignored = not gate_rgb28.has_outside_roi_cue((640, 360), roi28)
    fr_blob_rgb = bg_rgb28.copy()
    fr_blob_rgb[120:168, 420:468] = (20, 150, 250)  # ~12x12=144 px compact blob on 160x90 mask
    gate_rgb28.check(fr_blob_rgb, has_active_track=True)
    blob_rgb_trig = gate_rgb28.has_outside_roi_cue((640, 360), roi28)
    check(
        speck_rgb_ignored and blob_rgb_trig,
        f"RGB CC outside-ROI guard: speckle_ignored={speck_rgb_ignored}, compact_blob_trig={blob_rgb_trig}",
    )

    gate_ir28 = _Gate28(_A1Cfg28(roi_outside_min_cc_px=18))
    bg_ir28 = np.full((360, 640, 3), 45, dtype=np.uint8)
    gate_ir28.check(bg_ir28, has_active_track=True)
    fr_speck_ir = bg_ir28.copy()
    for sy28 in (60, 120, 180, 240, 300):
        for sx28 in (280, 360, 440, 520, 590):
            fr_speck_ir[sy28:sy28 + 3, sx28:sx28 + 3] = (235, 235, 235)
    gate_ir28.check(fr_speck_ir, has_active_track=True)
    speck_ir_ignored = not gate_ir28.has_outside_roi_cue((640, 360), roi28)
    fr_blob_ir = bg_ir28.copy()
    fr_blob_ir[120:168, 420:468] = (235, 235, 235)
    gate_ir28.check(fr_blob_ir, has_active_track=True)
    blob_ir_trig = gate_ir28.has_outside_roi_cue((640, 360), roi28)
    check(
        speck_ir_ignored and blob_ir_trig,
        f"IR CC outside-ROI guard: speckle_ignored={speck_ir_ignored}, compact_blob_trig={blob_ir_trig}",
    )

    # 3. _run_tier25_dsnt_track tracks smoothly, populates cov_2d_px, bumps stats, < 15 ms
    class _MockDSNT28:
        def estimate(self, img_bgr, box, kx, ky):
            return _types28.SimpleNamespace(
                mu_u=float(kx) + 2.0,
                mu_v=float(ky) - 1.0,
                peak_prob=0.55,
                entropy_norm=0.22,
                sigma_u_px=2.0,
                sigma_v_px=2.5,
                cov_2d_px=np.diag([4.0, 6.25]),
            )

    pipe28 = object.__new__(_Pipe28)
    pipe28.adaptive_cfg = _A1Cfg28(
        enable_dsnt_track=True,
        dsnt_track_max_streak=5,
        roi_check_outside_cue=True,
    )
    pipe28.adaptive_gate = _Gate28(pipe28.adaptive_cfg)
    pipe28.dsnt_estimator = _MockDSNT28()
    pipe28.foreground_gate = None
    pipe28._dsnt_streak = 0

    fr_fire28 = np.full((360, 640, 3), 40, dtype=np.uint8)
    fr_fire28[160:240, 260:330] = (20, 145, 250)  # bright warm fire
    fr_fire28[180:220, 280:310] = (180, 235, 255)
    pipe28.adaptive_gate.check(fr_fire28, has_active_track=True)
    tracks28 = [([260.0, 160.0, 330.0, 240.0], 295.0, 232.0, 0.85)]

    t0_28 = _t28.perf_counter()
    res28 = pipe28._run_tier25_dsnt_track(fr_fire28, tracks28, thr=0.30)
    dt28_ms = (_t28.perf_counter() - t0_28) * 1000.0
    check(
        res28 is not None
        and len(res28) == 1
        and res28[0].cov_2d_px is not None
        and abs(res28[0].kx - 297.0) < 1e-6
        and abs(res28[0].ky - 231.0) < 1e-6
        and pipe28.adaptive_gate.stats["tier25_dsnt"] == 1
        and pipe28._dsnt_streak == 1
        and dt28_ms < 15.0,
        f"Tier-2.5 DSNT track ok: kx={res28[0].kx:.1f}, ky={res28[0].ky:.1f}, "
        f"stats={pipe28.adaptive_gate.stats['tier25_dsnt']}, dt={dt28_ms:.2f}ms (<15ms)",
    )

    # 4. Extinguish Guard: plain background immediately returns None and resets _dsnt_streak == 0
    fr_plain28 = np.full((360, 640, 3), 40, dtype=np.uint8)
    pipe28.adaptive_gate.check(fr_plain28, has_active_track=True)
    res_ext28 = pipe28._run_tier25_dsnt_track(fr_plain28, tracks28, thr=0.30)
    check(
        res_ext28 is None and pipe28._dsnt_streak == 0,
        f"Extinguish Guard returns None and resets _dsnt_streak={pipe28._dsnt_streak}",
    )

    # 5. Heartbeat cap: _dsnt_streak >= dsnt_track_max_streak yields None and resets _dsnt_streak == 0
    pipe28.adaptive_gate.check(fr_fire28, has_active_track=True)
    pipe28._dsnt_streak = pipe28.adaptive_cfg.dsnt_track_max_streak
    res_cap28 = pipe28._run_tier25_dsnt_track(fr_fire28, tracks28, thr=0.30)
    check(
        res_cap28 is None and pipe28._dsnt_streak == 0,
        f"Heartbeat cap yields None and resets _dsnt_streak={pipe28._dsnt_streak}",
    )

    # 6. demo_4layer_cctv.py --help exposes --no-dsnt-track
    demo_py28 = Path(__file__).resolve().parent / "demo_4layer_cctv.py"
    help_proc28 = _sp28.run(
        [sys.executable, str(demo_py28), "--help"],
        capture_output=True, text=True, timeout=30,
    )
    check(
        help_proc28.returncode == 0 and "--no-dsnt-track" in help_proc28.stdout,
        "demo_4layer_cctv.py --help exposes --no-dsnt-track",
    )
except Exception as e:
    check(False, f"Test 28 P8 Tier-2.5 DSNT Tracking that bai: {e}")

# --- Test 29: P9 Dual-Threshold M-of-N & IR-Safe Flame-Core Smoke Veto ---
print("\n[29] Test P9 Dual-Threshold M-of-N & IR-Safe Flame-Core Smoke Veto")
try:
    import time as _t29
    from temporal_layer4 import (
        Layer1Detection as _Det29,
        Layer4Config as _L4Cfg29,
        Layer4TemporalEngine as _L4Eng29,
        TrackState as _TState29,
        check_flame_core_luma as _check_luma29,
    )

    # 1. Default Layer4Config keeps dual-threshold and smoke-core veto opt-in (False)
    cfg_def29 = _L4Cfg29()
    check(
        cfg_def29.enable_dual_threshold is False
        and cfg_def29.enable_smoke_core_veto is False,
        f"default Layer4Config: enable_dual_threshold={cfg_def29.enable_dual_threshold}, "
        f"enable_smoke_core_veto={cfg_def29.enable_smoke_core_veto}",
    )

    # 2. ByteTrack 2-pass M-of-N: Frame 0 high(0.60) -> Frame 1 miss -> Frame 2 low(0.26) -> CONFIRMED
    eng_mn29 = _L4Eng29(
        cfg=_L4Cfg29(
            enable_dual_threshold=True,
            dual_high_conf=0.50,
            dual_low_conf=0.22,
            min_hits=2,
            confirm_window=4,
            candidate_max_miss=2,
            enable_static_filter=False,
        )
    )
    box29 = [100.0, 120.0, 180.0, 220.0]
    d_hi29 = _Det29(box_xyxy=box29, conf=0.60, kx=140.0, ky=210.0)
    d_lo29 = _Det29(box_xyxy=box29, conf=0.26, kx=140.0, ky=210.0)
    out0_29 = eng_mn29.step([d_hi29])
    out1_29 = eng_mn29.step([])
    out2_29 = eng_mn29.step([d_lo29])
    check(
        len(out0_29) == 1
        and out0_29[0].state == _TState29.CANDIDATE
        and len(out2_29) == 1
        and out2_29[0].state == _TState29.CONFIRMED
        and out2_29[0].alert is True,
        f"2-pass M-of-N promoted high->miss->low to CONFIRMED "
        f"(f0={out0_29[0].state.value}, f1_alive={len(eng_mn29.tracks)}, f2={out2_29[0].state.value})",
    )

    # 3. Zero low-only spawning: 5 consecutive low(0.26) with NO high seed -> 0 tracks, 0 alerts
    eng_lo29 = _L4Eng29(
        cfg=_L4Cfg29(
            enable_dual_threshold=True,
            dual_high_conf=0.50,
            dual_low_conf=0.22,
            min_hits=2,
            confirm_window=4,
            candidate_max_miss=2,
        )
    )
    lo_alerts29 = 0
    for _ in range(5):
        outs_lo29 = eng_lo29.step([d_lo29])
        lo_alerts29 += sum(1 for o in outs_lo29 if o.alert)
    check(
        len(eng_lo29.tracks) == 0 and lo_alerts29 == 0,
        f"5x low-only detections spawned {len(eng_lo29.tracks)} tracks and {lo_alerts29} alerts",
    )

    # 4. check_flame_core_luma passes saturated white-core flame (fire4-like, v_peak=255, low R-B core)
    roi_box29 = [20.0, 20.0, 80.0, 80.0]
    fr_sat29 = np.full((120, 120, 3), (30, 70, 120), dtype=np.uint8)  # warm-ish room bg so chroma >= 8
    fr_sat29[24:76, 24:76] = (255, 255, 255)  # saturated white core covering majority of ROI (v90=255)
    ok_sat29, st_sat29 = _check_luma29(fr_sat29, roi_box29)
    check(
        ok_sat29 is True
        and "ir_bypass" not in st_sat29
        and st_sat29.get("v_peak", 0.0) >= 254.0,
        f"saturated white-core flame passed (ok={ok_sat29}, stats={st_sat29})",
    )

    # 5. check_flame_core_luma passes warm bright flame (fire1/fire3-like)
    fr_warm29 = np.full((120, 120, 3), (30, 40, 50), dtype=np.uint8)
    fr_warm29[30:70, 30:70] = (20, 145, 250)  # orange flame body
    fr_warm29[40:60, 40:60] = (30, 215, 255)  # bright yellow-orange flame core (luma ~206)
    ok_warm29, st_warm29 = _check_luma29(fr_warm29, roi_box29)
    check(
        ok_warm29 is True and "ir_bypass" not in st_warm29,
        f"warm bright flame passed (ok={ok_warm29}, stats={st_warm29})",
    )

    # 6. check_flame_core_luma bypasses IR grayscale (R==G==B=140)
    fr_ir29 = np.full((120, 120, 3), 140, dtype=np.uint8)
    ok_ir29, st_ir29 = _check_luma29(fr_ir29, roi_box29)
    check(
        ok_ir29 is True and st_ir29.get("ir_bypass") == 1.0,
        f"IR grayscale (140) bypassed cleanly (ok={ok_ir29}, stats={st_ir29})",
    )

    # 7. check_flame_core_luma vetoes dull orange/gray smoke AND engine increments smoke_core_vetoed_total
    fr_smk29 = np.full((120, 120, 3), (85, 110, 145), dtype=np.uint8)  # dull warm-gray smoke (chroma > 8, v_peak < 180)
    ok_smk29, st_smk29 = _check_luma29(fr_smk29, roi_box29)
    eng_v29 = _L4Eng29(
        cfg=_L4Cfg29(
            enable_smoke_core_veto=True,
            smoke_veto_max_conf=0.85,
        )
    )
    out_v29 = eng_v29.step(
        [_Det29(box_xyxy=roi_box29, conf=0.60, kx=50.0, ky=75.0)],
        frame_bgr=fr_smk29,
    )
    check(
        ok_smk29 is False
        and st_smk29.get("v_peak", 999.0) < 180.0
        and len(out_v29) == 0
        and eng_v29.smoke_core_vetoed_total == 1,
        f"dull smoke vetoed & counted (ok={ok_smk29}, v_peak={st_smk29.get('v_peak', -1):.1f}, "
        f"vetoed={eng_v29.smoke_core_vetoed_total})",
    )

    # 8. Latency of check_flame_core_luma < 1.0 ms (warmed up)
    for _ in range(25):
        _check_luma29(fr_warm29, roi_box29)
    t0_29 = _t29.perf_counter()
    for _ in range(200):
        _check_luma29(fr_warm29, roi_box29)
    lat29_ms = (_t29.perf_counter() - t0_29) * 1000.0 / 200.0
    check(
        lat29_ms < 1.0,
        f"check_flame_core_luma CPU latency={lat29_ms:.4f}ms (<1.0ms)",
    )
except Exception as e:
    check(False, f"Test 29 P9 Dual-Threshold & Smoke Veto that bai: {e}")

# --- Test 30: P10 Full IR Mode & 3D Mahalanobis Multi-Fire Association ---
print("\n[30] Test P10 Full IR Mode & 3D Mahalanobis Multi-Fire Association")
try:
    import time as _t30
    import cv2 as _cv2_30
    from cctv_4layer_pipeline import (
        AdaptiveLayer1Config as _A1Cfg30,
        MotionGatedLayer1Gate as _Gate30,
    )
    from static_bg_foreground_gate import (
        ForegroundGateConfig as _FgCfg30,
        StaticBackgroundForegroundGate as _FgGate30,
    )
    from cctv_geometry_3d import (
        CCTVGroundPlaneLocalizer as _Loc30,
        CCTVLocation3D as _LocRes30,
        extract_underbase_surface_context as _ctx30,
        floor_normal_from_tilt as _fn30,
    )
    from temporal_layer4 import (
        Layer1Detection as _Det30,
        Layer4Config as _L4Cfg30,
        _FireTrack as _Track30,
        _match_detections_to_tracks as _match30,
    )

    # 1. Default Layer4Config.enable_3d_mahal_matching is False
    cfg_def30 = _L4Cfg30()
    check(
        cfg_def30.enable_3d_mahal_matching is False,
        f"default Layer4Config.enable_3d_mahal_matching={cfg_def30.enable_3d_mahal_matching}",
    )

    # 2. MotionGatedLayer1Gate.check() on IR grayscale: subtle flicker (diff=14 < motion_thr=18) triggers warm_cue
    gate_ir30 = _Gate30(_A1Cfg30(enabled=True, motion_pixel_diff_thr=18, warm_diff_thr=8, heartbeat_interval=10))
    fr_ir_bg30 = np.full((360, 640, 3), 206, dtype=np.uint8)
    gate_ir30.check(fr_ir_bg30, has_active_track=False)  # first_frame
    ok_idle30, rsn_idle30 = gate_ir30.check(fr_ir_bg30, has_active_track=False)
    fr_ir_flk30 = fr_ir_bg30.copy()
    fr_ir_flk30[160:200, 300:340] = 220  # diff=14 (< 18), gray=220 (>= 205), area ~ 1.4%
    ok_flk30, rsn_flk30 = gate_ir30.check(fr_ir_flk30, has_active_track=False)
    check(
        (ok_idle30 is False) and (rsn_idle30 == "skip_idle")
        and (ok_flk30 is True) and (rsn_flk30 == "warm_cue"),
        f"IR Tier-0 gate: static=({ok_idle30},{rsn_idle30}), flicker(diff=14)=({ok_flk30},{rsn_flk30})",
    )

    # 3. StaticBackgroundForegroundGate.update() on IR grayscale: anti-burn-in for flame & adaptation/veto for IR lamp
    bg_ir30 = np.full((360, 640, 3), 60, dtype=np.uint8)
    # Textured grayscale background so NCC global alignment stays high
    bg_ir30[::20, :] = 78
    bg_ir30[:, ::20] = 48
    lamp_box30 = [80.0, 90.0, 140.0, 150.0]
    fire_box30 = [380.0, 160.0, 440.0, 220.0]
    _cv2_30.rectangle(bg_ir30, (80, 90), (140, 150), (225, 225, 225), -1)  # static IR lamp (bg >= 185)
    fg_ir30 = _FgGate30(
        bg_ir30,
        cfg=_FgCfg30(ema_enabled=True, ema_alpha=0.20, ema_update_interval=1, ema_mask_warm=True),
    )
    fire_bg_orig30 = fg_ir30.bg_gray[160:220, 380:440].copy()
    for step_i in range(1, 21):
        cur_ir30 = bg_ir30.copy()
        # Drift pre-existing IR lamp 225 -> 205
        lamp_val30 = int(round(225.0 - 20.0 * (step_i / 20.0)))
        _cv2_30.rectangle(cur_ir30, (80, 90), (140, 150), (lamp_val30, lamp_val30, lamp_val30), -1)
        # Newly emerged bright IR flame (235 over bg ~60)
        _cv2_30.rectangle(cur_ir30, (380, 160), (440, 220), (235, 235, 235), -1)
        fg_ir30.update(cur_ir30, active_boxes=[])
    burn_in30 = float(np.mean(np.abs(fg_ir30.bg_gray[160:220, 380:440] - fire_bg_orig30)))
    dec_fire30 = fg_ir30.evaluate_detection(cur_ir30, fire_box30, conf=0.75)
    dec_lamp30 = fg_ir30.evaluate_detection(cur_ir30, lamp_box30, conf=0.65)
    check(
        fg_ir30.stats["ema_updates"] == 20
        and burn_in30 < 1.0
        and dec_fire30.keep and dec_fire30.reason == "fg_emerged"
        and (not dec_lamp30.keep) and dec_lamp30.reason == "veto_static_bg",
        f"IR Slow-EMA (20 upd): fire burn_in={burn_in30:.3f} (<1.0, {dec_fire30.reason}), "
        f"lamp=({dec_lamp30.keep},{dec_lamp30.reason})",
    )

    # 4. extract_underbase_surface_context() on IR grayscale skips bright flame glow (230 over bg=80), keeps static bright bg (220 over bg=210)
    K30 = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n30 = _fn30(20.0, 0.0)
    box30 = [295.0, 170.0, 345.0, 215.0]
    kx30, ky30 = 320.0, 210.0  # y_start = 217
    # IR flame glow frame: bg=80, 6 glow rows=230 right below base, facade=135 below
    fr_glow30 = np.full((480, 640, 3), 80, dtype=np.uint8)
    fr_glow30[217:260, 305:336] = 135
    fr_glow30[217:223, 305:336] = 230
    ctx_glow30 = _ctx30(fr_glow30, kx30, ky30, box30, K30, 2.8, n30)
    # Changing glow intensity 230 -> 245 produces BIT-IDENTICAL output (because those 6 rows are skipped)
    fr_glow_245 = fr_glow30.copy()
    fr_glow_245[217:223, 305:336] = 245
    ctx_glow_245 = _ctx30(fr_glow_245, kx30, ky30, box30, K30, 2.8, n30)
    # While for static bright bg (220 over bg=210, excess=10 <= 45), changing 220 -> 230 (excess=20 <= 45) CHANGES output (NOT skipped)
    fr_stat30 = np.full((480, 640, 3), 210, dtype=np.uint8)
    fr_stat30[217:260, 305:336] = 135
    fr_stat30[217:223, 305:336] = 220
    ctx_stat30 = _ctx30(fr_stat30, kx30, ky30, box30, K30, 2.8, n30)
    fr_stat_230 = fr_stat30.copy()
    fr_stat_230[217:223, 305:336] = 230
    ctx_stat_230 = _ctx30(fr_stat_230, kx30, ky30, box30, K30, 2.8, n30)
    check(
        np.array_equal(ctx_glow30, ctx_glow_245)
        and not np.array_equal(ctx_stat30, ctx_stat_230),
        f"IR strip skip: glow 230 vs 245 bit-identical={np.array_equal(ctx_glow30, ctx_glow_245)}, "
        f"static bg 220 vs 230 changed={not np.array_equal(ctx_stat30, ctx_stat_230)}",
    )

    # 5. Multi-fire 3D Mahalanobis + depth-scale association: 2 crossing fires (near Z=3.0m vs far shelf Z=7.5m) -> 0 ID switches
    loc30 = _Loc30(height_m=2.8, K=K30, n_cam=n30)
    cfg_3d30 = _L4Cfg30(enable_3d_mahal_matching=True)

    def _project_pt(p_cam):
        u = float(K30[0, 0] * (p_cam[0] / p_cam[2]) + K30[0, 2])
        v = float(K30[1, 1] * (p_cam[1] / p_cam[2]) + K30[1, 2])
        return u, v

    def _make_det_and_loc(x_cam, z_depth, z_elev, bw, bh, conf=0.85):
        # Solve ray-plane height constraint: n_cam . (p_cam) = z_elev - height_m
        # Given x_cam, z_depth -> y_cam = (z_elev - height_m - n[0]*x_cam - n[2]*z_depth) / n[1]
        y_cam = (z_elev - 2.8 - float(n30[0]) * x_cam - float(n30[2]) * z_depth) / float(n30[1])
        p_cam = np.array([x_cam, y_cam, z_depth], dtype=np.float64)
        u, v = _project_pt(p_cam)
        box = [u - bw / 2.0, v - bh, u + bw / 2.0, v]
        det = _Det30(box_xyxy=box, conf=conf, kx=u, ky=v)
        lres = _LocRes30(
            xyz_cam=p_cam,
            distance_m=float(np.linalg.norm(p_cam)),
            sensitivity_m_per_px=0.02,
            source=("elev_plane_fused" if z_elev > 0.25 else "floor_geom"),
            z_elev_m=float(z_elev),
            elev_prob=(0.90 if z_elev > 0.25 else 0.05),
            cov_3d_m=np.diag([0.08, 0.08, 0.16]),
        )
        return det, lres

    # Fire A (track 1): near floor Z=3.0m, z_elev=0.0m, large box (64x84), moves left->right
    # Fire B (track 2): far shelf Z=7.5m, z_elev=1.2m, small box (28x36), moves right->left
    # Align x trajectories so they cross tightly in 2D image coordinates at midpoint
    xs_a30 = np.linspace(-0.45, 0.45, 16)
    xs_b30 = np.linspace(1.125, -1.125, 16)
    det_a0, loc_a0 = _make_det_and_loc(float(xs_a30[0]), 3.0, 0.0, 64.0, 84.0)
    det_b0, loc_b0 = _make_det_and_loc(float(xs_b30[0]), 7.5, 1.2, 28.0, 36.0)
    trk_a = _Track30(track_id=1, det=det_a0, frame_idx=0, cfg=cfg_3d30, localizer=loc30)
    trk_b = _Track30(track_id=2, det=det_b0, frame_idx=0, cfg=cfg_3d30, localizer=loc30)
    trk_a.last_loc_3d = loc_a0
    trk_b.last_loc_3d = loc_b0
    tracks30 = [trk_a, trk_b]

    id_switches30 = 0
    step_times_ms30 = []
    for k30 in range(1, len(xs_a30)):
        da, la = _make_det_and_loc(float(xs_a30[k30]), 3.0, 0.0, 64.0, 84.0)
        db, lb = _make_det_and_loc(float(xs_b30[k30]), 7.5, 1.2, 28.0, 36.0)
        # Swap detection order on alternate frames to ensure matching is not relying on list order
        dets_k = [db, da] if (k30 % 2 == 1) else [da, db]
        expected_a_idx = 1 if (k30 % 2 == 1) else 0
        expected_b_idx = 0 if (k30 % 2 == 1) else 1

        t0_m30 = _t30.perf_counter()
        matches_k, _, _ = _match30(dets_k, tracks30, iou_thr=0.25, kpt_dist_diag_ratio=0.85, cfg=cfg_3d30)
        step_times_ms30.append((_t30.perf_counter() - t0_m30) * 1000.0)

        m_map = {t_idx: d_idx for d_idx, t_idx in matches_k}
        if m_map.get(0) != expected_a_idx or m_map.get(1) != expected_b_idx:
            id_switches30 += 1
        if 0 in m_map:
            tracks30[0].last_det = da
            tracks30[0].last_loc_3d = la
        if 1 in m_map:
            tracks30[1].last_det = db
            tracks30[1].last_loc_3d = lb

    check(
        id_switches30 == 0,
        f"3D Mahal+scale crossing (Z=3.0m floor vs Z=7.5m shelf): id_switches={id_switches30}",
    )

    # 6. Matching latency < 1.0 ms/step
    mean_match_ms30 = float(np.mean(step_times_ms30))
    check(
        mean_match_ms30 < 1.0,
        f"3D Mahal+scale matching latency={mean_match_ms30:.4f}ms/step (<1.0ms)",
    )
except Exception as e:
    check(False, f"Test 30 P10 Full IR Mode & 3D Mahal Matching that bai: {e}")


# --- Test 31: P1 Point-Map Support-Plane Prior, Upward Snap, Patches 1-3 & cov_2d_px Wiring ---
print("\n[31] Test P1 Point-Map Support-Plane Prior, Upward Snap, Patches 1-3 & cov_2d_px Wiring")
try:
    import tempfile as _tempfile31
    import time as _t31
    from cctv_geometry_3d import (
        CCTVGroundPlaneLocalizer as _Loc31,
        floor_normal_from_tilt as _fn31,
    )
    from static_elevation_prior import (
        ElevationPriorQuery as _EPQ31,
        PlaneMixturePosterior as _PMP31,
        StaticRoomElevationPrior as _Prior31,
    )

    H31, W31 = 180, 240
    K31 = np.array([[220.0, 0.0, W31 / 2.0], [0.0, 220.0, H31 / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h31 = 2.60
    n31 = _fn31(22.0, 0.0)
    s_true31 = 1.60

    # Construct exact ray-plane synthetic room in camera frame:
    #   floor:          z_elev = 0.00 m
    #   tabletop:       z_elev = 0.90 m (horizontal plane inside pixel rect)
    #   cabinet apron:  vertical front face directly below tabletop edge (Z = constant = Z_front)
    uu31, vv31 = np.meshgrid(np.arange(W31, dtype=np.float64), np.arange(H31, dtype=np.float64))
    rx31 = (uu31 - K31[0, 2]) / K31[0, 0]
    ry31 = (vv31 - K31[1, 2]) / K31[1, 1]
    rays31 = np.stack([rx31, ry31, np.ones_like(rx31)], axis=-1)
    n_dot_r31 = rays31 @ n31

    # Floor everywhere below horizon
    denom_safe31 = np.where(n_dot_r31 < -0.05, n_dot_r31, -0.05)
    t_floor31 = -h31 / denom_safe31
    pts_true31 = rays31 * t_floor31[..., None]
    nrm_true31 = np.broadcast_to(n31.reshape(1, 1, 3), (H31, W31, 3)).copy()
    valid31 = n_dot_r31 < -0.06

    # Horizontal tabletop (z_elev = 0.90 m) at rows 75..105, cols 85..155
    tbl_mask31 = np.zeros((H31, W31), dtype=bool)
    tbl_mask31[75:105, 85:155] = True
    tbl_mask31 &= valid31
    t_tbl31 = -(h31 - 0.90) / denom_safe31
    pts_true31[tbl_mask31] = rays31[tbl_mask31] * t_tbl31[tbl_mask31, None]

    # Vertical cabinet front wall (apron) right below tabletop edge: rows 105..140, cols 85..155
    # Normal is horizontal (perpendicular to n_cam): e.g. camera-facing wall orthogonal to n_cam
    n_wall31 = np.array([0.0, float(n31[2]), -float(n31[1])], dtype=np.float64)
    n_wall31 /= np.linalg.norm(n_wall31)
    # Anchor vertical wall so it meets the front edge of the tabletop at row 104, col 120
    p_edge31 = pts_true31[104, 120]
    d_wall31 = float(np.dot(n_wall31, p_edge31))
    wall_mask31 = np.zeros((H31, W31), dtype=bool)
    wall_mask31[105:140, 85:155] = True
    wall_mask31 &= valid31
    denom_w31 = np.where(np.abs(rays31 @ n_wall31) > 1e-3, rays31 @ n_wall31, 1.0)
    t_wall31 = d_wall31 / denom_w31
    pts_true31[wall_mask31] = rays31[wall_mask31] * t_wall31[wall_mask31, None]
    nrm_true31[wall_mask31] = (-n_wall31 if float(np.dot(n_wall31, rays31[120, 120])) > 0 else n_wall31)

    pts_raw31 = (pts_true31 / s_true31).astype(np.float32)
    prior31 = _Prior31.from_point_map_and_normals(
        pts_raw31, nrm_true31.astype(np.float32), K31, h31, n31,
        valid_mask=valid31, backend_name="synth_pointmap_31",
    )

    # 1. ScaleShift3D default + legacy scale1 recovery + plane_id_map (0=wall, 1=floor, >=2=tabletop)
    pid_map31 = prior31.plane_id_map
    hc_map31 = prior31.horiz_cos_map
    pid_wall31 = int(pid_map31[120, 120])
    pid_floor31 = int(pid_map31[155, 40])
    pid_tbl31 = int(pid_map31[92, 120])
    tbl_inst31 = [pi for pi in (prior31.plane_instances or []) if pi.id == pid_tbl31]
    prior31_s1 = _Prior31.from_point_map_and_normals(
        pts_raw31, nrm_true31.astype(np.float32), K31, h31, n31,
        valid_mask=valid31, backend_name="synth_pointmap_31_s1", align_mode="scale1",
    )
    check(
        prior31.alignment_mode == "scaleshift3d_pointmap"
        and abs(prior31.fit_scale_a - s_true31) < 0.02
        and prior31_s1.alignment_mode == "scale1_pointmap"
        and abs(prior31_s1.fit_scale_a - s_true31) < 0.02
        and pid_wall31 == 0
        and pid_floor31 == 1
        and pid_tbl31 >= 2
        and float(hc_map31[120, 120]) < 0.10
        and float(hc_map31[92, 120]) > 0.95
        and len(tbl_inst31) == 1
        and abs(tbl_inst31[0].height_m - 0.90) < 0.04,
        f"pointmap scaleshift3d={prior31.fit_scale_a:.4f}, scale1={prior31_s1.fit_scale_a:.4f} (true {s_true31:.2f}), "
        f"pid(wall/flr/tbl)={pid_wall31}/{pid_floor31}/{pid_tbl31}, "
        f"tbl_h={tbl_inst31[0].height_m if tbl_inst31 else -1:.3f}m",
    )

    # 2. Upward Support-Plane Snap: query cabinet apron 7 px below tabletop edge (row 111, col 120)
    q_snap31 = prior31.query(120.0, 111.0, cov_2d_px=np.diag([4.0, 4.0]))
    check(
        q_snap31.snapped_up_px > 0
        and q_snap31.plane_id == pid_tbl31
        and abs(q_snap31.z_elev_m - 0.90) < 0.05,
        f"upward snap apron(120,111) -> pid={q_snap31.plane_id}, z={q_snap31.z_elev_m:.3f}m, "
        f"snapped_up_px={q_snap31.snapped_up_px}",
    )

    # 3. Clean-Floor Veto (Patch 1): FP p_elev_head=0.95 on flat clean floor -> <0.50; tabletop preserved
    q_flr31 = prior31.query(40.0, 155.0)
    q_tbl31 = prior31.query(120.0, 92.0)
    post_flr_fp31 = prior31.infer_joint_surface_posterior(0.95, 0.40, 0.12, prior_q=q_flr31)
    post_tbl_tp31 = prior31.infer_joint_surface_posterior(0.95, 0.90, 0.12, prior_q=q_tbl31)
    check(
        prior31.has_clean_far_floor_alignment
        and q_flr31.h_iqr_m <= 0.04
        and post_flr_fp31.p_elev_post is not None and post_flr_fp31.p_elev_post < 0.50
        and post_tbl_tp31.p_elev_post is not None and post_tbl_tp31.p_elev_post > 0.90,
        f"Patch 1 clean-floor veto: flr(0.95)->{post_flr_fp31.p_elev_post:.4f} (<0.50), "
        f"tbl(0.95)->{post_tbl_tp31.p_elev_post:.4f} (>0.90)",
    )

    # 4. Save/Load roundtrip with allow_pickle=False
    with _tempfile31.TemporaryDirectory() as td31:
        p31 = prior31.save(Path(td31) / "prior31.npz")
        # Verify strictly allow_pickle=False readable
        with np.load(str(p31), allow_pickle=False) as _npz31:
            assert "plane_id_map" in _npz31.files and "horiz_cos_map" in _npz31.files
        prior31_rt = _Prior31.load(p31)
    check(
        np.array_equal(prior31_rt.plane_id_map, prior31.plane_id_map)
        and np.array_equal(prior31_rt.horiz_cos_map, prior31.horiz_cos_map)
        and len(prior31_rt.plane_instances or []) == len(prior31.plane_instances or [])
        and prior31_rt.K is not None and np.allclose(prior31_rt.K, K31, atol=1e-5)
        and prior31_rt.n_cam is not None and np.allclose(prior31_rt.n_cam, n31, atol=1e-5),
        f"save/load allow_pickle=False roundtrip preserved maps, "
        f"{len(prior31_rt.plane_instances or [])} instances, K, n_cam",
    )

    # 5. Patch 2 (max_zbg_diff decoupling) & Patch 3 (clean_far gate on z_elev_pred) & cov_2d_px forwarding
    class _SpyHead31:
        elev_thresh = 0.5
        def __init__(self, ep, ze, zd, s_ze, s_zd):
            self._v = (ep, ze, zd, s_ze, s_zd)
        def predict_with_uncertainty(self, *args, **kwargs):
            return self._v

    class _SpyPrior31:
        has_clean_far_floor_alignment = True
        def __init__(self, clean_far, z_depth_m, z_elev_m=1.20):
            self.has_clean_far_floor_alignment = clean_far
            self._zd = z_depth_m
            self._ze = z_elev_m
            self.seen_cov = None
        def query(self, kx, ky, cov_2d_px=None):
            self.seen_cov = cov_2d_px
            return _EPQ31(z_elev_m=self._ze, z_depth_m=self._zd, is_elevated=True, confidence=0.95, h_iqr_m=0.01)
        def infer_elevation_posterior(self, z_pred_m, sigma_z_m, prior_q=None):
            return _PMP31(z_mean_m=2.10, sigma_m=0.04, mode_heights_m=(2.10,), mode_weights=(1.0,), outlier_weight=0.0, map_height_m=2.10)
        def infer_joint_surface_posterior(self, ep, z_pred_m, sigma_z_m, prior_q=None):
            return _PMP31(z_mean_m=2.10, sigma_m=0.04, mode_heights_m=(2.10,), mode_weights=(1.0,), outlier_weight=0.0, map_height_m=2.10, p_elev_prior=ep, p_elev_post=ep)

    cov_in31 = np.array([[9.0, 1.5], [1.5, 4.0]], dtype=np.float64)
    box31 = [100.0, 70.0, 140.0, 120.0]
    # Patch 2: z_direct=6.0, OOF-inflated sig_zd=5.0 -> max_zbg_diff = min(12.5, max(1.0, 0.9)) = 1.0
    spy_rej31 = _SpyPrior31(clean_far=True, z_depth_m=9.0, z_elev_m=0.90)
    spy_acc31 = _SpyPrior31(clean_far=True, z_depth_m=6.5, z_elev_m=0.90)
    loc_p2_31 = _Loc31(height_m=h31, K=K31, n_cam=n31, lifting_head=_SpyHead31(0.95, 0.90, 6.0, 0.12, 5.0), blend_direct_thresh=1.0)
    r_rej31 = loc_p2_31.localize(120.0, 92.0, box_xyxy=box31, image_size=(W31, H31), elevation_prior=spy_rej31, cov_2d_px=cov_in31, use_temporal_filter=False)
    r_acc31 = loc_p2_31.localize(120.0, 92.0, box_xyxy=box31, image_size=(W31, H31), elevation_prior=spy_acc31, cov_2d_px=cov_in31, use_temporal_filter=False)
    # Patch 3: non-clean-far prior must NOT override z_elev_pred=0.90 to post.z_mean_m=2.10
    spy_dirty31 = _SpyPrior31(clean_far=False, z_depth_m=6.5, z_elev_m=2.10)
    r_dirty31 = loc_p2_31.localize(120.0, 92.0, box_xyxy=box31, image_size=(W31, H31), elevation_prior=spy_dirty31, cov_2d_px=cov_in31, use_temporal_filter=False)
    check(
        abs(float(r_rej31.xyz_cam[2]) - 6.0) < 1e-4
        and abs(float(r_acc31.xyz_cam[2]) - (0.62 * 6.0 + 0.38 * 6.5)) < 1e-4
        and abs(float(r_dirty31.z_elev_m) - 0.90) < 1e-4
        and spy_rej31.seen_cov is not None and np.allclose(spy_rej31.seen_cov, cov_in31),
        f"Patches 2-3 & cov_2d_px: z_rej={r_rej31.xyz_cam[2]:.3f} (6.0), "
        f"z_acc={r_acc31.xyz_cam[2]:.3f} (6.19), dirty_ze={r_dirty31.z_elev_m:.3f} (0.90), "
        f"cov_fwd={spy_rej31.seen_cov is not None}",
    )

    # 6. Query + Local Instance MoP latency (< 100 us)
    cov_lat31 = np.diag([4.0, 4.0])
    for _ in range(50):
        ql = prior31.query(120.0, 92.0, cov_2d_px=cov_lat31)
        prior31.infer_joint_surface_posterior(0.75, 0.90, 0.12, prior_q=ql)
    lat_runs31 = []
    for _ in range(5):
        t0_31 = _t31.perf_counter()
        for _ in range(400):
            ql = prior31.query(120.0, 92.0, cov_2d_px=cov_lat31)
            prior31.infer_joint_surface_posterior(0.75, 0.90, 0.12, prior_q=ql)
        lat_runs31.append((_t31.perf_counter() - t0_31) * 1e6 / 400.0)
    lat31_us = min(lat_runs31)
    check(
        lat31_us < 100.0,
        f"query + local instance MoP latency={lat31_us:.2f} us (<100 us)",
    )

    # 7. MoGe-2-style shifted & 12-deg normal-tilted point map (ScaleShift3D + R_nrm)
    shift31 = np.array([0.0, 0.7, 1.9], dtype=np.float64)
    s_shift31 = 1.05
    th31 = np.deg2rad(12.0)
    Rx12_31 = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(th31), -np.sin(th31)],
            [0.0, np.sin(th31), np.cos(th31)],
        ],
        dtype=np.float64,
    )
    pts_shifted31 = ((pts_true31 - shift31[None, None, :]) / s_shift31).astype(np.float32)
    nrm_tilted31 = np.einsum("ij,hwj->hwi", Rx12_31, nrm_true31).astype(np.float32)
    prior31_sh = _Prior31.from_point_map_and_normals(
        pts_shifted31, nrm_tilted31, K31, h31, n31,
        valid_mask=valid31, backend_name="synth_moge2_shifted_31",
        align_mode="scaleshift3d",
    )
    pid_tbl_sh31 = int(prior31_sh.plane_id_map[92, 120])
    tbl_inst_sh31 = [pi for pi in (prior31_sh.plane_instances or []) if pi.id == pid_tbl_sh31]
    flr_hc_sh31 = float(prior31_sh.horiz_cos_map[155, 40])
    check(
        prior31_sh.alignment_mode == "scaleshift3d_pointmap"
        and abs(prior31_sh.fit_scale_a - s_shift31) < 0.02
        and flr_hc_sh31 > 0.99
        and len(tbl_inst_sh31) == 1
        and abs(tbl_inst_sh31[0].height_m - 0.90) < 0.03
        and prior31_sh.has_clean_far_floor_alignment,
        f"shifted+12deg tilted MoGe-2: s={prior31_sh.fit_scale_a:.4f} (true {s_shift31:.2f}), "
        f"flr_hc={flr_hc_sh31:.4f} (>0.99), "
        f"tbl_h={tbl_inst_sh31[0].height_m if tbl_inst_sh31 else -1:.3f}m (0.90), "
        f"clean_far={prior31_sh.has_clean_far_floor_alignment}, "
        f"inl={prior31_sh.floor_inlier_ratio:.3f}, mae={prior31_sh.floor_rel_mae:.4f}",
    )
except Exception as e:
    check(False, f"Test 31 P1 Point-Map Support-Plane Prior that bai: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# [32] Test Layer 1 Real-Time Edge CPU Scheduler Optimizations
# ─────────────────────────────────────────────────────────────────────────────
print("\n[32] Test Layer 1 Real-Time Edge CPU Scheduler Optimizations")
try:
    from cctv_4layer_pipeline import (
        AdaptiveLayer1Config as _AdaptCfg32,
        CameraCalibrationProfile as _Cam32,
        FireCCTV4LayerPipeline as _Pipe32,
        MotionGatedLayer1Gate as _Gate32,
    )
    from temporal_layer4 import Layer1Detection as _Det32

    # 1. Legacy defaults untouched & fast_edge_cpu preset verified
    dflt32 = _AdaptCfg32()
    fast32 = _AdaptCfg32.fast_edge_cpu()
    check(
        dflt32.flashover_to_tier1 is False
        and dflt32.nonwarm_motion_subsample == 1
        and dflt32.outside_cue_via_tier1 is False
        and dflt32.dsnt_track_max_streak == 5
        and fast32.flashover_to_tier1 is True
        and fast32.nonwarm_motion_subsample == 2
        and fast32.outside_cue_via_tier1 is True
        and fast32.dsnt_track_max_streak == 10
        and fast32.heartbeat_interval == 12,
        f"defaults preserved & fast_edge_cpu() valid (streak={fast32.dsnt_track_max_streak}, hb={fast32.heartbeat_interval})",
    )

    # 2. has_outside_roi_cue rejects pale beige ceiling glow, triggers on true flame
    # Note: slight non-gray tint on bg keeps mean chroma >= 8.0 (RGB mode, not IR grayscale)
    g32 = _Gate32(_AdaptCfg32(enabled=True, roi_outside_min_cc_px=18))
    bg32 = np.full((360, 640, 3), (82, 92, 96), dtype=np.uint8)
    g32.check(bg32, has_active_track=True)
    glow32 = bg32.copy()
    glow32[20:100, 20:120] = (180, 210, 222)  # BGR: R-B=42, R-G=12 (pale ceiling reflection)
    g32.check(glow32, has_active_track=True)
    hit_glow32 = g32.has_outside_roi_cue((640, 360), [(300, 120, 520, 320)])
    flame32 = bg32.copy()
    flame32[20:100, 20:120] = (20, 150, 250)  # BGR: R-B=230, R-G=100 (true secondary flame)
    g32.check(bg32, has_active_track=True)  # reset prev to bg so flame32 has fresh frame-diff
    g32.check(flame32, has_active_track=True)
    hit_flame32 = g32.has_outside_roi_cue((640, 360), [(300, 120, 520, 320)])
    check(
        (not hit_glow32) and hit_flame32 and g32.last_outside_cue is True,
        f"outside_roi_cue glow_rejected={not hit_glow32}, flame_hit={hit_flame32}, flag={g32.last_outside_cue}",
    )

    # 3. nonwarm_motion_subsample=4: cool motion 1/4, warm/loose-warm/IR immediate
    gs32 = _Gate32(_AdaptCfg32(enabled=True, heartbeat_interval=0, nonwarm_motion_subsample=4))
    gs32.check(bg32)  # frame 1
    cool_res = []
    for k32 in range(4):
        cf32 = bg32.copy()
        cf32[100:200, 100:220] = (140, 140, 140) if (k32 % 2 == 0) else (82, 92, 96)
        cf32[100:200, 300:360] = (140, 140, 140) if (k32 % 2 == 1) else (82, 92, 96)
        cool_res.append(gs32.check(cf32)[0])
    # Dynamic warm flicker -> immediate
    wf32 = bg32.copy()
    wf32[100:135, 100:135] = (20, 160, 240)
    w_ok, w_rsn = gs32.check(wf32)
    # IR grayscale motion -> immediate
    ir_bg32 = np.full((360, 640, 3), 100, dtype=np.uint8)
    gs32_ir = _Gate32(_AdaptCfg32(enabled=True, heartbeat_interval=0, nonwarm_motion_subsample=4))
    gs32_ir.check(ir_bg32)
    ir_m32 = ir_bg32.copy()
    ir_m32[100:200, 100:220] = 160
    ir_ok, ir_rsn = gs32_ir.check(ir_m32)
    check(
        cool_res == [True, False, False, False] and w_ok and w_rsn == "warm_cue" and ir_ok,
        f"nonwarm_subsample=4: cool={cool_res}, warm=({w_ok},{w_rsn}), ir=({ir_ok},{ir_rsn})",
    )

    # 4. flashover_to_tier1=True routes white burst through Tier-1 (fast_sess) without 768px sess
    calls32 = {"full": 0, "fast": 0}
    p32 = _Pipe32.__new__(_Pipe32)
    p32.conf_thr = 0.50
    p32.iou_thr = 0.45
    p32.sess = object()
    p32.input_name = "images"
    p32.imgsz = 768
    p32.fast_sess = object()
    p32.fast_input_name = "images"
    p32.fast_imgsz = 384
    p32.adaptive_cfg = _AdaptCfg32.fast_edge_cpu()
    p32.adaptive_gate = _Gate32(p32.adaptive_cfg)
    p32._roi_streak = 0
    p32._dsnt_streak = 0
    p32.dsnt_estimator = None
    p32.foreground_gate = None
    p32.camera = _Cam32.from_fov(640, 360, 70.0, 3.0, 20.0)
    def _mock_run32(sess, in_name, imgsz, img_bgr, thr):
        if sess is p32.fast_sess:
            calls32["fast"] += 1
            return getattr(p32, "_mock_fast_out", [])
        calls32["full"] += 1
        return []
    p32._run_session = _mock_run32
    p32.adaptive_gate.check(bg32)
    flash32 = np.full((360, 640, 3), 252, dtype=np.uint8)
    p32._mock_fast_out = []
    out_fl32 = p32.detect_layer1_adaptive(flash32, has_active_track=False)
    check(
        out_fl32 == [] and calls32["fast"] == 1 and calls32["full"] == 0,
        f"flashover_to_tier1 routed via 384px: fast={calls32['fast']}, full={calls32['full']}",
    )

    # 5. outside_cue_via_tier1 clears false outside cue via fast_sess & escalates on genuine 2nd fire
    calls32["fast"] = 0
    calls32["full"] = 0
    p32.adaptive_gate.reset()
    p32.adaptive_gate.check(bg32, has_active_track=True)
    tbox32 = [[350.0, 150.0, 470.0, 290.0]]
    p32._mock_fast_out = [_Det32([352.0, 152.0, 468.0, 288.0], 0.85, 410.0, 280.0, 1.0)]
    out_clr32 = p32.detect_layer1_adaptive(flame32, has_active_track=True, roi_track_boxes=tbox32)
    fast_after_clr, full_after_clr = calls32["fast"], calls32["full"]
    # Now add a genuine unmatched 2nd fire outside existing track -> must escalate to 768px
    calls32["fast"] = 0
    calls32["full"] = 0
    p32.adaptive_gate.check(bg32, has_active_track=True)  # fresh diff vs flame32
    p32._mock_fast_out = [
        _Det32([352.0, 152.0, 468.0, 288.0], 0.85, 410.0, 280.0, 1.0),
        _Det32([30.0, 30.0, 110.0, 100.0], 0.62, 70.0, 95.0, 1.0),
    ]
    _ = p32.detect_layer1_adaptive(flame32, has_active_track=True, roi_track_boxes=tbox32)
    check(
        len(out_clr32) == 1 and fast_after_clr == 1 and full_after_clr == 0 and calls32["full"] == 1,
        f"outside_cue_via_tier1: cleared(fast={fast_after_clr},full={full_after_clr}), 2nd_fire(full={calls32['full']})",
    )
except Exception as e:
    check(False, f"Test 32 Layer 1 Fast Edge CPU Scheduler that bai: {e}")


print("\n[33] Test DSNT Adaptive Close-Up Scale Gate (OOD Protection)")
try:
    from dsnt_uncertainty import DEFAULT_DSNT_PW_ONNX, DSNTUncertaintyEstimator

    # 1. Pure scale-gate ramp checks on 640x360 frame
    g_cctv = DSNTUncertaintyEstimator.compute_scale_gate([280.0, 150.0, 333.0, 215.0], 640, 360)   # max_frac=0.18, area=0.015
    g_mid = DSNTUncertaintyEstimator.compute_scale_gate([280.0, 100.0, 335.0, 226.0], 640, 360)    # max_frac=0.35, area=0.030
    g_ood = DSNTUncertaintyEstimator.compute_scale_gate([100.0, 30.0, 480.0, 330.0], 640, 360)     # max_frac=0.83, area=0.495
    check(
        g_cctv == 1.0 and 0.45 <= g_mid <= 0.55 and g_ood == 0.0,
        f"scale_gate ramp: cctv={g_cctv:.2f}, mid={g_mid:.2f}, ood={g_ood:.2f}",
    )

    # 2. Live ONNX check with v8b compact refiner
    if Path(DEFAULT_DSNT_PW_ONNX).exists():
        import cv2 as _cv2_33
        img33 = np.full((360, 640, 3), 25, dtype=np.uint8)
        _cv2_33.circle(img33, (306, 185), 18, (40, 190, 255), -1)
        est_on33 = DSNTUncertaintyEstimator(DEFAULT_DSNT_PW_ONNX, refine_blend=1.0, adaptive_scale_gate=True)
        est_off33 = DSNTUncertaintyEstimator(DEFAULT_DSNT_PW_ONNX, refine_blend=1.0, adaptive_scale_gate=False)

        r_cctv = est_on33.estimate(img33, [280.0, 150.0, 333.0, 215.0], 306.0, 210.0)
        assert r_cctv is not None
        check(
            r_cctv.refinement_applied is True and r_cctv.effective_blend_xy == (1.0, 1.0),
            f"CCTV-scale box keeps full blend: applied={r_cctv.refinement_applied}, eff={r_cctv.effective_blend_xy}",
        )

        ood_box33 = [100.0, 30.0, 480.0, 330.0]
        kx33, ky33 = 290.0, 320.0
        r_ood_on = est_on33.estimate(img33, ood_box33, kx33, ky33)
        r_ood_off = est_off33.estimate(img33, ood_box33, kx33, ky33)
        assert r_ood_on is not None and r_ood_off is not None
        eigs33 = np.linalg.eigvalsh(r_ood_on.cov_2d_px)
        check(
            r_ood_on.refinement_applied is False
            and r_ood_on.refined_xy == (kx33, ky33)
            and r_ood_on.effective_blend_xy == (0.0, 0.0)
            and np.all(np.isfinite(r_ood_on.cov_2d_px))
            and float(eigs33.min()) >= -1e-9,
            f"OOD close-up damped to raw: eff={r_ood_on.effective_blend_xy}, min_eig={eigs33.min():.3f}",
        )
        check(
            r_ood_off.effective_blend_xy == (1.0, 1.0),
            f"adaptive_scale_gate=False preserves legacy blend: eff={r_ood_off.effective_blend_xy}",
        )
except Exception as e:
    check(False, f"Test 33 DSNT Adaptive Scale Gate that bai: {e}")

# ---- Test 34: Phase Q1 — Safe Non-Floor Snap + Continuous Soft H_bg + Pitch OOD Gate ----
print("\n[Test 34] Phase Q1: Safe non-floor snap + soft H_bg + pitch OOD gate")
try:
    from static_elevation_prior import StaticRoomElevationPrior
    from cctv_geometry_3d import CCTVGroundPlaneLocalizer, floor_normal_from_tilt

    # 34a: Elevated pixel with pid0==0 beside floor pixels must NOT snap down to floor (Z=0)
    H34, W34 = 64, 64
    h_map34 = np.zeros((H34, W34), dtype=np.float32)
    z_map34 = np.full((H34, W34), 3.0, dtype=np.float32)
    pid34 = np.ones((H34, W34), dtype=np.uint8)  # floor = 1
    hc34 = np.full((H34, W34), 0.98, dtype=np.float16)
    # Small elevated furniture edge strip (pid=0, h=0.68m) surrounded by floor (pid=1)
    h_map34[28:36, 28:36] = 0.68
    pid34[28:36, 28:36] = 0
    hc34[28:36, 28:36] = 0.70
    prior34 = StaticRoomElevationPrior(
        elevation_map_m=h_map34, depth_map_m=z_map34,
        fit_scale_a=1.0, fit_shift_b=0.0, floor_inlier_ratio=0.95, floor_rel_mae=0.01,
        backend_name="test_q1", elev_floor_thr_m=0.28,
        plane_id_map=pid34, horiz_cos_map=hc34,
    )
    q34 = prior34.query(32.0, 32.0, patch_radius=2)
    check(
        q34.z_elev_m >= 0.50 and q34.plane_id != 1,
        f"Elevated pid0==0 beside floor keeps height: z={q34.z_elev_m:.3f}m, pid={q34.plane_id}",
    )

    # 34b: Soft transition (0.27 m just below 0.28 m hard thr) must stay elevated, not drop to 0.0 m
    h_soft34 = np.full((H34, W34), 0.27, dtype=np.float32)
    prior_soft34 = StaticRoomElevationPrior(
        elevation_map_m=h_soft34, depth_map_m=np.full((H34, W34), 2.8, dtype=np.float32),
        fit_scale_a=1.0, fit_shift_b=0.0, floor_inlier_ratio=0.95, floor_rel_mae=0.01,
        backend_name="test_q1_soft", elev_floor_thr_m=0.28,
    )
    K34 = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    loc34 = CCTVGroundPlaneLocalizer(height_m=1.9, K=K34, n_cam=floor_normal_from_tilt(44.0, 0.0), elevation_prior=prior_soft34)
    r34_soft = loc34.localize(32.0, 32.0, use_temporal_filter=False)
    check(
        r34_soft is not None and r34_soft.z_elev_m > 0.15 and r34_soft.source != "floor_geom",
        f"Soft transition at 0.27m stays elevated: z={getattr(r34_soft, 'z_elev_m', -1):.3f}m, src={getattr(r34_soft, 'source', None)}",
    )

    # 34c: Steep mount (pitch=44 deg) triggers automatic OOD Gate to H_bg even with lifting_head attached
    class _DummyZeroHead:
        elev_thresh = 0.50
        def predict_with_uncertainty(self, *a, **kw):
            return 0.0, 0.0, 3.0, 0.10, 0.20

    loc_steep34 = CCTVGroundPlaneLocalizer(
        height_m=1.9, K=K34, n_cam=floor_normal_from_tilt(44.0, 0.0),
        lifting_head=_DummyZeroHead(), elevation_prior=prior_soft34,
    )
    r34_steep = loc_steep34.localize(32.0, 32.0, box_xyxy=[20, 20, 44, 44], image_size=(64, 64), use_temporal_filter=False)
    check(
        r34_steep is not None and r34_steep.source.startswith("elev_static_prior") and r34_steep.z_elev_m > 0.15,
        f"Steep pitch=44° auto OOD gate delegates to H_bg: src={getattr(r34_steep, 'source', None)}, z={getattr(r34_steep, 'z_elev_m', -1):.3f}m",
    )
except Exception as e:
    check(False, f"Test 34 Phase Q1 that bai: {e}")


# ---- Test 35: Core Bugfix Sprint (12 Silent Degraders) ----
print("\n[Test 35] Core Bugfix Sprint: cooldown, scan_skipped, StaticBgGate, Conformal chi2_2d, Kalman switch, dt_frames, roll sign, compact default")
try:
    from cctv_4layer_pipeline import (
        AdaptiveLayer1Config,
        FireCCTV4LayerPipeline,
        MotionGatedLayer1Gate,
    )
    from cctv_geometry_3d import (
        CCTVDirectLiftingHead,
        CCTVGroundPlaneLocalizer,
        DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS,
        DEFAULT_LIFTING_WEIGHTS,
        extract_underbase_surface_context,
        floor_normal_from_tilt,
    )
    from conformal_3d_ellipsoid import (
        DEFAULT_CONFORMAL_V2_PATH,
        MondrianConformal3DCalibrator,
        chi2_2d_radius,
    )
    from anisotropic_3d_filter import (
        Anisotropic3DInformationFilter,
        AnisotropicFilterConfig,
        build_full_rank_measurement_cov,
    )
    from static_bg_foreground_gate import ForegroundGateConfig, StaticBackgroundForegroundGate
    from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine, TrackState

    # 35.1: cooldown_left cleared immediately when Tier-2 returns [] on a heartbeat frame
    class _Pipe35(FireCCTV4LayerPipeline):
        pass
    p35 = object.__new__(_Pipe35)
    p35.adaptive_cfg = AdaptiveLayer1Config.fast_edge_cpu()
    p35.adaptive_gate = MotionGatedLayer1Gate(p35.adaptive_cfg)
    p35.foreground_gate = None
    p35.roi_verifier = None
    p35.dsnt_estimator = None
    p35.camera = None
    p35.sess = object()
    p35.input_name = "images"
    p35.imgsz = 768
    p35.fast_sess = object()
    p35.fast_input_name = "images"
    p35.fast_imgsz = 384
    p35.conf_thr = 0.5
    p35._roi_streak = 0
    p35._dsnt_streak = 0
    p35._last_detect_fg_checked = False
    p35._last_detect_gncc = None
    p35._last_scan_skipped = False
    _calls35 = {"fast": 0, "full": 0}
    def _mock_run35(sess, name, imgsz, img_bgr, thr):
        if sess is p35.fast_sess:
            _calls35["fast"] += 1
            return [Layer1Detection(box_xyxy=[20, 20, 80, 80], conf=0.25, kx=50.0, ky=75.0)]
        _calls35["full"] += 1
        return []
    p35._run_session = _mock_run35
    idle35 = np.full((120, 160, 3), 40, dtype=np.uint8)
    _ = p35.detect_layer1_adaptive(idle35)  # frame 1: first_frame -> Tier-1 hit -> Tier-2 rejects
    _ = p35.detect_layer1_adaptive(idle35)  # frame 2: must NOT fire cooldown_tier2!
    check(
        _calls35["full"] == 1 and p35.adaptive_gate.cooldown_left == 0,
        f"cooldown_left cleared on Tier-2 empty: full_calls={_calls35['full']}, cd={p35.adaptive_gate.cooldown_left}",
    )

    # 35.2: scan_skipped=True preserves REJECTED_STATIC tracks past max_miss
    eng35 = Layer4TemporalEngine(cfg=Layer4Config(max_miss=3, enable_static_filter=False))
    eng35.step([Layer1Detection(box_xyxy=[10, 10, 50, 50], conf=0.6, kx=30.0, ky=48.0)], image_size=(160, 120))
    eng35.tracks[0].state = TrackState.REJECTED_STATIC
    for _ in range(10):
        eng35.step([], image_size=(160, 120), scan_skipped=True)
    check(
        len(eng35.tracks) == 1 and eng35.tracks[0].state == TrackState.REJECTED_STATIC,
        f"scan_skipped keeps REJECTED_STATIC alive: n={len(eng35.tracks)}",
    )

    # 35.3: StaticBackgroundForegroundGate vetoes noisy flat patch AND self-luminous lamp under shadow dimming
    rng35 = np.random.default_rng(35)
    bg35 = np.full((240, 320, 3), 120, dtype=np.uint8)
    bg35[100:140, 140:180] = 235  # bright self-luminous lamp
    fg35_gate = StaticBackgroundForegroundGate(bg35, cfg=ForegroundGateConfig())
    # Noisy flat patch with wall dimmed 0.65x while lamp stays self-luminous 235
    cur_lamp35 = np.clip(bg35.astype(np.float32) * 0.65 + rng35.normal(0, 3.0, bg35.shape), 0, 255).astype(np.uint8)
    cur_lamp35[100:140, 140:180] = np.clip(235.0 + rng35.normal(0, 3.0, (40, 40, 3)), 0, 255).astype(np.uint8)
    dec_lamp = fg35_gate.evaluate_detection(cur_lamp35, [140, 100, 180, 140], conf=0.6)
    # Real newly emerged warm fire on flat wall
    cur_fire35 = bg35.copy()
    cur_fire35[40:80, 40:80] = (20, 140, 255)  # BGR orange flame
    dec_fire = fg35_gate.evaluate_detection(cur_fire35, [40, 40, 80, 80], conf=0.6)
    check(
        (not dec_lamp.keep) and dec_fire.keep,
        f"StaticBgGate self-luminous+noise: lamp={dec_lamp.reason}, fire={dec_fire.reason}",
    )

    # 35.4: Conformal chi2_2d floor safeguard + localize() 3-stratum routing to elev_fused
    cal35 = MondrianConformal3DCalibrator.load_json(DEFAULT_CONFORMAL_V2_PATH)
    q_fl35 = cal35.get_quantile("floor", 0.05)
    K35 = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n35 = floor_normal_from_tilt(20.0, 0.0)
    class _CleanElevHead35:
        elev_thresh = 0.50
        def predict_with_uncertainty(self, *a, **kw):
            return 0.92, 0.70, 4.0, 0.08, 0.25
    loc35 = CCTVGroundPlaneLocalizer(
        height_m=2.2, K=K35, n_cam=n35, lifting_head=_CleanElevHead35(),
        conformal_calibrator=cal35, conformal_alpha=0.05, use_fullstack_cov=True,
    )
    r35 = loc35.localize(320.0, 320.0, box_xyxy=[300, 260, 340, 325], image_size=(640, 480), use_temporal_filter=False)
    check(
        q_fl35 >= chi2_2d_radius(0.05) - 1e-9
        and r35 is not None
        and r35.conformal_ellipsoid is not None
        and r35.conformal_ellipsoid.stratum == "elev_fused",
        f"Conformal floor chi2_2d={q_fl35:.4f} & 3-stratum={getattr(r35.conformal_ellipsoid, 'stratum', None)}",
    )

    # 35.5: Anisotropic3DInformationFilter converges rapidly on floor -> elev switch (no 30-frame lag)
    kf35 = Anisotropic3DInformationFilter(AnisotropicFilterConfig())
    p_fl35 = np.array([0.0, 0.8, 3.0], dtype=np.float64)
    R_fl35 = build_full_rank_measurement_cov(np.eye(3) * 0.002, n35, p_fl35, is_elevated=False, cfg=kf35.cfg)
    for _ in range(15):
        kf35.update(p_fl35, R_fl35, n35, src="floor_geom")
    p_el35 = p_fl35 + 0.50 * n35
    R_el35 = build_full_rank_measurement_cov(np.eye(3) * 0.01, n35, p_el35, is_elevated=True, cfg=kf35.cfg)
    out_sw1 = kf35.update(p_el35, R_el35, n35, src="elev_static_prior")
    out_sw2 = kf35.update(p_el35, R_el35, n35, src="elev_static_prior")
    err_sw2 = float(np.linalg.norm(out_sw2.xyz - p_el35))
    check(
        err_sw2 < 0.08,
        f"Kalman floor->elev switch converges <=2 frames: err1={np.linalg.norm(out_sw1.xyz - p_el35):.3f}m, err2={err_sw2:.3f}m",
    )

    # 35.6: _FireTrack passes dt_frames = missed_before + 1 (not always 1) after missed frames
    loc35_dt = CCTVGroundPlaneLocalizer(height_m=2.2, K=K35, n_cam=n35)
    _dt_seen = []
    _orig_loc35 = loc35_dt.localize
    def _wrap_loc35(*a, **kw):
        _dt_seen.append(kw.get("dt_sec"))
        return _orig_loc35(*a, **kw)
    loc35_dt.localize = _wrap_loc35
    eng35_dt = Layer4TemporalEngine(cfg=Layer4Config(fps=10.0, min_hits=1, max_miss=5))
    eng35_dt._spawn_localizer = lambda *a, **kw: loc35_dt
    d35 = Layer1Detection(box_xyxy=[300, 260, 340, 340], conf=0.8, kx=320.0, ky=340.0)
    eng35_dt.step([d35], image_size=(640, 480))
    eng35_dt.step([], image_size=(640, 480))
    eng35_dt.step([], image_size=(640, 480))
    eng35_dt.step([d35], image_size=(640, 480))
    check(
        len(_dt_seen) >= 2 and abs(float(_dt_seen[-1]) - 0.3) < 1e-6,
        f"dt_sec after 2 missed frames @10fps = {_dt_seen[-1] if _dt_seen else None} (expect 0.3)",
    )

    # 35.7: extract_underbase_surface_context samples along -tan(roll) for vertical furniture facade
    import math as _math35
    H_r, W_r = 480, 640
    img_r = np.full((H_r, W_r, 3), 120, dtype=np.uint8)
    roll_r = 15.0
    n_r = floor_normal_from_tilt(20.0, roll_r)
    slope_true = -_math35.tan(_math35.radians(roll_r))
    for y in range(210, 310):
        cx_line = int(round(320.0 + (y - 200.0) * slope_true))
        img_r[y, max(0, cx_line - 6) : min(W_r, cx_line + 7)] = (30, 30, 210)
    ctx_r = extract_underbase_surface_context(img_r, 320.0, 200.0, [300, 160, 340, 205], K35, 2.2, n_r)
    check(
        float(ctx_r[9]) > 0.5 and float(ctx_r[1]) > 0.05,
        f"roll=+15deg facade follows -tan(roll): has_facade={ctx_r[9]:.1f}, ze1={ctx_r[1]:.3f}m",
    )

    # 35.8: Default CCTVDirectLiftingHead loads compact_64_32 and honors saved elev_thresh=0.535
    if DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS.exists():
        hd35 = CCTVDirectLiftingHead()
        check(
            DEFAULT_LIFTING_WEIGHTS == DEFAULT_LIFTING_HETERO_COMPACT_WEIGHTS
            and hd35.is_heteroscedastic
            and abs(hd35.elev_thresh - 0.535) < 1e-4,
            f"default lifting head=compact, is_hetero={hd35.is_heteroscedastic}, elev_thresh={hd35.elev_thresh:.3f}",
        )
except Exception as e:
    check(False, f"Test 35 Core Bugfix Sprint that bai: {e}")


# ---- Test 36: Phase Q2 Core Opt — z_proj Grazing Stability & Close-Up Zero-Sawtooth Tier-2.5 ----
print("\n[Test 36] Phase Q2 Core Opt: z_proj grazing-ray stability + close-up sg=0 Tier-2.5 zero-sawtooth")
try:
    import types as _types36
    from cctv_4layer_pipeline import (
        AdaptiveLayer1Config as _A1Cfg36,
        FireCCTV4LayerPipeline as _Pipe36,
        MotionGatedLayer1Gate as _Gate36,
    )
    from cctv_geometry_3d import floor_normal_from_tilt as _fn36
    from static_elevation_prior import StaticRoomElevationPrior as _Prior36

    # 36.1: Orthogonal ray-projected z_proj prevents 1/|n_dot_r| blowup at grazing rays
    H36, W36 = 120, 160
    K36 = np.array([[160.0, 0.0, 80.0], [0.0, 160.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n36 = _fn36(10.0, 0.0)
    h36 = 1.60
    uu36, vv36 = np.meshgrid(np.arange(W36, dtype=np.float64), np.arange(H36, dtype=np.float64))
    rx36 = (uu36 - K36[0, 2]) / K36[0, 0]
    ry36 = (vv36 - K36[1, 2]) / K36[1, 1]
    ray36 = np.stack([rx36, ry36, np.ones_like(rx36)], axis=-1)
    ndr36 = rx36 * n36[0] + ry36 * n36[1] + n36[2]
    # Floor everywhere where ndr36 < -0.05
    z_fl36 = np.where(ndr36 < -0.05, -h36 / np.minimum(ndr36, -0.05), 10.0)
    P36 = z_fl36[..., None] * ray36
    N36 = np.broadcast_to(n36[None, None, :], (H36, W36, 3)).copy()
    # Add a far elevated target at grazing ray (v=44 -> ry=-0.10, ndr ≈ -0.075, z_true=8.5m)
    # with a small -0.15m vertical height perturbation (which old z_ray blew up by 1/0.075 = +2.0m!)
    vy36, ux36 = 44, 80
    r_g36 = ray36[vy36, ux36]
    # True point at z=8.5m, plus small vertical shift (-0.15m along n36 -> off-ray by 0.15m)
    P36[vy36 - 4:vy36 + 5, ux36 - 4:ux36 + 5] = 8.5 * r_g36 - 0.15 * n36
    pr36 = _Prior36.from_point_map_and_normals(
        P36.astype(np.float32), N36.astype(np.float32), K36, h36, n36,
        valid_mask=(ndr36 < -0.05), backend_name="test_q2_zproj", align_mode="scaleshift3d",
    )
    z_bg_g36 = float(pr36.depth_map_m[vy36, ux36])
    check(
        abs(z_bg_g36 - 8.5) < 0.35,
        f"z_proj grazing depth stays accurate (no 1/|denom| blowup): z_bg={z_bg_g36:.3f}m (true=8.50m)",
    )

    # 36.2: Close-up OOD box (sg=0.0) stays in Tier-2.5 with 0.0px static sawtooth + exact delta tracking
    class _MockOODDSNT36:
        adaptive_scale_gate = True
        scale_gate_max_frac_lo = 0.28
        scale_gate_max_frac_hi = 0.42
        scale_gate_area_frac_lo = 0.045
        scale_gate_area_frac_hi = 0.080
        def __init__(self):
            self.motion = (0.0, 0.0)
        def estimate(self, img_bgr, box, kx, ky):
            # Constant (+15, -10) OOD bias relative to true anchor (240, 240) + true motion
            return _types36.SimpleNamespace(
                mu_u=240.0 + 15.0 + self.motion[0],
                mu_v=240.0 - 10.0 + self.motion[1],
                peak_prob=0.60,
                entropy_norm=0.20,
                sigma_u_px=4.0,
                sigma_v_px=4.0,
                cov_2d_px=np.diag([16.0, 16.0]),
            )

    p36 = object.__new__(_Pipe36)
    p36.adaptive_cfg = _A1Cfg36(enable_dsnt_track=True, dsnt_track_max_streak=10, roi_check_outside_cue=False)
    p36.adaptive_gate = _Gate36(p36.adaptive_cfg)
    p36.dsnt_estimator = _MockOODDSNT36()
    p36.foreground_gate = None
    p36._dsnt_streak = 0
    fr36 = np.full((272, 480, 3), 30, dtype=np.uint8)
    fr36[20:260, 60:420] = (20, 145, 250)  # close-up flame filling 66% of frame (sg=0.0)
    ood_box36 = [60.0, 20.0, 420.0, 260.0]
    # Frame 1 (static flame): bias=(+15, -10) from Tier-2 anchor -> must stay at exact (240, 240)
    r36_1 = p36._run_tier25_dsnt_track(fr36, [(ood_box36, 240.0, 240.0, 0.90, (15.0, -10.0))], thr=0.30)
    # Frame 2 (flame shifts by +3, +2): must track to exact (243, 242) without dropping Tier-2.5
    p36.dsnt_estimator.motion = (3.0, 2.0)
    r36_2 = (
        p36._run_tier25_dsnt_track(
            fr36, [(r36_1[0].box_xyxy, r36_1[0].kx, r36_1[0].ky, r36_1[0].conf, r36_1[0].dsnt_ood_bias_xy)], thr=0.30
        )
        if r36_1
        else None
    )
    check(
        r36_1 is not None
        and r36_2 is not None
        and abs(r36_1[0].kx - 240.0) < 1e-6
        and abs(r36_1[0].ky - 240.0) < 1e-6
        and abs(r36_2[0].kx - 243.0) < 1e-6
        and abs(r36_2[0].ky - 242.0) < 1e-6
        and p36.adaptive_gate.stats["tier25_dsnt"] == 2,
        f"sg=0 Tier-2.5 zero-sawtooth: f1=({r36_1[0].kx:.1f},{r36_1[0].ky:.1f}), f2=({r36_2[0].kx:.1f},{r36_2[0].ky:.1f}), hits={p36.adaptive_gate.stats['tier25_dsnt']}",
    )
except Exception as e:
    check(False, f"Test 36 Phase Q2 Core Opt that bai: {e}")


# ---- Test 37: Phase Q3 SR-AC3D (Weighted CP, DtACI, GeoCalib Balance, Layer4 sigma_f_rel) ----
print("\n[Test 37] Phase Q3 SR-AC3D: weighted_conformal_quantile, DtACIConformal3D, GeoCalib balance & Layer4 sigma_f_rel")
try:
    import math as _math37
    import time as _time37
    from conformal_3d_ellipsoid import (
        DEFAULT_CONFORMAL_V2_PATH,
        DtACIConformal3D,
        MondrianConformal3DCalibrator,
        chi2_3d_radius,
        chi2_sf,
        split_conformal_quantile,
        weighted_conformal_quantile,
    )
    from geocalib_zero_target import (
        build_geocalib_cov_3x3,
        calibrate_geocalib_uncertainties,
    )
    from cctv_geometry_3d import CCTVGroundPlaneLocalizer, floor_normal_from_tilt
    from temporal_layer4 import Layer4Config, Layer4TemporalEngine

    # 37.1: weighted_conformal_quantile matches split_conformal_quantile for uniform weights & shifts monotonically
    rng37 = np.random.default_rng(20270102)
    s37 = rng37.exponential(1.2, size=100)
    q_split37 = split_conformal_quantile(s37, 0.05)
    q_w_unif37 = weighted_conformal_quantile(s37, np.ones_like(s37), 0.05)
    w_hi37 = np.where(s37 > np.median(s37), 5.0, 0.5)
    w_lo37 = np.where(s37 <= np.median(s37), 5.0, 0.5)
    q_w_hi37 = weighted_conformal_quantile(s37, w_hi37, 0.05)
    q_w_lo37 = weighted_conformal_quantile(s37, w_lo37, 0.05)
    check(
        abs(q_split37 - q_w_unif37) < 1e-12
        and q_w_hi37 >= q_w_unif37 - 1e-12
        and q_w_lo37 <= q_w_unif37 + 1e-12
        and abs(chi2_sf(7.814727903251179, dof=3) - 0.05) < 1e-6,
        f"weighted_conformal_quantile exact (unif={q_w_unif37:.4f}==split={q_split37:.4f}, hi={q_w_hi37:.4f} >= lo={q_w_lo37:.4f})",
    )

    # 37.2: DtACIConformal3D step-shift recovery + unsupervised NIS guard + <25us/step latency
    cal37 = MondrianConformal3DCalibrator.load_json(DEFAULT_CONFORMAL_V2_PATH)
    cal37_sr = cal37.with_sr_ac3d(shift_robust_chi2=True)
    dtaci = DtACIConformal3D(cal37_sr, alpha=0.05)
    q0_dt = dtaci.get_quantile("floor")
    # Supervised shift burst -> q must widen significantly, then recover coverage
    for _ in range(15):
        dtaci.update(4.8, group="floor")
    q_burst = dtaci.get_quantile("floor")
    # Return to nominal low scores -> q must relax downward
    for _ in range(60):
        dtaci.update(0.8, group="floor")
    q_relax = dtaci.get_quantile("floor")
    # Unsupervised NIS guard
    dtaci_nis = DtACIConformal3D(cal37_sr, alpha=0.05)
    q_nis0 = dtaci_nis.get_quantile("elev_fused")
    for _ in range(12):
        dtaci_nis.update_unsupervised_nis(5.2, dof=3, group="elev_fused")
    q_nis_burst = dtaci_nis.get_quantile("elev_fused")
    # Latency benchmark
    t0_37 = _time37.perf_counter()
    for _ in range(500):
        dtaci_nis.update_unsupervised_nis(1.5, dof=3, group="elev_fused")
    us_per_step37 = (_time37.perf_counter() - t0_37) * 1.0e6 / 500.0
    check(
        cal37_sr.get_quantile("elev_fused", 0.05) >= chi2_3d_radius(0.05) - 1e-9
        and cal37.get_quantile("elev_fused", 0.05) < chi2_3d_radius(0.05)
        and q_burst > 1.25 * q0_dt
        and q_relax < q_burst
        and q_nis_burst > 1.20 * q_nis0
        and us_per_step37 < 50.0,
        f"DtACIConformal3D shift/NIS valid (q0={q0_dt:.2f}->burst={q_burst:.2f}->relax={q_relax:.2f}, "
        f"nis={q_nis0:.2f}->{q_nis_burst:.2f}, {us_per_step37:.1f}us/step)",
    )

    # 37.3: GeoCalib pinhole floor, distorted collinearity cap, bounded sig_trans & effective_dof=3
    sp_pin, sr_pin, sf_pin = calibrate_geocalib_uncertainties(
        _math37.radians(2.0), _math37.radians(0.8), 40.0, 500.0, camera_model="pinhole", k1=0.0
    )
    sp_dist, sr_dist, sf_dist = calibrate_geocalib_uncertainties(
        _math37.radians(3.5), _math37.radians(0.9), 110.0, 500.0, camera_model="simple_radial", k1=-0.03
    )
    _, _, sf_dist_wide = calibrate_geocalib_uncertainties(
        _math37.radians(3.5), _math37.radians(0.9), 110.0, 500.0, camera_model="simple_radial", k1=-0.30
    )
    ccov_pin = build_geocalib_cov_3x3(
        _math37.radians(2.0), _math37.radians(0.8), 40.0, 500.0, 1.5, 0.03,
        fold_focal_into_h=False, camera_model="pinhole",
    )
    K37 = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n37 = floor_normal_from_tilt(20.0, 0.0)
    loc37_f = CCTVGroundPlaneLocalizer(
        height_m=2.0, K=K37, n_cam=n37, calib_cov=ccov_pin, sigma_f_rel=0.22,
        conformal_calibrator=cal37, conformal_alpha=0.05, use_fullstack_cov=True,
    )
    res37 = loc37_f.localize(320.0, 340.0, use_temporal_filter=False, cov_2d_px=np.eye(2))
    check(
        sf_pin > 0.08 + 1e-3
        and _math37.degrees(sp_pin) > 2.4
        and abs(sf_dist - (0.12 + 0.5 * 0.03)) < 1e-9
        and sf_dist_wide > sf_dist
        and res37 is not None
        and res37.conformal_ellipsoid is not None
        and res37.conformal_ellipsoid.q_radius >= chi2_3d_radius(0.05) - 1e-9,
        f"GeoCalib balance & effective_dof=3 valid (sf_pin={sf_pin:.3f}, sf_dist={sf_dist:.3f}, "
        f"sf_wide={sf_dist_wide:.3f}, q_fl_uncert={res37.conformal_ellipsoid.q_radius:.3f})",
    )

    # 37.4: Layer4TemporalEngine forwards sigma_f_rel to spawned localizer
    eng37 = Layer4TemporalEngine(
        cfg=Layer4Config.production_cctv(calib_cov=ccov_pin, sigma_f_rel=0.11),
        default_K=K37, default_height_m=2.0, default_n_cam=n37,
    )
    sp37 = eng37._spawn_localizer(K37, n37, 2.0)
    check(
        sp37 is not None and abs(sp37.sigma_f_rel - 0.11) < 1e-12,
        f"Layer4TemporalEngine forwards sigma_f_rel={getattr(sp37, 'sigma_f_rel', None)}",
    )
except Exception as e:
    check(False, f"Test 37 Phase Q3 SR-AC3D that bai: {e}")


# ---- Test 38: Phase Q4 Edge Layer-1 Warm-ROI Zoom & Live Layer-4 SR-AC3D + DtACI ----
print("\n[Test 38] Phase Q4: edge_q4 warm-hotspot ROI-zoom, candidate Track-ROI & Layer4 live DtACI + SR-AC3D")
try:
    from cctv_4layer_pipeline import (
        AdaptiveLayer1Config,
        FireCCTV4LayerPipeline,
        MotionGatedLayer1Gate,
    )
    from conformal_3d_ellipsoid import (
        DEFAULT_CONFORMAL_V2_PATH,
        MondrianConformal3DCalibrator,
    )
    from cctv_geometry_3d import floor_normal_from_tilt
    from temporal_layer4 import Layer1Detection, Layer4Config, Layer4TemporalEngine

    # 38.1: Default backward compatibility + edge_q4() preset fields
    cfg_def38 = AdaptiveLayer1Config()
    cfg_q4_38 = AdaptiveLayer1Config.edge_q4()
    l4_def38 = Layer4Config()
    l4_q4_38 = Layer4Config.production_cctv_q4(dtaci_alpha=0.05)
    check(
        (not cfg_def38.enable_warm_roi_zoom)
        and (not cfg_def38.tier1_confirm_via_roi)
        and (not cfg_def38.roi_include_candidates)
        and cfg_q4_38.enable_warm_roi_zoom
        and cfg_q4_38.tier1_confirm_via_roi
        and cfg_q4_38.roi_include_candidates
        and (not l4_def38.enable_sr_ac3d)
        and (not l4_def38.enable_dtaci)
        and l4_q4_38.enable_sr_ac3d
        and l4_q4_38.enable_dtaci
        and abs(l4_q4_38.dtaci_alpha - 0.05) < 1e-12
        and hasattr(FireCCTV4LayerPipeline, "from_q4_production_defaults"),
        "Q4 opt-in defaults preserved & edge_q4/production_cctv_q4 presets valid",
    )

    # 38.2: Warm-hotspot ROI-zoom detects small flame on 1920x1080 crop with 0 full-frame 768px calls
    pipe38 = object.__new__(FireCCTV4LayerPipeline)
    pipe38.sess = "main768"
    pipe38.input_name = "images"
    pipe38.imgsz = 768
    pipe38.fast_sess = "fast384"
    pipe38.fast_input_name = "images"
    pipe38.fast_imgsz = 384
    pipe38.conf_thr = 0.50
    pipe38.iou_thr = 0.45
    pipe38.camera = None
    pipe38.adaptive_cfg = AdaptiveLayer1Config.edge_q4()
    pipe38.adaptive_gate = MotionGatedLayer1Gate(pipe38.adaptive_cfg)
    pipe38.foreground_gate = None
    pipe38._roi_streak = 0
    pipe38._dsnt_streak = 0
    pipe38._last_detect_fg_checked = False
    pipe38._last_detect_gncc = None
    pipe38._last_scan_skipped = False

    # Synthetic 1080p RGB indoor frame pair: small warm flame at (1280, 490) (44x44px)
    bg38 = np.full((1080, 1920, 3), (60, 75, 90), dtype=np.uint8)
    fire38 = bg38.copy()
    fire38[468:512, 1258:1302] = (20, 165, 250)  # BGR bright orange flame
    calls38 = []

    def _mock_run38(sess, in_name, imgsz, img_bgr, thr):
        h_in, w_in = img_bgr.shape[:2]
        calls38.append((sess, w_in, h_in))
        # Simulate Tier-1 384px full-frame missing the tiny 44px flame,
        # while 480x480 zoomed crop around the warm hotspot detects it cleanly!
        if sess == "fast384" and w_in <= 512 and h_in <= 512:
            # Find warm centroid inside crop
            warm = (img_bgr[..., 2] >= 200) & (img_bgr[..., 0] <= 60)
            ys, xs = np.where(warm)
            if xs.size >= 20:
                x1, x2 = float(xs.min()), float(xs.max())
                y1, y2 = float(ys.min()), float(ys.max())
                return [
                    Layer1Detection(
                        box_xyxy=[x1, y1, x2, y2],
                        conf=0.82,
                        kx=0.5 * (x1 + x2),
                        ky=y2 - 2.0,
                        kpt_vis=1.0,
                    )
                ]
        return []

    pipe38._run_session = _mock_run38
    # Frame 1 (bg): initializes Tier-0 prev_gray
    _ = pipe38.detect_layer1_adaptive(bg38, has_active_track=False)
    # Frame 2 (small flame appears): Tier-0 warm_cue -> Tier-1 misses -> Warm-ROI zoom catches it!
    dets38 = pipe38.detect_layer1_adaptive(fire38, has_active_track=False)
    check(
        len(dets38) == 1
        and abs(dets38[0].kx - 1280.0) <= 5.0
        and abs(dets38[0].ky - 510.0) <= 5.0
        and pipe38.adaptive_gate.stats["tier2_warm_roi_zoom"] == 1
        and pipe38.adaptive_gate.stats["tier2_highres"] == 0,
        f"Warm-hotspot ROI-zoom caught small flame (kx={dets38[0].kx:.1f}, ky={dets38[0].ky:.1f}) "
        f"with 0 full-frame 768px calls (zoom_calls={pipe38.adaptive_gate.stats['tier2_warm_roi_zoom']})",
    )

    # 38.3: Layer4TemporalEngine with enable_sr_ac3d=True + enable_dtaci=True adapts q_t under NIS shift & relaxes
    cal38_orig = MondrianConformal3DCalibrator.load_json(DEFAULT_CONFORMAL_V2_PATH)
    orig_sr_flag = bool(cal38_orig.shift_robust_chi2)
    K38 = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n38 = floor_normal_from_tilt(25.0, 0.0)
    cfg38_l4 = Layer4Config.production_cctv_q4(
        enable_p9_smoke_recall=False,
        enable_static_filter=False,
        enable_pfire_2d_jump_guard=False,
        enable_pfire_footprint_clamp=False,
        enable_parallel_pfire_branch=False,
        jump_gate_m=None,
        dtaci_alpha=0.05,
    )
    eng38 = Layer4TemporalEngine(
        cfg=cfg38_l4,
        default_K=K38,
        default_height_m=2.5,
        default_n_cam=n38,
        conformal_calibrator=cal38_orig,
    )
    # Verify non-mutating SR-AC3D copy
    check(
        bool(cal38_orig.shift_robust_chi2) == orig_sr_flag
        and bool(eng38.conformal_calibrator.shift_robust_chi2) is True,
        "enable_sr_ac3d=True creates non-mutating SR-AC3D calibrator copy",
    )

    cov_tight38 = np.diag([1.0, 1.0])
    # Warm up confirmed track on steady floor fire at (640, 520)
    q_steady0 = None
    alpha_steady0 = None
    out_last = None
    for _ in range(4):
        d_st = Layer1Detection(
            box_xyxy=[620.0, 480.0, 660.0, 522.0],
            conf=0.90,
            kx=640.0,
            ky=520.0,
            cov_2d_px=cov_tight38,
        )
        outs = eng38.step([d_st], image_size=(1280, 720))
        out_last = outs[0]
    q_steady0 = out_last.dtaci_q_t
    alpha_steady0 = out_last.dtaci_alpha_t

    # Inject synthetic innovation shift (oscillating +/-28px in y -> high Kalman NIS every step)
    for k_sh in range(12):
        dy_sh = 28.0 if (k_sh % 2 == 0) else -28.0
        ky_sh = 520.0 + dy_sh
        d_sh = Layer1Detection(
            box_xyxy=[620.0, ky_sh - 40.0, 660.0, ky_sh + 2.0],
            conf=0.90,
            kx=640.0,
            ky=ky_sh,
            cov_2d_px=cov_tight38,
        )
        outs = eng38.step([d_sh], image_size=(1280, 720))
        out_last = outs[0]
    q_shift38 = out_last.dtaci_q_t
    alpha_shift38 = out_last.dtaci_alpha_t

    # Return to steady observations -> DtACI must relax q_t downward
    for _ in range(45):
        d_rx = Layer1Detection(
            box_xyxy=[620.0, 480.0, 660.0, 522.0],
            conf=0.90,
            kx=640.0,
            ky=520.0,
            cov_2d_px=cov_tight38,
        )
        outs = eng38.step([d_rx], image_size=(1280, 720))
        out_last = outs[0]
    q_relax38 = out_last.dtaci_q_t
    check(
        q_steady0 is not None
        and q_shift38 is not None
        and q_relax38 is not None
        and out_last.ellipsoid_radii_m is not None
        and out_last.ellipsoid_vol_m3 is not None
        and out_last.ellipsoid_vol_m3 > 0.0
        and q_shift38 > 1.15 * q_steady0
        and alpha_shift38 < alpha_steady0
        and q_relax38 < q_shift38,
        f"Live Layer4 DtACI adapts under NIS shift & relaxes "
        f"(q: {q_steady0:.3f}->{q_shift38:.3f}->{q_relax38:.3f}, "
        f"alpha: {alpha_steady0:.4f}->{alpha_shift38:.4f}, vol={out_last.ellipsoid_vol_m3:.5f}m3)",
    )
except Exception as e:
    check(False, f"Test 38 Phase Q4 that bai: {e}")


# ---- Test 39: Phase Q5 Dynamic H_bg Auto-Refresh (Trigger 1 Idle + Trigger 2 Fire Under-Base + Pipeline Hot-Swap) ----
print("\n[Test 39] Phase Q5: Dynamic H_bg Auto-Refresh (Trigger 1 Idle, Trigger 2 Fire Under-Base & Pipeline Hot-Swap)")
try:
    from cctv_4layer_pipeline import (
        CameraCalibrationProfile as _Cam39,
        FireCCTV4LayerPipeline as _Pipe39,
    )
    from cctv_geometry_3d import floor_normal_from_tilt as _fn39
    from dynamic_hbg_updater import (
        DynamicHbgConfig as _DynCfg39,
        DynamicHbgUpdater as _DynUp39,
        _fill_flame_mask_holes as _fill_holes39,
    )
    from static_elevation_prior import StaticRoomElevationPrior as _Prior39
    from temporal_layer4 import (
        Layer1Detection as _Det39,
        Layer4Config as _L4Cfg39,
        Layer4TemporalEngine as _L4Eng39,
    )

    H39, W39 = 360, 640
    # Textured synthetic room background (floor tiles + subtle grid so NCC is meaningful)
    yy39, xx39 = np.meshgrid(np.arange(H39), np.arange(W39), indexing="ij")
    bg39 = np.zeros((H39, W39, 3), dtype=np.uint8)
    tile39 = ((xx39 // 32 + yy39 // 32) % 2 == 0).astype(np.int16) * 18
    grad39 = (120 + (yy39 * 30) // H39 + tile39).clip(0, 255).astype(np.uint8)
    bg39[..., 0] = np.clip(grad39.astype(np.int16) - 8, 0, 255).astype(np.uint8)
    bg39[..., 1] = grad39
    bg39[..., 2] = np.clip(grad39.astype(np.int16) + 6, 0, 255).astype(np.uint8)

    def _make_prior39(elev_val: float, tag: str) -> _Prior39:
        h_map = np.full((H39, W39), float(elev_val), dtype=np.float32)
        z_map = np.full((H39, W39), 2.2, dtype=np.float32)
        return _Prior39(
            elevation_map_m=h_map,
            depth_map_m=z_map,
            fit_scale_a=1.0,
            fit_shift_b=0.0,
            floor_inlier_ratio=0.85,
            floor_rel_mae=0.015,
            backend_name=tag,
            camera_height_m=2.0,
        )

    prior_floor39 = _make_prior39(0.0, "init_floor")
    prior_refreshed39 = _make_prior39(0.70, "refreshed_70cm")

    # 39.1: Trigger 1 — rejects +25% pure lighting change, fires ONCE after synthetic new object settles
    t1_calls39 = []

    def _builder_t1(im, fm):
        t1_calls39.append(fm)
        return prior_refreshed39

    cfg39_t1 = _DynCfg39(settle_frames=4, idle_cooldown_frames=20)
    up39_t1 = _DynUp39(bg39, _builder_t1, cfg=cfg39_t1)
    # Prime prev_idle_gray + feed 8 frames with +25% global lighting shift -> must NOT trigger
    bright_bg39 = np.clip(bg39.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
    _ = up39_t1.observe_idle_frame(bg39, has_active_track=False)
    for _ in range(8):
        res_b = up39_t1.observe_idle_frame(bright_bg39, has_active_track=False)
        assert res_b is None
    light_zero_trig = (up39_t1.stats["idle_refreshes"] == 0)

    # Now place a coherent dark textured new object (stool+bucket) in lower center
    obj_frame39 = bg39.copy()
    obj_frame39[180:310, 250:390] = (38, 42, 48)
    obj_frame39[180:205, 255:385] = (185, 190, 195)  # metallic bucket rim
    # Moving frames (person placing object) -> should not settle
    move_frame39 = obj_frame39.copy()
    move_frame39[120:320, 120:240] = (50, 70, 90)
    _ = up39_t1.observe_idle_frame(move_frame39, has_active_track=False)
    # Settled idle frames -> must trigger on frame 4 (settle_frames=4) and NOT spam on frames 5..8
    t1_res = [up39_t1.observe_idle_frame(obj_frame39, has_active_track=False) for _ in range(8)]
    t1_hits = [i for i, r in enumerate(t1_res) if r is not None]
    check(
        light_zero_trig
        and len(t1_hits) == 1
        and t1_hits[0] == 4  # frame 0 has motion vs move_frame39; frames 1..4 are 4 settled frames
        and up39_t1.stats["idle_refreshes"] == 1
        and len(t1_calls39) == 1
        and t1_calls39[0] is None,
        f"Trigger 1 idle auto-refresh: lighting_ignored={light_zero_trig}, "
        f"hits={t1_hits}, refreshes={up39_t1.stats['idle_refreshes']}",
    )

    # 39.2: Trigger 2 — rejects floor fire-glow & mapped object, triggers ONCE on new under-base object
    t2_calls39 = []

    def _builder_t2(im, fm):
        t2_calls39.append(fm)
        return prior_refreshed39

    cfg39_t2 = _DynCfg39(fire_cooldown_frames=30)
    up39_t2 = _DynUp39(bg39, _builder_t2, cfg=cfg39_t2)
    kx39, ky39 = 320.0, 180.0
    det39 = _Det39(box_xyxy=[285.0, 95.0, 355.0, 185.0], conf=0.88, kx=kx39, ky=ky39)

    # (i) Floor fire-glow only: flame above ky, subtle orange tint + brightness on SAME floor texture below ky
    glow39 = bg39.copy()
    glow39[95:180, 290:350] = (20, 160, 250)  # orange flame
    # Warm glow on floor below ky (still same tile texture, slight brightness + R/G lift)
    sub_g = glow39[185:330, 240:400].astype(np.int16)
    sub_g[..., 0] = np.clip(sub_g[..., 0] + 6, 0, 255)
    sub_g[..., 1] = np.clip(sub_g[..., 1] + 18, 0, 255)
    sub_g[..., 2] = np.clip(sub_g[..., 2] + 35, 0, 255)
    glow39[185:330, 240:400] = sub_g.astype(np.uint8)
    r_glow39 = up39_t2.check_and_refresh_on_fire(glow39, [det39], current_prior=prior_floor39)

    # (ii) Mapped object already in I_bg -> must NOT trigger
    up39_mapped = _DynUp39(obj_frame39, _builder_t2, cfg=cfg39_t2)
    mapped_fire39 = obj_frame39.copy()
    mapped_fire39[95:178, 290:350] = (20, 160, 250)
    r_mapped39 = up39_mapped.check_and_refresh_on_fire(mapped_fire39, [det39], current_prior=prior_refreshed39)

    # (iii) Unmapped newly placed object under (kx, ky) -> must trigger ONCE with flame_masks clipped above ky
    newobj_fire39 = obj_frame39.copy()
    newobj_fire39[95:178, 290:350] = (20, 160, 250)
    r_new1 = up39_t2.check_and_refresh_on_fire(newobj_fire39, [det39], current_prior=prior_floor39)
    r_new2 = up39_t2.check_and_refresh_on_fire(newobj_fire39, [det39], current_prior=prior_refreshed39)
    check(
        r_glow39 is None
        and r_mapped39 is None
        and r_new1 is prior_refreshed39
        and r_new2 is None
        and up39_t2.stats["fire_underbase_refreshes"] == 1
        and len(t2_calls39) == 1
        and t2_calls39[0] is not None
        and len(t2_calls39[0]) == 1
        and t2_calls39[0][0][3] <= ky39 - 3.9,
        f"Trigger 2 fire under-base: glow_rej={r_glow39 is None}, mapped_rej={r_mapped39 is None}, "
        f"newobj_hit={r_new1 is not None}, cooldown_dedup={r_new2 is None}, "
        f"flame_mask={t2_calls39[0] if t2_calls39 else None}",
    )

    # 39.3: FireCCTV4LayerPipeline hot-swaps elevation_prior BEFORE Layer4.step on first fire frame
    K39 = np.array([[500.0, 0.0, W39 / 2.0], [0.0, 500.0, H39 / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n39 = _fn39(30.0, 0.0)
    cam39 = _Cam39(K=K39, height_m=2.0, pitch_deg=30.0, roll_deg=0.0, n_cam=n39)

    pipe39 = object.__new__(_Pipe39)
    pipe39.camera = cam39
    pipe39.conf_thr = 0.50
    pipe39.adaptive_cfg = None
    pipe39.adaptive_gate = None
    pipe39.foreground_gate = None
    pipe39.roi_verifier = None
    pipe39.elevation_prior = prior_floor39
    pipe39._last_detect_fg_checked = False
    pipe39._last_detect_gncc = None
    pipe39._last_scan_skipped = False
    pipe39.layer4 = _L4Eng39(
        cfg=_L4Cfg39(min_hits=1, enable_static_filter=False),
        elevation_prior=prior_floor39,
        default_K=K39,
        default_height_m=2.0,
        default_n_cam=n39,
    )
    pipe39.dynamic_hbg_updater = _DynUp39(bg39, lambda im, fm: prior_refreshed39, cfg=_DynCfg39())
    pipe39.detect_layer1_adaptive = lambda *a, **kw: [det39]

    outs39 = pipe39.process_frame(newobj_fire39)
    check(
        pipe39.elevation_prior is prior_refreshed39
        and pipe39.layer4.elevation_prior is prior_refreshed39
        and len(outs39) == 1
        and len(pipe39.layer4.tracks) == 1
        and pipe39.layer4.tracks[0].localizer is not None
        and pipe39.layer4.tracks[0].localizer.elevation_prior is prior_refreshed39
        and pipe39.dynamic_hbg_updater.stats["fire_underbase_refreshes"] == 1,
        f"FireCCTV4LayerPipeline hot-swapped elevation_prior before Layer4.step "
        f"(backend={pipe39.elevation_prior.backend_name}, tracks={len(pipe39.layer4.tracks)})",
    )

    # 39.4: _fill_flame_mask_holes fills masked flame box from unmasked support collar below y2 (zero-hole guard)
    h_hole39 = np.zeros((H39, W39), dtype=np.float32)
    z_hole39 = np.full((H39, W39), 2.5, dtype=np.float32)
    vm_hole39 = np.ones((H39, W39), dtype=bool)
    pid_hole39 = np.ones((H39, W39), dtype=np.uint8)
    hc_hole39 = np.full((H39, W39), 0.96, dtype=np.float16)
    # Support object collar below y=176 has H=0.70m, Z=1.60m, pid=2
    h_hole39[176:260, 270:370] = 0.70
    z_hole39[176:260, 270:370] = 1.60
    pid_hole39[176:260, 270:370] = 2
    # Flame box [80:176, 270:370] was masked out -> 0.0m, valid=False, pid=0
    vm_hole39[80:176, 270:370] = False
    pid_hole39[80:176, 270:370] = 0
    prior_hole39 = _Prior39(
        elevation_map_m=h_hole39,
        depth_map_m=z_hole39,
        fit_scale_a=1.0,
        fit_shift_b=0.0,
        floor_inlier_ratio=0.90,
        floor_rel_mae=0.01,
        backend_name="hole_test",
        camera_height_m=2.0,
        valid_surface_mask=vm_hole39,
        plane_id_map=pid_hole39,
        horiz_cos_map=hc_hole39,
    )
    _fill_holes39(prior_hole39, [(270.0, 80.0, 370.0, 176.0)])
    # Query 36px ABOVE original ky (upward YOLO ky jitter into flame body!)
    q_up39 = prior_hole39.query(320.0, 140.0)
    check(
        abs(q_up39.z_elev_m - 0.70) < 1e-3
        and abs(q_up39.z_depth_m - 1.60) < 1e-3
        and q_up39.plane_id == 2
        and bool(prior_hole39.valid_surface_mask[140, 320]) is True,
        f"_fill_flame_mask_holes preserves upward ky jitter: H={q_up39.z_elev_m:.3f}m, "
        f"Z={q_up39.z_depth_m:.2f}m, pid={q_up39.plane_id}",
    )
except Exception as e:
    check(False, f"Test 39 Phase Q5 Dynamic H_bg that bai: {e}")


# ---- Test 40: Phase A (Conditioning, DynamicHbg Grace/LBP/Throttle, Perspective Tier-0, Vel EMA & No-BG Flow Gate) ----
print("\n[Test 40] Phase A: Conditioning, DynamicHbg Grace/LBP/Throttle, Perspective Tier-0, Vel EMA & No-BG Flow Gate")
try:
    from types import SimpleNamespace as _NS40
    import cv2 as _cv40
    from cctv_4layer_pipeline import (
        AdaptiveLayer1Config as _A1Cfg40,
        CameraCalibrationProfile as _Cam40,
        MotionGatedLayer1Gate as _Gate40,
    )
    from cctv_geometry_3d import floor_normal_from_tilt as _fn40
    from dynamic_hbg_updater import (
        DynamicHbgConfig as _DynCfg40,
        DynamicHbgUpdater as _DynUp40,
        _masked_lbp_similarity as _lbp40,
    )
    from static_elevation_prior import StaticRoomElevationPrior as _Prior40
    from temporal_layer4 import (
        Layer1Detection as _Det40,
        Layer4Config as _L4Cfg40,
        Layer4TemporalEngine as _L4Eng40,
        TrackState as _TS40,
        _FireTrack as _Trk40,
    )

    # 40.1: Pre-Layer-4 conditioning & zero duplicate DSNT
    H40, W40 = 360, 640
    K40 = np.array([[500.0, 0.0, W40 / 2.0], [0.0, 500.0, H40 / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    n40 = _fn40(5.0, 0.0)  # Horizon at v ~ 180 - 500*tan(5 deg) ~ 136 px

    class _MockDSNT40:
        def __init__(self):
            self.calls = 0

        def estimate(self, frame_bgr, box_xyxy, kx, ky):
            self.calls += 1
            return _NS40(
                cov_2d_px=np.diag([2.25, 4.0]).astype(np.float64),
                mu_u=float(kx) + 1.5,
                mu_v=float(ky) - 1.0,
                refinement_applied=True,
                refined_xy=(float(kx) + 1.0, float(ky) - 0.5),
            )

    frame40_cond = np.full((H40, W40, 3), 90, dtype=np.uint8)
    # Cool gray smoke patch (low warm fraction) at [100:180, 200:260]
    frame40_cond[200:260, 100:180] = (120, 120, 120)
    # Warm flame patch below horizon at [280:360, 210:290]
    frame40_cond[210:290, 280:360] = (20, 160, 250)

    mock_dsnt40 = _MockDSNT40()
    eng40 = _L4Eng40(
        cfg=_L4Cfg40(
            enable_horizon_ceiling_filter=True,
            enable_smoke_core_veto=True,
            enable_static_filter=False,
            enable_pfire_footprint_clamp=True,
            enable_parallel_pfire_branch=False,
            smoke_veto_max_conf=0.85,
            min_hits=2,
        ),
        dsnt_estimator=mock_dsnt40,
        default_K=K40,
        default_height_m=2.5,
        default_n_cam=n40,
    )
    d_horiz40 = _Det40(box_xyxy=[290.0, 20.0, 350.0, 80.0], conf=0.90, kx=320.0, ky=60.0)
    d_smoke40 = _Det40(box_xyxy=[100.0, 200.0, 180.0, 260.0], conf=0.60, kx=140.0, ky=255.0)
    d_valid40 = _Det40(box_xyxy=[280.0, 210.0, 360.0, 290.0], conf=0.80, kx=320.0, ky=285.0)

    cond40 = eng40.condition_detections(
        [d_horiz40, d_smoke40, d_valid40], frame_bgr=frame40_cond, image_size=(W40, H40)
    )
    cond_ok40 = (
        len(cond40) == 1
        and eng40.smoke_core_vetoed_total == 1
        and mock_dsnt40.calls == 1
        and cond40[0].cov_2d_px is not None
        and cond40[0].dsnt_ood_bias_xy is not None
    )
    outs40_pre = eng40.step(
        cond40, frame_bgr=frame40_cond, image_size=(W40, H40), preconditioned=True
    )
    no_dup_ok40 = (
        mock_dsnt40.calls == 1
        and len(outs40_pre) == 1
        and outs40_pre[0].detection is not None
        and outs40_pre[0].detection.cov_2d_px is not None
    )
    # Backward compatibility: preconditioned=False invokes condition_detections (veto + DSNT once)
    outs40_raw = eng40.step(
        [d_horiz40, d_smoke40, d_valid40], frame_bgr=frame40_cond, image_size=(W40, H40), preconditioned=False
    )
    compat_ok40 = (
        mock_dsnt40.calls == 2
        and eng40.smoke_core_vetoed_total == 2
        and len(outs40_raw) == 1
        and outs40_raw[0].state == _TS40.CONFIRMED
    )
    check(
        cond_ok40 and no_dup_ok40 and compat_ok40,
        f"condition_detections + preconditioned zero-dup DSNT (calls={mock_dsnt40.calls}, "
        f"vetoed={eng40.smoke_core_vetoed_total}, confirmed={outs40_raw[0].state.value})",
    )

    # 40.2: DynamicHbgUpdater post-fire grace window, 3x3 LBP & negative-check throttle
    yy40, xx40 = np.meshgrid(np.arange(H40), np.arange(W40), indexing="ij")
    bg40 = np.zeros((H40, W40, 3), dtype=np.uint8)
    tile40 = ((xx40 // 32 + yy40 // 32) % 2 == 0).astype(np.int16) * 20
    grad40 = (115 + (yy40 * 30) // H40 + tile40).clip(0, 255).astype(np.uint8)
    bg40[..., 0] = np.clip(grad40.astype(np.int16) - 8, 0, 255).astype(np.uint8)
    bg40[..., 1] = grad40
    bg40[..., 2] = np.clip(grad40.astype(np.int16) + 6, 0, 255).astype(np.uint8)

    obj40 = bg40.copy()
    obj40[180:310, 250:390] = (38, 42, 48)
    obj40[180:205, 255:385] = (185, 190, 195)

    glow40 = bg40.copy()
    glow40[95:180, 290:350] = (20, 160, 250)
    sub_g40 = glow40[185:330, 240:400].astype(np.float32)
    sub_g40 = np.clip(sub_g40 * 1.18 + np.array([4.0, 16.0, 32.0], dtype=np.float32), 0, 255)
    glow40[185:330, 240:400] = sub_g40.astype(np.uint8)

    newobj_fire40 = obj40.copy()
    newobj_fire40[95:178, 290:350] = (20, 160, 250)

    def _mk_prior40(elev: float, tag: str) -> _Prior40:
        return _Prior40(
            elevation_map_m=np.full((H40, W40), float(elev), dtype=np.float32),
            depth_map_m=np.full((H40, W40), 2.2, dtype=np.float32),
            fit_scale_a=1.0,
            fit_shift_b=0.0,
            floor_inlier_ratio=0.85,
            floor_rel_mae=0.015,
            backend_name=tag,
            camera_height_m=2.0,
        )

    prior_ref40 = _mk_prior40(0.70, "refreshed_40")
    det_ub40 = _Det40(box_xyxy=[285.0, 95.0, 355.0, 185.0], conf=0.88, kx=320.0, ky=180.0)

    # (a) Grace window after fire detection AND after has_active_track=True
    grace_cfg40 = _DynCfg40(
        settle_frames=3, idle_cooldown_frames=10, idle_grace_frames_after_fire=6
    )
    up_grace_fire = _DynUp40(bg40, lambda im, fm: prior_ref40, cfg=grace_cfg40)
    det_low40 = _Det40(box_xyxy=[285.0, 95.0, 355.0, 185.0], conf=0.10, kx=320.0, ky=180.0)
    _ = up_grace_fire.check_and_refresh_on_fire(bg40, [det_low40])
    in_grace_fire = [
        up_grace_fire.observe_idle_frame(obj40, has_active_track=False) for _ in range(6)
    ]
    post_grace_fire = [
        up_grace_fire.observe_idle_frame(obj40, has_active_track=False) for _ in range(4)
    ]
    grace_fire_hits = [i for i, r in enumerate(post_grace_fire) if r is not None]

    up_grace_trk = _DynUp40(bg40, lambda im, fm: prior_ref40, cfg=grace_cfg40)
    _ = up_grace_trk.observe_idle_frame(obj40, has_active_track=False)
    _ = up_grace_trk.observe_idle_frame(obj40, has_active_track=False)
    _ = up_grace_trk.observe_idle_frame(obj40, has_active_track=True)
    in_grace_trk = [
        up_grace_trk.observe_idle_frame(obj40, has_active_track=False) for _ in range(6)
    ]
    post_grace_trk = [
        up_grace_trk.observe_idle_frame(obj40, has_active_track=False) for _ in range(4)
    ]
    grace_trk_hits = [i for i, r in enumerate(post_grace_trk) if r is not None]
    check(
        all(r is None for r in in_grace_fire)
        and grace_fire_hits == [3]
        and all(r is None for r in in_grace_trk)
        and grace_trk_hits == [3],
        f"DynamicHbgUpdater post-fire grace suppresses Trigger-1 then resumes "
        f"(fire_hits={grace_fire_hits}, track_hits={grace_trk_hits})",
    )

    # (b) _masked_lbp_similarity: glow >= 0.60, new object < 0.60, flat patch == 1.0
    mask_lbp40 = np.ones((145, 160), dtype=bool)
    bg_strip_g40 = _cv40.cvtColor(bg40[185:330, 240:400], _cv40.COLOR_BGR2GRAY).astype(np.float32)
    glow_strip_g40 = _cv40.cvtColor(glow40[185:330, 240:400], _cv40.COLOR_BGR2GRAY).astype(np.float32)
    obj_strip_g40 = _cv40.cvtColor(obj40[185:330, 240:400], _cv40.COLOR_BGR2GRAY).astype(np.float32)
    lbp_glow40 = _lbp40(glow_strip_g40, bg_strip_g40, mask_lbp40)
    lbp_obj40 = _lbp40(obj_strip_g40, bg_strip_g40, mask_lbp40)
    lbp_flat40 = _lbp40(
        np.full((60, 60), 180.0, dtype=np.float32),
        np.full((60, 60), 120.0, dtype=np.float32),
        np.ones((60, 60), dtype=bool),
    )
    check(
        lbp_glow40 >= 0.60 and lbp_obj40 < 0.60 and lbp_flat40 == 1.0,
        f"_masked_lbp_similarity separates glow/object/flat "
        f"(glow={lbp_glow40:.3f}, obj={lbp_obj40:.3f}, flat={lbp_flat40:.3f})",
    )

    # (c) underbase_recheck_interval throttle + sudden Blue sig invalidation + moved fire + direct unthrottled
    up_thr40 = _DynUp40(
        bg40,
        lambda im, fm: prior_ref40,
        cfg=_DynCfg40(underbase_recheck_interval=5, underbase_recheck_radius_px=24.0, fire_cooldown_frames=30),
    )
    for _ in range(15):
        assert up_thr40.check_and_refresh_on_fire(glow40, [det_ub40]) is None
    stat_checks40 = up_thr40.stats["fire_checks"]  # frames 1, 6, 11 -> 3

    # Direct evaluate_underbase remains unthrottled even inside throttle window
    d_res1 = up_thr40.evaluate_underbase(glow40, det_ub40.box_xyxy, det_ub40.kx, det_ub40.ky)
    d_res2 = up_thr40.evaluate_underbase(glow40, det_ub40.box_xyxy, det_ub40.kx, det_ub40.ky)

    # Moved fire > 24 px re-checks immediately (frame 16; last check was frame 11 -> wait, advance 1 frame first)
    assert up_thr40.check_and_refresh_on_fire(glow40, [det_ub40]) is None  # frame 16 checks -> 4
    checks_at16 = up_thr40.stats["fire_checks"]
    det_moved40 = _Det40(box_xyxy=[315.0, 95.0, 385.0, 185.0], conf=0.88, kx=350.0, ky=180.0)
    assert up_thr40.check_and_refresh_on_fire(glow40, [det_moved40]) is None  # frame 17, 30px away -> 5
    checks_moved40 = up_thr40.stats["fire_checks"]

    # Sudden under-base change (new object, Blue sig shift >= 10) invalidates throttle immediately at (320, 180)
    r_sig_inv40 = up_thr40.check_and_refresh_on_fire(newobj_fire40, [det_ub40])  # frame 18 -> 6 + trigger
    checks_sig40 = up_thr40.stats["fire_checks"]
    check(
        stat_checks40 == 3
        and checks_at16 == 4
        and checks_moved40 == 5
        and checks_sig40 == 6
        and r_sig_inv40 is prior_ref40
        and d_res1.reason == "mapped_structure_match"
        and d_res2.reason == "mapped_structure_match",
        f"underbase throttle works (stat={stat_checks40}/15, moved={checks_moved40}, "
        f"sig_inv_trig={r_sig_inv40 is prior_ref40}, direct_unthrottled=True)",
    )

    # 40.3: Layer-2 -> Layer-1 perspective scale map & MaxPool/Itti Tier-0
    cfg_t0_def = _A1Cfg40()
    cfg_t0_q4 = _A1Cfg40.edge_q4()
    check(
        (not cfg_t0_def.enable_perspective_tier0) and cfg_t0_q4.enable_perspective_tier0,
        "edge_q4() enables enable_perspective_tier0 while default keeps False",
    )

    cam_1080 = _Cam40.from_fov(width=1920, height=1080, hfov_deg=70.0, height_m=2.8, pitch_deg=12.0)
    gate_p40 = _Gate40(cfg_t0_q4, camera=cam_1080)
    bg_1080 = np.full((1080, 1920, 3), (45, 50, 55), dtype=np.uint8)
    # Prime frame 1
    _ = gate_p40.check(bg_1080, has_active_track=False)
    # Tiny distant 10x10 px warm flame below horizon at (955..965, 420..430)
    tiny_fire_1080 = bg_1080.copy()
    tiny_fire_1080[420:430, 955:965] = (15, 165, 252)
    scan_tf, rsn_tf = gate_p40.check(tiny_fire_1080, has_active_track=False)
    roi_tf = gate_p40.find_warm_hotspot_roi((1920, 1080))
    roi_side_tf = (roi_tf[2] - roi_tf[0]) if roi_tf is not None else -1
    roi_excl_tf = gate_p40.find_warm_hotspot_roi((1920, 1080), excluded_boxes=[(935, 400, 985, 450)])

    # Neutral white 10x10 px patch without warm collar must be suppressed
    gate_p40_w = _Gate40(cfg_t0_q4, camera=cam_1080)
    _ = gate_p40_w.check(bg_1080, has_active_track=False)
    white_1080 = bg_1080.copy()
    white_1080[420:430, 955:965] = (250, 250, 250)
    scan_w, rsn_w = gate_p40_w.check(white_1080, has_active_track=False)
    sal_w_none = gate_p40_w.last_sal_map is None

    # Graceful camera=None fallback
    gate_nocam40 = _Gate40(cfg_t0_q4, camera=None)
    _ = gate_nocam40.check(bg_1080, has_active_track=False)
    scan_nc, rsn_nc = gate_nocam40.check(tiny_fire_1080, has_active_track=False)
    roi_nc = gate_nocam40.find_warm_hotspot_roi((1920, 1080))
    roi_side_nc = (roi_nc[2] - roi_nc[0]) if roi_nc is not None else -1

    check(
        scan_tf
        and rsn_tf == "warm_cue"
        and gate_p40.last_sal_map is not None
        and gate_p40.last_sal_map.dtype == np.float32
        and roi_tf is not None
        and 384 <= roi_side_tf <= 512
        and roi_excl_tf is None
        and (not scan_w)
        and rsn_w == "skip_idle"
        and sal_w_none
        and scan_nc
        and rsn_nc == "warm_cue"
        and roi_nc is not None
        and roi_side_nc == 425,
        f"Perspective Tier-0 detects 10x10 warm flame ({rsn_tf}, roi={roi_side_tf}px), "
        f"suppresses white ({rsn_w}), respects excluded_boxes, falls back camera=None ({roi_side_nc}px)",
    )

    # 40.4: Track-ROI 2D velocity EMA & No-Static-BG optical-flow gate
    # (a) _FireTrack.vx/vy clamped EMA update + miss decay & snap-to-zero
    vel_cfg40 = _L4Cfg40(
        vel_2d_ema_alpha=0.5,
        vel_2d_miss_decay=0.5,
        vel_2d_max_diag_ratio=0.35,
        vel_2d_max_px_per_frame=20.0,
        enable_static_filter=False,
        enable_parallel_pfire_branch=False,
    )
    d_v0 = _Det40(box_xyxy=[100.0, 100.0, 160.0, 160.0], conf=0.80, kx=130.0, ky=155.0)
    trk_v40 = _Trk40(1, d_v0, frame_idx=1, cfg=vel_cfg40, localizer=None)
    # Huge jump (+100px in x) must be clamped to v_cap = 20 px/frame; EMA alpha=0.5 -> vx=10.0
    d_v1 = _Det40(box_xyxy=[200.0, 100.0, 260.0, 160.0], conf=0.80, kx=230.0, ky=155.0)
    trk_v40.update(
        d_v1, 2, None, None, None, None, None, None, None, is_first=False, has_static_bg=True
    )
    vx_after_clamp, vy_after_clamp = trk_v40.vx, trk_v40.vy
    # Miss decay: 10.0 -> 5.0 -> 2.5 -> 1.25 -> 0.625 -> 0.3125 (v^2 < 0.25 -> snaps to 0.0)
    for _ in range(5):
        trk_v40.mark_missed(has_static_bg=True)
    vx_snapped, vy_snapped = trk_v40.vx, trk_v40.vy
    check(
        abs(vx_after_clamp - 10.0) < 1e-6
        and abs(vy_after_clamp) < 1e-6
        and vx_snapped == 0.0
        and vy_snapped == 0.0,
        f"_FireTrack 2D velocity EMA clamps ({vx_after_clamp:.2f}, {vy_after_clamp:.2f}) & snaps to zero on misses",
    )

    # (b) has_static_bg=True keeps _prev_frame_bgr is None & 2-hit confirmation intact
    n40_bg = _fn40(25.0, 0.0)
    eng_sbg40 = _L4Eng40(
        cfg=_L4Cfg40(min_hits=2, enable_static_filter=False, enable_parallel_pfire_branch=False),
        default_K=K40,
        default_height_m=2.5,
        default_n_cam=n40_bg,
    )
    d_sbg = _Det40(box_xyxy=[200.0, 200.0, 260.0, 280.0], conf=0.80, kx=230.0, ky=275.0)
    _ = eng_sbg40.step([d_sbg], frame_bgr=bg40, has_static_bg=True)
    o_sbg2 = eng_sbg40.step([d_sbg], frame_bgr=bg40, has_static_bg=True)
    check(
        eng_sbg40._prev_frame_bgr is None
        and len(o_sbg2) == 1
        and o_sbg2[0].state == _TS40.CONFIRMED,
        "has_static_bg=True keeps _prev_frame_bgr=None & 2-hit confirmation intact",
    )

    # (c) has_static_bg=False: transient burst blocked, candidate_max_miss=1 prunes sparse burst,
    #     upward-convection flame confirms after 5 hits, downward distractor stays REJECTED_STATIC
    rng40 = np.random.default_rng(4040)
    bg_tex40 = np.clip(
        70 + rng40.normal(0.0, 12.0, size=(H40, W40)), 20, 130
    ).astype(np.uint8)
    bg_tex40_bgr = np.repeat(bg_tex40[..., None], 3, axis=2)

    def _make_flow_frame40(step_idx: int, dy_per_frame: int) -> np.ndarray:
        fr = bg_tex40_bgr.copy()
        patch_h, patch_w = 72, 48
        yy_p, xx_p = np.meshgrid(np.arange(patch_h), np.arange(patch_w), indexing="ij")
        # Multi-band high-contrast warm texture shifted vertically by dy_per_frame each step
        y_src = (yy_p - step_idx * dy_per_frame).astype(np.float32)
        wave = 0.5 + 0.5 * np.sin(2.0 * np.pi * y_src / 18.0)
        flick = 0.90 + 0.10 * (step_idx % 2)
        patch = np.zeros((patch_h, patch_w, 3), dtype=np.uint8)
        patch[..., 0] = np.clip((15.0 + 30.0 * wave) * flick, 0, 255).astype(np.uint8)
        patch[..., 1] = np.clip((60.0 + 145.0 * wave) * flick, 0, 255).astype(np.uint8)
        patch[..., 2] = np.clip((120.0 + 130.0 * wave) * flick, 0, 255).astype(np.uint8)
        fr[204 : 204 + patch_h, 206 : 206 + patch_w] = patch
        return fr

    no_bg_cfg40 = _L4Cfg40(
        min_hits=2,
        no_bg_min_hits=5,
        no_bg_confirm_window=8,
        no_bg_candidate_max_miss=1,
        no_bg_reject_fail_streak=6,
        enable_static_filter=True,
        enable_parallel_pfire_branch=False,
    )
    # (i) Transient 3-hit burst does NOT confirm; 2 consecutive misses prune candidate (max_miss=1)
    eng_nb_burst = _L4Eng40(cfg=no_bg_cfg40, default_K=K40, default_height_m=2.5, default_n_cam=n40_bg)
    burst_outs = [
        eng_nb_burst.step([d_sbg], frame_bgr=_make_flow_frame40(i, -4), has_static_bg=False)
        for i in range(3)
    ]
    burst_unconfirmed = all(o[0].state == _TS40.CANDIDATE and not o[0].alert for o in burst_outs)
    _ = eng_nb_burst.step([], frame_bgr=bg_tex40_bgr, has_static_bg=False)
    alive_after_1_miss = len(eng_nb_burst.tracks) == 1
    _ = eng_nb_burst.step([], frame_bgr=bg_tex40_bgr, has_static_bg=False)
    pruned_after_2_miss = len(eng_nb_burst.tracks) == 0

    # (ii) Upward-convection flickering patch confirms after 5 hits
    eng_nb_up = _L4Eng40(cfg=no_bg_cfg40, default_K=K40, default_height_m=2.5, default_n_cam=n40_bg)
    up_states = []
    for i in range(5):
        outs_i = eng_nb_up.step([d_sbg], frame_bgr=_make_flow_frame40(i, -4), has_static_bg=False)
        up_states.append(outs_i[0].state)
    up_ok40 = all(s == _TS40.CANDIDATE for s in up_states[:4]) and up_states[4] == _TS40.CONFIRMED

    # (iii) Downward-moving rigid distractor rejects after no_bg_reject_fail_streak=6 and stays rejected
    eng_nb_dn = _L4Eng40(cfg=no_bg_cfg40, default_K=K40, default_height_m=2.5, default_n_cam=n40_bg)
    dn_states = []
    for i in range(13):
        outs_i = eng_nb_dn.step([d_sbg], frame_bgr=_make_flow_frame40(i, +4), has_static_bg=False)
        dn_states.append(outs_i[0].state)
    dn_trk40 = eng_nb_dn.tracks[0]
    dn_rejected_ok = (
        dn_states[9] == _TS40.REJECTED_STATIC
        and all(s == _TS40.REJECTED_STATIC for s in dn_states[9:])
        and dn_trk40._no_bg_fail_streak >= 6
        and dn_trk40.flicker.excess_flicker_mad >= no_bg_cfg40.static_rescue_mad_thr
    )
    check(
        burst_unconfirmed and alive_after_1_miss and pruned_after_2_miss and up_ok40 and dn_rejected_ok,
        f"no_static_bg gate: burst_unconf={burst_unconfirmed}, prune=({alive_after_1_miss}->{pruned_after_2_miss}), "
        f"up_confirm={up_ok40}, dn_stays_rejected={dn_rejected_ok} (mad={dn_trk40.flicker.excess_flicker_mad:.2f})",
    )
except Exception as e:
    check(False, f"Test 40 Phase A that bai: {e}")


print("\n" + "=" * 60)
print(f"  PASSED {PASSED} assertions")
print("  [OK] localizer_3d + intrinsics + hop dong metric/relative")
print()
print("  Tiep theo:")
print("    - Do hieu nang:      python benchmark.py --num 20")
print("    - Kiem chung calib:  python verify_calibration.py")
print("    - Chay pipeline:     python pipeline.py --image <anh> --keypoints x,y")
print("    - Test voi camera:   python pipeline.py --source 0 --display")
print("=" * 60)