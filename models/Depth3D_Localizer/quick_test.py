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
        AdaptiveConformal3DController,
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

    aci20 = AdaptiveConformal3DController(
        np.linspace(0.5, 2.0, 100), target_alpha=0.05, gamma=0.05
    )
    q_init20 = aci20.current_q()
    for _ in range(10):
        last20 = aci20.step(10.0)
    check(
        last20["alpha_next"] < aci20.target_alpha
        and aci20.current_q() >= q_init20,
        f"Online ACI lowers alpha and widens q under persistent shift "
        f"(alpha_next={last20['alpha_next']:.4f}, q={q_init20:.3f}->{aci20.current_q():.3f})",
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

# --- Summary ---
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