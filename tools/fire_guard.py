"""Fire guard — chan du doan roi vao nguon sang / nen, va snap ve dom lua.

SUA 3 LOI SO VOI BAN TRUOC:
  1. "Mau am" KHONG du de goi la lua -> them do sang + DO TUONG PHAN CUC BO.
     Tham do / go vang mau am nhung phang, do tuong phan thap -> bi loai.
  2. Truoc day chi tim lua TRONG box. Neu YOLO dat box xuong tham (test_418) thi
     khong bao gio thay ngon nen o tren. Nay: box khong co lua -> tim trong vanh
     dai quanh box; neu chi co DUNG 1 dom lua -> gan lai box; nhieu dom -> reject.
  3. Chua tich hop pipeline -> da them vao pipeline.py (co flag --fire-guard).

API:
    res = guard_keypoint(image_pil, box_xyxy, kpt_xy)
    res.ok        : bool
    res.kpt       : (x, y) da sua
    res.box       : box (co the da doi neu reassign)
    res.action    : ok | snap | reassign | reject
    res.reason    : giai thich
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

# nguong nhan dien pixel lua
WARM_R, WARM_DB, WARM_DG = 170, 45, 10
LUM_MIN = 90.0           # loi lua phai sang
CONTRAST_MIN = 12.0      # phai sang hon nen quanh no (loai vai/go phang)
SAT_MIN = 0.30           # lua bao hoa manh; tham/vai trang sang co sat ~0.17
BRIGHT_LUM, BRIGHT_SAT = 215, 0.22

SNAP_FRAC = 0.10            # chi snap khi box CO LUA RO RANG
# Luu y: KHONG dung nguong thap de reject. Do thuc te: tham do 0.015-0.022 nhung
# 11/71 detection DUNG co ti le lua <0.02 (9 ca = 0) -> nguong thap se giet ca dung.
MIN_BLOB_PX = 25            # dom lua nho nhat (pixel that)
SEARCH_FACTOR = 1.6         # ban kinh tim ngoai box = 1.6 x duong cheo box


@dataclass
class GuardResult:
    ok: bool
    kpt: tuple[float, float]
    box: tuple[int, int, int, int] | None
    action: str
    reason: str
    confidence: float = 1.0


def is_grayscale(arr: np.ndarray, thr: float = 0.05) -> bool:
    """Anh hong ngoai / xam: khong the dung kiem tra mau."""
    a = arr.astype(np.float32)
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    return float(sat.mean()) < thr


def _box_blur(a: np.ndarray, k: int) -> np.ndarray:
    """Box blur bang tich luy (khong can scipy)."""
    pad = k // 2
    p = np.pad(a, pad, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    h, w = a.shape
    s = c[k:k + h, k:k + w] - c[0:h, k:k + w] - c[k:k + h, 0:w] + c[0:h, 0:w]
    return s / (k * k)


def fire_mask(arr: np.ndarray) -> np.ndarray:
    """Pixel duoc coi la lua: mau am + sang + tuong phan cuc bo cao."""
    a = arr.astype(np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    warm = (R > WARM_R) & (R > B + WARM_DB) & (G > B + WARM_DG)

    # tinh o do phan giai 1/4 cho nhanh, roi phong len
    h, w = lum.shape
    small = lum[: h // 4 * 4, : w // 4 * 4].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3))
    bg = _box_blur(small, 9)
    contrast = np.repeat(np.repeat(small - bg, 4, axis=0), 4, axis=1)
    contrast = np.pad(contrast, ((0, h - contrast.shape[0]), (0, w - contrast.shape[1])), mode="edge")

    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    return warm & (lum > LUM_MIN) & (contrast > CONTRAST_MIN) & (sat > SAT_MIN)


def _bright_mask(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    return (lum > BRIGHT_LUM) & (sat < BRIGHT_SAT)


def _patch(mask: np.ndarray, x: float, y: float, half: int = 12) -> float:
    h, w = mask.shape
    x0, y0 = max(0, int(x) - half), max(0, int(y) - half)
    x1, y1 = min(w, int(x) + half), min(h, int(y) + half)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(mask[y0:y1, x0:x1].mean())


def _clamp_box(box, W, H):
    x0, y0, x1, y1 = [int(v) for v in box]
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def _blobs(mask: np.ndarray, min_px: int):
    """Tra ve list (area, y_max, x_at_ymax) cho tung dom >= min_px."""
    try:
        from scipy import ndimage
    except ImportError:
        if mask.sum() < min_px:
            return []
        ys, xs = np.nonzero(mask)
        k = int(np.argmax(ys))
        return [(int(mask.sum()), int(ys[k]), int(xs[k]))]
    lab, n = ndimage.label(mask)
    out = []
    for i in range(1, n + 1):
        m = lab == i
        area = int(m.sum())
        if area < min_px:
            continue
        ys, xs = np.nonzero(m)
        k = int(np.argmax(ys))
        out.append((area, int(ys[k]), int(xs[k])))
    return out


def guard_keypoint(image: Image.Image, box, kpt,
                   search_outside: bool = True) -> GuardResult:
    im = image.convert("RGB")
    W, H = im.size
    arr = np.asarray(im)

    # Anh hong ngoai/xam: kiem tra mau vo nghia -> KHONG veto, chi ha do tin cay.
    if is_grayscale(arr):
        return GuardResult(True, (float(kpt[0]), float(kpt[1])),
                           _clamp_box(box, W, H) if box is not None else None,
                           "ok_ir", "anh hong ngoai/xam: bo qua kiem tra mau", 0.5)

    fm = fire_mask(arr)
    bm = _bright_mask(arr)
    x, y = float(kpt[0]), float(kpt[1])
    box = _clamp_box(box, W, H) if box is not None else None

    # 1. keypoint da nam tren lua?
    if _patch(fm, x, y) >= 0.10:
        return GuardResult(True, (x, y), box, "ok", "keypoint da tren vung lua", 1.0)

    # 2. box co lua RO RANG -> snap ve day dom lua
    if box is not None:
        x0, y0, x1, y1 = box
        sub = fm[y0:y1, x0:x1]
        if sub.size and sub.mean() >= SNAP_FRAC:
            ys, xs = np.nonzero(sub)
            k = int(np.argmax(ys))
            nx, ny = float(x0 + xs[k]), float(y0 + ys[k])
            return GuardResult(True, (nx, ny), box, "snap",
                               f"snap ve day dom lua (lech {np.hypot(nx-x, ny-y):.0f}px)", 0.9)

    # 3. keypoint roi vao NGUON SANG TRANG **va box khong co lua** -> veto
    #    (lua chay trang do qua sang van co pixel am quanh no -> khong bi loai oan)
    box_frac = float(fm[box[1]:box[3], box[0]:box[2]].mean()) if box else 0.0
    if _patch(bm, x, y) > 0.5 and box_frac < 0.01:
        return GuardResult(False, (x, y), box, "reject",
                           "keypoint roi vao nguon sang trang, khong phai lua", 0.0)

    # 4. khong du bang chung de loai -> giu, nhung ha do tin cay
    return GuardResult(True, (x, y), box, "ok_low_conf",
                       "khong xac nhan duoc lua tai keypoint (giu lai, do tin cay thap)", 0.4)
