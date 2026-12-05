import argparse
import math
import os
import sys

import cv2
import numpy as np

VERSION = "v1"

FACE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
PROFILE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_profileface.xml"
)
EYE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)


def _clahe(gray):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def detect_all(img, min_size=40):
    """返回所有候选框 [(x, y, w, h, weight)]，正脸权重最高。"""
    gray = _clahe(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    h_img, w_img = gray.shape[:2]
    cands = []
    for (x, y, w, h) in FACE.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=4, minSize=(min_size, min_size)
    ):
        cands.append((int(x), int(y), int(w), int(h), 1.0))
    for (x, y, w, h) in PROFILE.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=4, minSize=(min_size, min_size)
    ):
        cands.append((int(x), int(y), int(w), int(h), 0.65))
    flipped = cv2.flip(gray, 1)
    for (x, y, w, h) in PROFILE.detectMultiScale(
        flipped, scaleFactor=1.05, minNeighbors=4, minSize=(min_size, min_size)
    ):
        cands.append((w_img - x - w, int(y), int(w), int(h), 0.6))
    return cands


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (aw * ah + bw * bh - inter + 1e-6)


def pick_target(cands, anchor):
    """从候选框里选与 anchor 最匹配的一个。anchor 为 None 时选最大的正脸。"""
    if not cands:
        return None
    if anchor is None:
        return max(cands, key=lambda c: c[4] * c[2] * c[3])[:4]

    ax, ay, aw, ah = anchor
    acx, acy = ax + aw / 2, ay + ah / 2
    adiag = math.hypot(aw, ah) + 1e-6
    aarea = aw * ah

    best, best_score = None, 0.0
    for (x, y, w, h, weight) in cands:
        area = w * h
        # 硬约束：尺寸相对 anchor 突变 4 倍以上，几乎不可能是同一张脸
        if area > aarea * 4 or area < aarea / 4:
            continue

        i = iou((x, y, w, h), anchor)
        cx, cy = x + w / 2, y + h / 2
        dist = math.hypot(cx - acx, cy - acy) / adiag

        if i < 0.05:
            # 完全不相交：只在中心非常近时接受
            if dist > 1.2:
                continue
            score = weight * 0.5 - dist * 0.3
        else:
            size_ratio = min(area, aarea) / max(area, aarea)
            score = i * 0.6 + size_ratio * 0.3 + weight * 0.1 - dist * 0.1

        if score > best_score:
            best_score = score
            best = (x, y, w, h)

    return best if best_score >= 0.15 else None


def detect_eyes(gray, bbox):
    x, y, w, h = bbox
    x, y = max(0, x), max(0, y)
    roi = gray[y:y + h, x:x + w]
    if roi.size == 0:
        return []
    eyes = []
    for (ex, ey, ew, eh) in EYE.detectMultiScale(roi, 1.1, 3)[:2]:
        eyes.append((x + ex + ew // 2, y + ey + eh // 2))
    return eyes


def track_bbox(prev_gray, cur_gray, bbox):
    """LK 光流：跟踪上一帧 bbox 内的特征点，返回平移后的 bbox。"""
    x, y, w, h = [int(v) for v in bbox]
    x, y = max(0, x), max(0, y)
    roi = prev_gray[y:y + h, x:x + w]
    if roi.size == 0:
        return None
    pts = cv2.goodFeaturesToTrack(
        roi, maxCorners=60, qualityLevel=0.005, minDistance=4
    )
    if pts is None or len(pts) < 4:
        return None
    pts = pts + np.array([[x, y]], dtype=np.float32)
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, cur_gray, pts, None,
        winSize=(21, 21), maxLevel=2,
    )
    if next_pts is None or status is None:
        return None
    pts2 = pts.reshape(-1, 2)
    nxt2 = next_pts.reshape(-1, 2)
    mask = status.reshape(-1) == 1
    good_old = pts2[mask]
    good_new = nxt2[mask]
    if len(good_old) < 4:
        return None
    dx = float(np.median(good_new[:, 0] - good_old[:, 0]))
    dy = float(np.median(good_new[:, 1] - good_old[:, 1]))
    return (int(bbox[0] + dx), int(bbox[1] + dy), w, h)


def color_transfer(src, tgt):
    s = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    t = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB).astype(np.float32)
    for i in range(3):
        sm, ss = s[:, :, i].mean(), s[:, :, i].std() + 1e-6
        tm, ts = t[:, :, i].mean(), t[:, :, i].std() + 1e-6
        s[:, :, i] = (s[:, :, i] - sm) * (ts / ss) + tm
    return cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def build_mask(w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2),
                (int(w * 0.45), int(h * 0.48)), 0, 0, 360, 255, -1)
    m = cv2.GaussianBlur(m, (31, 31), 0).astype(np.float32) / 255.0
    return m[:, :, None]


def warp_source(src_face, src_eyes_rel, tgt_bbox, tgt_eyes_abs):
    x, y, w, h = tgt_bbox
    if len(src_eyes_rel) >= 2 and len(tgt_eyes_abs) >= 2:
        s1, s2 = src_eyes_rel[0], src_eyes_rel[1]
        t1 = (tgt_eyes_abs[0][0] - x, tgt_eyes_abs[0][1] - y)
        t2 = (tgt_eyes_abs[1][0] - x, tgt_eyes_abs[1][1] - y)
        src_c = ((s1[0] + s2[0]) / 2, (s1[1] + s2[1]) / 2)
        tgt_c = ((t1[0] + t2[0]) / 2, (t1[1] + t2[1]) / 2)
        sa = math.atan2(s2[1] - s1[1], s2[0] - s1[0])
        ta = math.atan2(t2[1] - t1[1], t2[0] - t1[0])
        sd = math.hypot(s2[0] - s1[0], s2[1] - s1[1]) + 1e-6
        td = math.hypot(t2[0] - t1[0], t2[1] - t1[1])
        scale = td / sd
        ang = math.degrees(ta - sa)
        M = cv2.getRotationMatrix2D(src_c, ang, scale)
        M[0, 2] += tgt_c[0] - src_c[0]
        M[1, 2] += tgt_c[1] - src_c[1]
        return cv2.warpAffine(
            src_face, M, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
    return cv2.resize(src_face, (w, h), interpolation=cv2.INTER_LINEAR)


def clip_bbox(bbox, W, H):
    x, y, w, h = [int(v) for v in bbox]
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))
    return (x, y, w, h)


def main():
    print(f"[Everyface] script version = {VERSION}", flush=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    src_img = cv2.imread(args.source)
    if src_img is None:
        sys.exit(f"❌ 无法读取源图: {args.source}")

    print(f"[Everyface] 源图尺寸 = {src_img.shape[1]}x{src_img.shape[0]}", flush=True)
    src_cands = detect_all(src_img)
    src_bbox = pick_target(src_cands, None)
    src_gray = cv2.cvtColor(src_img, cv2.COLOR_BGR2GRAY)
    src_eyes = detect_eyes(src_gray, src_bbox) if src_bbox else []

    if src_bbox is None:
        h, w = src_img.shape[:2]
        side = min(w, h)
        src_bbox = ((w - side) // 2, (h - side) // 2, side, side)
        src_eyes = []
        print("⚠️ 源图未检测到人脸，回退到整图居中正方形", flush=True)
    else:
        print(f"✅ 源图人脸 bbox={src_bbox} 眼睛数={len(src_eyes)}", flush=True)

    sx, sy, sw, sh = src_bbox
    src_face = src_img[sy:sy + sh, sx:sx + sw].copy()
    src_eyes_rel = [(ex - sx, ey - sy) for (ex, ey) in src_eyes]

    cap = cv2.VideoCapture(args.target)
    if not cap.isOpened():
        sys.exit("❌ 无法打开目标视频")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    print(f"[Everyface] 视频: {W}x{H} @ {fps:.1f}fps, 共 {total} 帧", flush=True)

    writer = cv2.VideoWriter(
        args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
    )

    detect_hits = 0
    track_hits = 0
    hold_hits = 0
    missed = 0
    resets = 0

    anchor = None
    prev_gray = None
    miss_streak = 0
    MAX_MISS = 20
    idx = 0

    ALPHA_DET = 0.6
    BETA_TRK = 0.75

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cands = detect_all(frame)
        det = pick_target(cands, anchor)

        smooth_bbox = None

        if det is not None:
            detect_hits += 1
            miss_streak = 0
            if anchor is None:
                anchor = det
                smooth_bbox = det
            else:
                ax, ay, aw, ah = anchor
                dx, dy, dw, dh = det
                smooth_bbox = (
                    int(ax + ALPHA_DET * (dx - ax)),
                    int(ay + ALPHA_DET * (dy - ay)),
                    int(aw + ALPHA_DET * (dw - aw)),
                    int(ah + ALPHA_DET * (dh - ah)),
                )
                anchor = smooth_bbox
        elif anchor is not None and prev_gray is not None:
            pred = track_bbox(prev_gray, cur_gray, anchor)
            if pred is not None:
                track_hits += 1
                px, py, pw, ph = clip_bbox(pred, W, H)
                ax, ay, aw, ah = anchor
                smooth_bbox = (
                    int(ax + BETA_TRK * (px - ax)),
                    int(ay + BETA_TRK * (py - ay)),
                    int(aw + BETA_TRK * (pw - aw)),
                    int(ah + BETA_TRK * (ph - ah)),
                )
                anchor = smooth_bbox
            else:
                hold_hits += 1
                miss_streak += 1
                smooth_bbox = clip_bbox(anchor, W, H)
        else:
            missed += 1
            miss_streak += 1

        if miss_streak > MAX_MISS:
            anchor = None
            smooth_bbox = None
            resets += 1

        if smooth_bbox is not None:
            x, y, w, h = smooth_bbox
            if w >= 20 and h >= 20:
                roi = frame[y:y + h, x:x + w]
                if roi.size > 0:
                    tgt_eyes = detect_eyes(cur_gray, smooth_bbox)
                    warped = warp_source(src_face, src_eyes_rel, smooth_bbox, tgt_eyes)
                    warped = color_transfer(warped, roi)
                    mask = build_mask(w, h)
                    blended = (
                        warped.astype(np.float32) * mask
                        + roi.astype(np.float32) * (1 - mask)
                    ).astype(np.uint8)
                    frame[y:y + h, x:x + w] = blended

        writer.write(frame)
        prev_gray = cur_gray
        idx += 1
        if idx % 10 == 0:
            print(
                f"进度 {idx}/{total} 检测={detect_hits} 跟踪={track_hits} "
                f"保持={hold_hits} 未命中={missed} 重置={resets}",
                flush=True,
            )

    cap.release()
    writer.release()
    print(f"[Everyface] 完成: {args.output}", flush=True)
    print(
        f"[Everyface] 统计: 检测={detect_hits} 跟踪={track_hits} "
        f"保持={hold_hits} 未命中={missed} 重置={resets} 总帧={idx}",
        flush=True,
    )


if __name__ == "__main__":
    main()
