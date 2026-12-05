import argparse
import math
import os
import sys

import cv2
import numpy as np

VERSION = "v4-optical-flow-tracking"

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


def _detect_one(gray, cascade, min_size):
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=3, minSize=min_size
    )
    if len(faces) == 0:
        return None
    return sorted(faces, key=lambda r: r[2] * r[3], reverse=True)[0]


def detect(img, min_size=40):
    """正面 → 侧面 → 翻转侧面，CLAIHE 增强，返回最大 bbox 与眼睛。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = _clahe(gray)

    rect = _detect_one(gray, FACE, (min_size, min_size))
    if rect is None:
        rect = _detect_one(gray, PROFILE, (min_size, min_size))
    if rect is None:
        flipped = cv2.flip(gray, 1)
        r = _detect_one(flipped, PROFILE, (min_size, min_size))
        if r is not None:
            x, y, w, h = r
            rect = (gray.shape[1] - x - w, y, w, h)

    if rect is None:
        return None, []

    x, y, w, h = rect
    eyes = []
    roi = gray[y:y + h, x:x + w]
    for (ex, ey, ew, eh) in EYE.detectMultiScale(roi, 1.1, 3)[:2]:
        eyes.append((x + ex + ew // 2, y + ey + eh // 2))
    return (x, y, w, h), eyes


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (aw * ah + bw * bh - inter + 1e-6)


def track_bbox(prev_gray, cur_gray, bbox):
    """LK 光流：跟踪上一帧 bbox 内的特征点，返回平移后的 bbox。"""
    x, y, w, h = [int(v) for v in bbox]
    x, y = max(0, x), max(0, y)
    roi = prev_gray[y:y + h, x:x + w]
    if roi.size == 0:
        return None
    pts = cv2.goodFeaturesToTrack(roi, maxCorners=40, qualityLevel=0.01,
                                  minDistance=5)
    if pts is None or len(pts) < 4:
        return None
    pts = pts + np.array([[x, y]], dtype=np.float32)
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, cur_gray, pts, None,
        winSize=(21, 21), maxLevel=2,
    )
    if next_pts is None:
        return None
    good_old = pts[status.flatten() == 1]
    good_new = next_pts[status.flatten() == 1]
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
    src_bbox, src_eyes = detect(src_img)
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
    missed = 0
    last_bbox = None
    prev_gray = None
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        bbox, eyes = detect(frame)
        used = "none"

        if bbox is not None:
            detect_hits += 1
            used = "detect"
        elif last_bbox is not None and prev_gray is not None:
            # 检测失败 → 光流跟踪上一帧 bbox
            pred = track_bbox(prev_gray, cur_gray, last_bbox)
            if pred is not None:
                bbox = clip_bbox(pred, W, H)
                eyes = []
                track_hits += 1
                used = "track"
            elif last_bbox is not None:
                # 光流也失败 → 直接用上一帧 bbox（最差兜底，保持连续）
                bbox = clip_bbox(last_bbox, W, H)
                eyes = []
                track_hits += 1
                used = "last"
        else:
            missed += 1

        if bbox is not None:
            x, y, w, h = bbox
            if w >= 20 and h >= 20:
                roi = frame[y:y + h, x:x + w]
                if roi.size > 0:
                    warped = warp_source(src_face, src_eyes_rel, bbox, eyes)
                    warped = color_transfer(warped, roi)
                    mask = build_mask(w, h)
                    blended = (
                        warped.astype(np.float32) * mask
                        + roi.astype(np.float32) * (1 - mask)
                    ).astype(np.uint8)
                    frame[y:y + h, x:x + w] = blended
            last_bbox = bbox

        writer.write(frame)
        prev_gray = cur_gray
        idx += 1
        if idx % 10 == 0:
            print(
                f"进度 {idx}/{total} 检测={detect_hits} 跟踪={track_hits} 未命中={missed}",
                flush=True,
            )

    cap.release()
    writer.release()
    print(f"[Everyface] 完成: {args.output}", flush=True)
    print(
        f"[Everyface] 统计: 检测命中={detect_hits} 跟踪补帧={track_hits} 完全未命中={missed} 总帧={idx}",
        flush=True,
    )
    if detect_hits + track_hits == 0:
        print("⚠️ 全片没有任何一帧成功换脸，请检查目标视频人脸是否清晰可见", flush=True)


if __name__ == "__main__":
    main()
