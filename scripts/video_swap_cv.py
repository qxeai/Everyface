import argparse
import math
import os
import sys

import cv2
import numpy as np

VERSION = "v3-fallback-2025"

FACE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
EYE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)


def detect(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = FACE.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None, []
    x, y, w, h = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)[0]
    eyes = []
    roi_gray = gray[y:y + h, x:x + w]
    for (ex, ey, ew, eh) in EYE.detectMultiScale(roi_gray, 1.1, 5)[:2]:
        eyes.append((x + ex + ew // 2, y + ey + eh // 2))
    return (x, y, w, h), eyes


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (aw * ah + bw * bh - inter + 1e-6)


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


def main():
    print(f"[Everyface] script version = {VERSION}", flush=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    if not os.path.exists(args.source):
        sys.exit(f"❌ 源文件不存在: {args.source}")
    if not os.path.exists(args.target):
        sys.exit(f"❌ 目标文件不存在: {args.target}")

    src_img = cv2.imread(args.source)
    if src_img is None:
        sys.exit(
            f"❌ 无法读取源图: {args.source}\n"
            "  如果上传的是 .svg 文件，cv2.imread 不支持，请先截图成 PNG 再上传。"
        )

    print(f"[Everyface] 源图尺寸 = {src_img.shape[1]}x{src_img.shape[0]}", flush=True)

    src_bbox, src_eyes = detect(src_img)
    if src_bbox is None:
        h, w = src_img.shape[:2]
        side = min(w, h)
        sx = (w - side) // 2
        sy = (h - side) // 2
        src_bbox = (sx, sy, side, side)
        src_eyes = []
        print("⚠️ 源图未检测到人脸，已回退到整图居中正方形", flush=True)
    else:
        print(
            f"✅ 源图检测到人脸 bbox={src_bbox}，眼睛数={len(src_eyes)}",
            flush=True,
        )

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

    hit_frames = 0
    last_bbox = None
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        bbox, eyes = detect(frame)
        if bbox is not None:
            hit_frames += 1
            if last_bbox is None or iou(bbox, last_bbox) >= 0.2:
                x, y, w, h = bbox
                roi = frame[y:y + h, x:x + w]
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
        idx += 1
        if idx % 10 == 0:
            print(f"进度 {idx}/{total} 帧，命中 {hit_frames} 帧", flush=True)

    cap.release()
    writer.release()
    print(f"[Everyface] 完成: {args.output}", flush=True)
    print(f"[Everyface] 目标视频检测命中 {hit_frames}/{idx} 帧", flush=True)
    if hit_frames == 0:
        print("⚠️ 目标视频全片未检测到人脸，输出的视频和原视频一样", flush=True)


if __name__ == "__main__":
    main()
