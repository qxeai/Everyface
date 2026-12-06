import argparse
import math
import os
import subprocess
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


def detect_all(img, min_size=40, loose=False):
    gray = _clahe(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    h_img, w_img = gray.shape[:2]
    if loose:
        sf, mn, ms = 1.02, 2, max(24, min_size - 16)
    else:
        sf, mn, ms = 1.05, 4, min_size
    cands = []
    for (x, y, w, h) in FACE.detectMultiScale(
        gray, scaleFactor=sf, minNeighbors=mn, minSize=(ms, ms)
    ):
        cands.append((int(x), int(y), int(w), int(h), 1.0))
    for (x, y, w, h) in PROFILE.detectMultiScale(
        gray, scaleFactor=sf, minNeighbors=mn, minSize=(ms, ms)
    ):
        cands.append((int(x), int(y), int(w), int(h), 0.65))
    flipped = cv2.flip(gray, 1)
    for (x, y, w, h) in PROFILE.detectMultiScale(
        flipped, scaleFactor=sf, minNeighbors=mn, minSize=(ms, ms)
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
        if area > aarea * 4 or area < aarea / 4:
            continue
        i = iou((x, y, w, h), anchor)
        cx, cy = x + w / 2, y + h / 2
        dist = math.hypot(cx - acx, cy - acy) / adiag
        if i < 0.05:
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
    x, y = max(0, int(x)), max(0, int(y))
    w, h = int(w), int(h)
    roi = gray[y:y + h, x:x + w]
    if roi.size == 0:
        return []
    eyes = []
    for (ex, ey, ew, eh) in EYE.detectMultiScale(roi, 1.1, 3)[:2]:
        eyes.append((x + ex + ew // 2, y + ey + eh // 2))
    return eyes


def eyes_with_cache(gray, bbox, eye_cache, alpha=0.5):
   
    x, y, w, h = bbox
    detected = detect_eyes(gray, bbox)

    if len(detected) >= 2:
        detected = sorted(detected, key=lambda p: p[0])[:2]
        norm = (
            (detected[0][0] - x) / max(w, 1),
            (detected[0][1] - y) / max(h, 1),
            (detected[1][0] - x) / max(w, 1),
            (detected[1][1] - y) / max(h, 1),
        )
        if eye_cache is None:
            new_cache = norm
        else:
            new_cache = tuple(
                eye_cache[i] * (1 - alpha) + norm[i] * alpha for i in range(4)
            )
        pair = [
            (x + new_cache[0] * w, y + new_cache[1] * h),
            (x + new_cache[2] * w, y + new_cache[3] * h),
        ]
        return pair, new_cache

    if eye_cache is not None:
        pair = [
            (x + eye_cache[0] * w, y + eye_cache[1] * h),
            (x + eye_cache[2] * w, y + eye_cache[3] * h),
        ]
        return pair, eye_cache

    # 从未检测到过：用经验比例（眼在 bbox 上部 40%，左右 30%/70%）
    pair = [(x + w * 0.30, y + h * 0.40), (x + w * 0.70, y + h * 0.40)]
    return pair, (0.30, 0.40, 0.70, 0.40)


def track_bbox(prev_gray, cur_gray, bbox):
    x, y, w, h = [int(v) for v in bbox]
    cx, cy = x + w // 2, y + h // 2
    nw, nh = max(20, int(w * 0.6)), max(20, int(h * 0.6))
    nx = max(0, cx - nw // 2)
    ny = max(0, cy - nh // 2)
    roi = prev_gray[ny:ny + nh, nx:nx + nw]
    if roi.size == 0:
        return None
    pts = cv2.goodFeaturesToTrack(
        roi, maxCorners=60, qualityLevel=0.01, minDistance=4
    )
    if pts is None or len(pts) < 4:
        return None
    pts = pts + np.array([[nx, ny]], dtype=np.float32)
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, cur_gray, pts, None, winSize=(21, 21), maxLevel=2,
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
    if abs(dx) > w * 0.5 or abs(dy) > h * 0.5:
        return None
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


def mux_audio_with_h264(video_path: str, audio_src: str, output_path: str) -> bool:
    """用原视频的音频流 mux 回换脸视频，并转 H.264 提升兼容性。"""
    if not os.path.exists(video_path):
        return False
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", video_path,
        "-i", audio_src,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-map", "0:v:0", "-map", "1:a:0?",
        "-shortest",
        output_path,
    ]
    try:
        subprocess.run(cmd, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"ffmpeg 合并失败: {e}", flush=True)
        return False


def main():
    print(f"[Everyface] script version = {VERSION}", flush=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    src_img = cv2.imread(args.source)
    if src_img is None:
        sys.exit(f"无法读取源图: {args.source}")

    print(f"[Everyface] 源图尺寸 = {src_img.shape[1]}x{src_img.shape[0]}", flush=True)
    src_cands = detect_all(src_img)
    src_bbox = pick_target(src_cands, None)

    if src_bbox is None:
        h, w = src_img.shape[:2]
        side = min(w, h)
        src_bbox = ((w - side) // 2, (h - side) // 2, side, side)
        src_eyes_rel = None
        print("源图未检测到人脸，回退到整图居中正方形", flush=True)
    else:
        src_gray = cv2.cvtColor(src_img, cv2.COLOR_BGR2GRAY)
        sx, sy, sw, sh = src_bbox
        detected = detect_eyes(src_gray, src_bbox)
        if len(detected) >= 2:
            detected = sorted(detected, key=lambda p: p[0])[:2]
            src_eyes_rel = [(p[0] - sx, p[1] - sy) for p in detected]
            print(f"源图人脸 bbox={src_bbox} 眼睛数=2", flush=True)
        elif len(detected) == 1:
            e = detected[0]
            ex, ey = e[0] - sx, e[1] - sy
            mirrored = (2 * (sw / 2) - ex, ey)
            pair = sorted([(ex, ey), mirrored], key=lambda p: p[0])
            src_eyes_rel = pair
            print(f"源图人脸 bbox={src_bbox} 眼睛数=1，已镜像补全第二只", flush=True)
        else:
            src_eyes_rel = [(sw * 0.30, sh * 0.40), (sw * 0.70, sh * 0.40)]
            print(f"源图人脸 bbox={src_bbox} 眼睛数=0，用比例估计", flush=True)

    sx, sy, sw, sh = src_bbox
    src_face = src_img[sy:sy + sh, sx:sx + sw].copy()

    cap = cv2.VideoCapture(args.target)
    if not cap.isOpened():
        sys.exit("无法打开目标视频")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    print(f"[Everyface] 视频: {W}x{H} @ {fps:.1f}fps, 共 {total} 帧", flush=True)

    tmp_out = args.output + ".tmp.mp4"
    writer = cv2.VideoWriter(
        tmp_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
    )

    detect_hits = 0
    track_hits = 0
    hold_hits = 0
    missed = 0
    resets = 0

    anchor = None
    velocity = (0.0, 0.0)
    eye_cache = None
    prev_gray = None
    miss_streak = 0
    track_age = 0
    MAX_MISS = 10
    MAX_TRACK_AGE = 15
    COLD_FRAMES = 90
    COLD_ATTEMPTS = 0
    idx = 0

    # 平滑系数
    ALPHA_POS = 0.30
    ALPHA_SIZE = 0.15
    VEL_ALPHA = 0.50
    BETA_TRK = 0.80

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        use_loose = anchor is None and COLD_ATTEMPTS < COLD_FRAMES
        if use_loose:
            COLD_ATTEMPTS += 1

        cands = detect_all(frame, loose=use_loose)
        det = pick_target(cands, anchor)
        smooth_bbox = None

        if det is not None:
            detect_hits += 1
            miss_streak = 0
            track_age = 0
            if anchor is None:
                anchor = det
                velocity = (0.0, 0.0)
            else:
                ax, ay, aw, ah = anchor
                acx, acy = ax + aw / 2, ay + ah / 2
                dcx, dcy = det[0] + det[2] / 2, det[1] + det[3] / 2
                # 速度平滑
                obs_vx, obs_vy = dcx - acx, dcy - acy
                vx = velocity[0] * (1 - VEL_ALPHA) + obs_vx * VEL_ALPHA
                vy = velocity[1] * (1 - VEL_ALPHA) + obs_vy * VEL_ALPHA
                velocity = (vx, vy)
                # 预测中心
                pcx, pcy = acx + vx, acy + vy
                # 输出中心 = 预测 + 低权重修正
                ncx = pcx + ALPHA_POS * (dcx - pcx)
                ncy = pcy + ALPHA_POS * (dcy - pcy)
                # 尺寸独立慢平滑
                nw = aw + ALPHA_SIZE * (det[2] - aw)
                nh = ah + ALPHA_SIZE * (det[3] - ah)
                anchor = (
                    int(ncx - nw / 2), int(ncy - nh / 2),
                    int(nw), int(nh),
                )
            smooth_bbox = clip_bbox(anchor, W, H)
            anchor = smooth_bbox
        else:
            track_age += 1
            pred = None
            if anchor is not None and prev_gray is not None and track_age <= MAX_TRACK_AGE:
                pred = track_bbox(prev_gray, cur_gray, anchor)
                if pred is not None:
                    if iou(clip_bbox(pred, W, H), anchor) < 0.3:
                        pred = None

            if pred is not None:
                track_hits += 1
                miss_streak = 0
                px, py, pw, ph = clip_bbox(pred, W, H)
                ax, ay, aw, ah = anchor
                acx, acy = ax + aw / 2, ay + ah / 2
                pcx, pcy = px + pw / 2, py + ph / 2
                # 跟踪时更新速度
                obs_vx, obs_vy = pcx - acx, pcy - acy
                vx = velocity[0] * (1 - VEL_ALPHA) + obs_vx * VEL_ALPHA
                vy = velocity[1] * (1 - VEL_ALPHA) + obs_vy * VEL_ALPHA
                velocity = (vx, vy)
                ncx = acx + BETA_TRK * (pcx - acx)
                ncy = acy + BETA_TRK * (pcy - acy)
                anchor = (
                    int(ncx - aw / 2), int(ncy - ah / 2),
                    aw, ah,
                )
                smooth_bbox = clip_bbox(anchor, W, H)
                anchor = smooth_bbox
            elif anchor is not None and miss_streak < MAX_MISS and track_age <= MAX_TRACK_AGE:
                miss_streak += 1
                hold_hits += 1
                smooth_bbox = clip_bbox(anchor, W, H)
            else:
                missed += 1
                miss_streak += 1

        if anchor is not None and (track_age > MAX_TRACK_AGE or miss_streak > MAX_MISS):
            anchor = None
            velocity = (0.0, 0.0)
            smooth_bbox = None
            resets += 1

        if smooth_bbox is not None:
            x, y, w, h = smooth_bbox
            if w >= 20 and h >= 20:
                roi = frame[y:y + h, x:x + w]
                if roi.size > 0:
                    tgt_eyes, eye_cache = eyes_with_cache(cur_gray, smooth_bbox, eye_cache)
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

    print(f"[Everyface] 视频流写入完成: {tmp_out}", flush=True)
    if mux_audio_with_h264(tmp_out, args.target, args.output):
        try:
            os.remove(tmp_out)
        except OSError:
            pass
        print(f"[Everyface] 已合并原音频并转 H.264: {args.output}", flush=True)
    else:
        if os.path.exists(args.output):
            os.remove(args.output)
        os.rename(tmp_out, args.output)
        print(f"未合并音频，输出静音 mp4v: {args.output}", flush=True)

    print(
        f"[Everyface] 统计: 检测={detect_hits} 跟踪={track_hits} "
        f"保持={hold_hits} 未命中={missed} 重置={resets} 总帧={idx}",
        flush=True,
    )


if __name__ == "__main__":
    main()
