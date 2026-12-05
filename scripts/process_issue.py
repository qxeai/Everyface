import os
import re
import subprocess
import pathlib
import urllib.request

body = os.environ.get("ISSUE_BODY", "")

# 精确匹配 user-attachments 链接
URL_RE = re.compile(r"https://github\.com/user-attachments/assets/[A-Za-z0-9\-]+")
urls = URL_RE.findall(body)

if not urls:
    raise SystemExit(
        "Issue 正文中未找到 user-attachments 链接。\n"
        "请在本 Issue 正文里拖拽上传源脸图片和目标视频，保存后重新触发。"
    )

print(f"共找到 {len(urls)} 个附件链接")
for i, u in enumerate(urls):
    print(f"  [{i}] {u}")

tmp = pathlib.Path("tmp")
tmp.mkdir(exist_ok=True)


def download(url: str, dest: pathlib.Path) -> None:
    # 匿名下载。公开仓库的 user-attachments 无需 token
    req = urllib.request.Request(url, headers={"User-Agent": "everyface-bot"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as f:
        f.write(resp.read())


def mime_of(path: pathlib.Path) -> str:
    return subprocess.check_output(
        ["file", "--mime-type", "-b", str(path)]
    ).decode().strip()


def is_video(path: pathlib.Path) -> bool:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
            timeout=30,
        )
        return b"video" in out
    except Exception:
        return False


source = target = None
for i, url in enumerate(urls):
    p = tmp / f"att_{i}"
    print(f"下载 [{i}] …")
    try:
        download(url, p)
    except Exception as e:
        print(f"  下载失败: {e}，跳过")
        continue

    m = mime_of(p)
    size = p.stat().st_size
    print(f"  类型={m} 大小={size}B")

    if source is None and m.startswith("image/"):
        p.rename(tmp / "source.jpg")
        source = tmp / "source.jpg"
    elif target is None and is_video(p):
        p.rename(tmp / "target.mp4")
        target = tmp / "target.mp4"
    else:
        p.unlink(missing_ok=True)

if not source:
    raise SystemExit("未找到源脸图片。请确认 Issue 里至少有一张 image/* 附件。")
if not target:
    raise SystemExit("未找到目标视频。请确认 Issue 里至少有一个视频附件。")

print(f"解析完成 → 源: {source}  目标: {target}")
