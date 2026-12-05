import os
import re
import subprocess
import pathlib
import urllib.request

body = os.environ.get("ISSUE_BODY", "")
token = os.environ.get("GH_TOKEN", "")

URL_RE = re.compile(r"https://github\.com/user-attachments/assets/[A-Za-z0-9\-]+")
urls = URL_RE.findall(body)

if not urls:
    raise SystemExit(
        "Issue 正文中未找到附件链接。\n"
        "请在本 Issue 的正文里拖拽上传源脸图片和目标视频，\n"
        "保存后 Actions 会重新运行。"
    )

tmp = pathlib.Path("tmp")
tmp.mkdir(exist_ok=True)


def download(url: str, dest: pathlib.Path) -> None:
    headers = {"User-Agent": "everyface-bot"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as f:
        f.write(resp.read())


def mime_of(path: pathlib.Path) -> str:
    out = subprocess.check_output(
        ["file", "--mime-type", "-b", str(path)]
    ).decode().strip()
    return out


source = target = None
for i, url in enumerate(urls):
    p = tmp / f"att_{i}"
    print(f"下载附件 {i}: {url}")
    download(url, p)
    m = mime_of(p)
    print(f"  类型: {m} 大小: {p.stat().st_size} bytes")

    if source is None and m.startswith("image/"):
        p.rename(tmp / "source.jpg")
        source = tmp / "source.jpg"
    elif target is None and (m.startswith("video/") or m == "application/octet-stream"):
        # mp4 偶尔被 file 识别为 octet-stream，再校验一次是不是视频容器
        try:
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(p)],
                timeout=30,
            )
            p.rename(tmp / "target.mp4")
            target = tmp / "target.mp4"
        except subprocess.CalledProcessError:
            p.unlink(missing_ok=True)

if not source:
    raise SystemExit("未找到源脸图片（image/*）。请确认第一个附件是图片。")
if not target:
    raise SystemExit("未找到目标视频（video/*）。请确认第二个附件是视频。")

print(f"解析完成 → 源: {source} 目标: {target}")