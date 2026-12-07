"""一键装好语音输入所需的本地离线识别依赖。

用法：
    .venv/Scripts/python.exe scripts/setup_asr.py

做两件事：
  1) pip install vosk（纯 Python wheel + 自带 libvosk，无需 ffmpeg）
  2) 下载并解压 vosk-model-small-cn-0.22（约 42 MB）到 models/

之后重启网页服务即可；识别完全在本机进行，不访问 Google / 任何外部 API。
"""

from __future__ import annotations

import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "vosk-model-small-cn-0.22"
MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip"


def main() -> int:
    try:
        import vosk  # noqa: F401
        print("[1/2] vosk 已安装")
    except ImportError:
        print("[1/2] 正在安装 vosk …")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "vosk"])

    if MODEL_DIR.exists():
        print(f"[2/2] 模型已存在：{MODEL_DIR}")
    else:
        MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
        zpath = MODEL_DIR.parent / "vosk-model-small-cn-0.22.zip"
        print(f"[2/2] 正在下载中文模型（约 42 MB）：{MODEL_URL}")
        urllib.request.urlretrieve(MODEL_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(MODEL_DIR.parent)
        zpath.unlink(missing_ok=True)
        print(f"[2/2] 模型已解压：{MODEL_DIR}")

    sys.path.insert(0, str(ROOT / "src"))
    from econlab import asr  # noqa: E402
    print("状态：", asr.status())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
