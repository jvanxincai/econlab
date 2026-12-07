"""本地离线语音转写（快速任务的语音输入后端）。

为什么不用浏览器自带的 webkitSpeechRecognition：它要把音频发到 Google 的
语音服务（https://www.google.com/speech-api/v2/recognize），在国内 / 离线
环境下必然返回 network 错误。这里改成浏览器录音 -> 本地 WAV -> Vosk 小中文
模型转写，全程不出本机，与工作台「数据不出本机」的口径一致。

浏览器负责产出 16 kHz / 16-bit / 单声道 PCM WAV；服务端不依赖 ffmpeg。
"""

from __future__ import annotations

import io
import json
import re
import struct
import threading
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "models" / "vosk-model-small-cn-0.22"
MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip"
TARGET_RATE = 16000

_model = None
_vosk = None
_lock = threading.Lock()


class ASRError(RuntimeError):
    """模型缺失、录音格式不对等可预期错误，直接回给前端。"""


def status() -> dict:
    """给前端判断语音输入是否可用，避免点了才报错。"""
    return {
        "available": MODEL_DIR.exists(),
        "model": MODEL_DIR.name,
        "model_dir": str(MODEL_DIR),
        "sample_rate": TARGET_RATE,
        "local": True,
    }


def _load_model():
    global _model, _vosk
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        if not MODEL_DIR.exists():
            raise ASRError(
                "本地语音模型未安装，请运行 scripts/setup_asr.py（或把 "
                f"{MODEL_DIR.name} 放到 {MODEL_DIR.parent}）"
            )
        try:
            import vosk
        except ImportError as exc:
            raise ASRError("缺少 vosk 依赖，请运行 scripts/setup_asr.py") from exc
        try:
            vosk.SetLogLevel(-1)  # 关掉 Kaldi 的刷屏日志
        except Exception:
            pass
        _vosk = vosk
        _model = vosk.Model(str(MODEL_DIR))
    return _model


def _resample(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """纯 Python 线性插值重采样，避免为了重采样引入 numpy / ffmpeg。"""
    count = len(pcm) // 2
    if count == 0:
        return b""
    src = struct.unpack(f"<{count}h", pcm[: count * 2])
    out_len = int(round(count * dst_rate / src_rate))
    ratio = src_rate / dst_rate
    out = []
    for i in range(out_len):
        pos = i * ratio
        j = int(pos)
        frac = pos - j
        a = src[j]
        b = src[j + 1] if j + 1 < count else a
        v = int(round(a + (b - a) * frac))
        out.append(-32768 if v < -32768 else (32767 if v > 32767 else v))
    return struct.pack(f"<{len(out)}h", *out)


_CJK = r"\u3400-\u9fff"


def _tidy(text: str) -> str:
    """Vosk 中文模型会在字/词之间插空格，去掉汉字之间的空格。"""
    text = (text or "").strip()
    for _ in range(4):
        cleaned = re.sub(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])", "", text)
        if cleaned == text:
            break
        text = cleaned
    return text.strip()


def transcribe_wav(data: bytes) -> str:
    """把 16-bit PCM WAV 转写成中文文本。"""
    if len(data) < 44 or data[:4] != b"RIFF":
        raise ASRError("录音格式不对：需要 WAV（16-bit PCM）")
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            pcm = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ASRError(f"无法读取录音：{exc}") from exc
    if channels != 1 or width != 2:
        raise ASRError(f"录音需要单声道 16-bit PCM（收到 {channels} 声道 / {width * 8} bit）")
    if rate != TARGET_RATE:
        pcm = _resample(pcm, rate, TARGET_RATE)
    if len(pcm) < 1600:  # 少于 0.05 秒，基本是空录音
        raise ASRError("录音太短，请说完后再点停止")

    model = _load_model()
    rec = _vosk.KaldiRecognizer(model, TARGET_RATE)
    rec.SetWords(False)
    step = 8000  # 每次喂 0.25 秒
    for i in range(0, len(pcm), step):
        rec.AcceptWaveform(pcm[i : i + step])
    try:
        result = json.loads(rec.FinalResult())
    except json.JSONDecodeError:
        result = {}
    return _tidy(result.get("text", ""))
