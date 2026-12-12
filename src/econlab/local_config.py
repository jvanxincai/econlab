"""本地密钥配置：从项目根的 .env.local 读取，不入库、不回显。

设计目的
--------
让写作链/核验链在每次运行时自动拿到 LLM 密钥，无需每次手工 set 环境变量。
- 只读取白名单键（LLM_API_KEY / EVAL_LLM_API_KEY / EVAL_LLM_BASE_URL / EVAL_GEN_MODEL）。
- 真实环境变量优先级更高：已设置的 env 不被文件覆盖。
- .env.local 已在 .gitignore 中，密钥不会进 git。
"""
from __future__ import annotations

import os
from pathlib import Path

_ALLOWED = (
    "LLM_API_KEY", "EVAL_LLM_API_KEY", "EVAL_LLM_BASE_URL",
    "EVAL_LLM_MODEL", "EVAL_GEN_MODEL",
)


def _env_path() -> Path:
    # local_config.py 位于 src/econlab/，上三级是项目根
    return Path(__file__).resolve().parents[2] / ".env.local"


def load_local_env() -> None:
    """把 .env.local 中的白名单键注入 os.environ（不覆盖已存在的键）。"""
    path = _env_path()
    if not path.exists():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            if key not in _ALLOWED:
                continue
            value = value.strip().strip('"').strip("'")
            if key in os.environ:
                # LLM_API_KEY 例外：会话里可能残留已失效的旧服务商 key
                # （如硅基流动），会屏蔽 .env.local 的新 key 导致 401。
                # 若当前值不是本地配置指定的这把，则用本地值覆盖。
                if key == "LLM_API_KEY" and os.environ[key] != value:
                    os.environ[key] = value
                continue
            os.environ[key] = value
    except OSError:
        pass  # 本地配置损坏不应阻塞写作链
