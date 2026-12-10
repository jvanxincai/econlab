"""End-to-end guard for the analysis spine.

Runs every table script in the analysis interpreter and compares the headline
coefficients against the committed ``golden.json``. Skipped when that interpreter
is absent, so the fast unit suite still runs anywhere.

This is the test that catches the failure mode unit tests cannot: a library
upgrade or a DGP edit that silently moves the numbers the paper quotes.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

from econlab.sdk import content_hash

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "fx" / "hdfe_two_way"
PY = ROOT / ".venv-analysis" / "Scripts" / "python.exe"

pytestmark = pytest.mark.skipif(not PY.exists(), reason="analysis venv not installed")


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(FX)]),
        "ECONLAB_RESULT_DIR": str(out),
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
    }
    proc = subprocess.run(
        [str(PY), str(FX / "estimates" / "run_all.py")],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return out


def test_every_table_reproduces_its_golden_numbers(results):
    golden = json.loads((FX / "golden.json").read_text(encoding="utf-8"))
    checked = 0
    for table_id, expected in golden.items():
        path = results / f"{table_id}.json"
        assert path.exists(), f"{table_id} 没有写出结果文件"
        got = json.loads(path.read_text(encoding="utf-8"))
        if expected["n"] is not None:  # T1 is a descriptive table, it has no N field
            assert got["n"] == expected["n"], f"{table_id}: N 从 {expected['n']} 变成 {got['n']}"
        for term_id, values in (expected.get("terms") or {}).items():
            row = got["terms"][term_id]
            assert row["coef"] == pytest.approx(values["coef"], rel=1e-9), f"{table_id}/{term_id} 系数漂移"
            assert row["se"] == pytest.approx(values["se"], rel=1e-9), f"{table_id}/{term_id} 标准误漂移"
            checked += 1
    assert checked > 40, f"只核对了 {checked} 个系数，金标可能不完整"


def test_content_hash_is_stable(results, tmp_path):
    """Re-running the same spec must not change the scientific content hash.

    The comparison is made between two runs *in this environment*, not against
    the constant stored in ``golden.json``. ``content_sha256`` covers the whole
    payload, ``fingerprint.env`` included -- the pandas / numpy / pyfixest
    versions are part of it. A library upgrade therefore moves that constant
    even when no number moved, so pinning it across environments reports a
    dependency bump as a scientific change. The scientific guard against a
    silent DGP edit is ``test_every_table_reproduces_its_golden_numbers``;
    this test guards the other half, that the same spec hashes identically
    every time it is run here.
    """
    second = tmp_path / "rerun"
    second.mkdir()
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(FX)]),
        "ECONLAB_RESULT_DIR": str(second),
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
    }
    proc = subprocess.run(
        [str(PY), str(FX / "estimates" / "run_all.py")],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]

    for table_id in ("T3_c2", "T5_c2"):
        first = json.loads((results / f"{table_id}.json").read_text(encoding="utf-8"))
        again = json.loads((second / f"{table_id}.json").read_text(encoding="utf-8"))
        assert first["content_sha256"] == again["content_sha256"], (
            f"{table_id} 内容哈希不稳定：同一规格两次运行得到不同哈希"
        )
        # 哈希必须是对自己载荷的忠实摘要，不能是随便写的常量。
        assert again["content_sha256"] == content_hash(
            {k: v for k, v in again.items() if k != "content_sha256"}
        ), f"{table_id} content_sha256 与载荷内容对不上"


def test_placebo_check_recorded(results):
    checks = (results / "_checks.jsonl").read_text(encoding="utf-8").strip().splitlines()
    ok = [json.loads(c) for c in checks if "placebo_transform" in c]
    assert ok and ok[0]["ok"], ok
