"""估计层 --components：选择性执行与执行回执。

Fixture 由 ``fx/generic_demo`` 现场生成（同一份合成面板与完整 panel_info），
不依赖 runs/ 下的历史产物——那些是运行缓存，随时可能不存在。
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_PY = ROOT / ".venv-analysis" / "Scripts" / "python.exe"
pytest = __import__("pytest")

pytestmark = pytest.mark.skipif(not ANALYSIS_PY.exists(), reason="需要分析解释器")


def _fixture(tmp: Path) -> tuple[Path, Path]:
    """用内置示例的数据生成逻辑造一份带完整元数据的面板。"""
    sys.path.insert(0, str(ROOT / "fx" / "generic_demo"))
    sys.path.insert(0, str(ROOT / "src"))
    import make_data

    df = make_data.raw()
    design = make_data.default_design()
    panel, info = make_data.build(df, design)
    panel_path = tmp / "panel.csv"
    info_path = tmp / "panel_info.json"
    panel.to_csv(panel_path, index=False)
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return panel_path, info_path


def _run(components: str, out: Path, panel: Path, info: Path):
    return subprocess.run(
        [str(ANALYSIS_PY), str(ROOT / "scripts/estimate_generic.py"),
         "--panel", str(panel), "--info", str(info),
         "--out", str(out), "--components", components],
        capture_output=True, text=True, timeout=300,
    )


def test_single_component_writes_only_its_results():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        panel, info = _fixture(out)
        r = _run("C1", out, panel, info)
        assert r.returncode == 0, r.stderr[-800:]
        comp = json.loads((out / "components.json").read_text(encoding="utf-8"))
        assert comp["ran"] == ["C1"]
        names = [p.name for p in out.glob("*.json")]
        assert any(n.startswith("T2_") for n in names)
        assert not any(n.startswith(("T3_", "T4_", "T6", "T7_")) for n in names), names


def test_unknown_component_rejected():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        panel, info = _fixture(out)
        r = _run("C9", out, panel, info)
        assert r.returncode != 0
        assert "未知组件" in (r.stderr + r.stdout)


def test_snapshot_reads_component_execution():
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_snapshot
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        panel, info = _fixture(out)
        assert _run("C1", out, panel, info).returncode == 0
        data = build_snapshot.build(out, ["C1"])
        assert data["execution"]["ran"] == ["C1"]
        assert data["tables"] and data["charts"] and data["notes"]
        assert all(c["component"] == "C1" for c in data["charts"])
