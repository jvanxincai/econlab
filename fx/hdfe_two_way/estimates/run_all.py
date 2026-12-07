"""Run every table script in order and report what landed on disk.

Kept as a single process so the pipeline stays fast, but each module is also
runnable on its own -- the contract is the JSON file, not this runner.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "estimates"

from estimates import (  # noqa: E402
    T1_descriptive,
    T2_pooled_ols,
    T3_baseline,
    T4_event_study,
    T5_mechanism,
    T6_heterogeneity,
    T7_robustness,
    T8_placebo,
)
from estimates.common import TableSkipped  # noqa: E402

MODULES = [
    T1_descriptive,
    T2_pooled_ols,
    T3_baseline,
    T4_event_study,
    T5_mechanism,
    T6_heterogeneity,
    T7_robustness,
    T8_placebo,
]


def main() -> int:
    started = time.monotonic()
    skipped: list[dict] = []
    for mod in MODULES:
        name = mod.__name__.split(".")[-1]
        t0 = time.monotonic()
        try:
            mod.main()
        except TableSkipped as exc:
            skipped.append({"module": name, "reason": str(exc)})
            print(f"  [skip] {name}: {exc}")
        print(f"    {name}: {time.monotonic() - t0:.1f}s")

    result_dir = Path(os.environ.get("ECONLAB_RESULT_DIR") or (Path.cwd() / "results"))
    if skipped:
        (result_dir / "_skipped.json").write_text(json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8")
    files = sorted(result_dir.glob("*.json"))
    total = sum(1 for f in files if f.name.startswith("T"))
    print(f"\n[run_all] {len(files)} result files ({total} tables) in {time.monotonic() - started:.1f}s")
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        n = data.get("n")
        print(f"  {f.name:16s} n={n if n is not None else '-':>6} sha={data['content_sha256'][:8]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
