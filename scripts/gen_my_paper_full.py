"""一条命令生成"完整版"论文：加机制 + 异质性 + 稳健性，做厚到接近 22 页。

设定（基于真实数据 92512fe3dcc6 的实际列，已核对变异性与共线性）：
- 基准：quality ~ tfp + 控制 | 企业FE + 年份FE，聚类到企业
- 机制：roa（盈利能力渠道）、lncapint（资本深化渠道）—— 从控制中移出，单独做三步法
- 异质性：soe（国企/非国企）、lnsize（企业规模按中位数高低）
- 稳健性：winsor 缩尾 / 核心变量滞后1期 / 缩短样本区间 / 平方项 / 分位数回归
- 不做 DID：数据里没有政策冲击字段（无 treat/政策年），硬做等于编造

用法：.venv\\Scripts\\python.exe scripts\\gen_my_paper_full.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8765"
DATASET_ID = "92512fe3dcc6"

STUDY = {
    "title": "全要素生产率与企业产品质量：影响、机制与异质性",
    "outcome_label": "产品质量",
    "outcome_short": "产品质量",
    "mediator_label": "盈利能力与资本深化",
    "mediator_short": "机制",
    "unit_label": "企业",
    "cluster_label": "企业",
    "keywords": "全要素生产率；产品质量；盈利能力；资本深化；产权异质性；固定效应",
    "data_source": "upload",
    "has_truth": False,
}

DESIGN = {
    "kind": "panel",
    "outcome": "quality",
    "key": ["tfp"],
    # 控制变量：把 roa/lncapint 移出（它们去做中介，不能同时当控制）
    "controls": ["lnsize", "lnage", "soe", "leverage", "HHI"],
    "fe": ["f_p_c_id", "year"],
    "cluster": "f_p_c_id",
    "year_min": 2000,
    "year_max": 2013,
    # 机制：三步法 + Bootstrap（本地计算，不额外消耗 LLM 余额）
    "mediators": ["roa", "lncapint"],
    # 异质性：0/1 二值 + 连续变量中位数分组
    "het": [
        {"var": "soe", "mode": "binary", "labels": ["国有企业", "非国有企业"]},
        {"var": "lnsize", "mode": "median", "labels": ["大规模企业", "小规模企业"]},
    ],
    # 稳健性：全部不需要额外列，数据里都有
    "robust": [
        {"kind": "winsor"},
        {"kind": "lag", "order": 1},
        {"kind": "subsample_year", "year_min": 2005, "year_max": 2013},
        {"kind": "quadratic"},
        {"kind": "quantile", "quantiles": [0.25, 0.5, 0.75]},
    ],
    "did": {},  # 无政策冲击字段，不做 DID
}

PAYLOAD = {
    "mode": "upload",
    "dataset_id": DATASET_ID,
    "study": STUDY,
    "design": DESIGN,
}


def post(path: str, data: dict) -> dict:
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        BASE + path, data=body,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    try:
        get("/api/health")
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 连不上本地服务 {BASE}。请先双击『启动网页.bat』。\n详情: {exc}")
        return 2

    try:
        created = post("/api/runs", PAYLOAD)
    except urllib.error.HTTPError as exc:
        print(f"[错误] 任务提交失败（HTTP {exc.code}）：{exc.read().decode('utf-8', 'replace')}")
        return 2
    run_id = created["run_id"]
    print(f"[已提交] 运行编号：{run_id}")
    print("[提示] 含机制 Bootstrap + 异质性 + 5 类稳健性，首次约需 3-10 分钟……")

    last_step = ""
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        manifest = get(f"/api/runs/{run_id}/manifest")
        status = manifest.get("status")
        steps = manifest.get("steps") or []
        if steps:
            cur = steps[-1].get("title", "")
            if cur != last_step:
                print(f"[进行中] {cur}", flush=True)
                last_step = cur
        if status in {"done", "failed"}:
            summary = manifest.get("summary") or {}
            print(f"\n[结束] 状态：{status}")
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            print(f"\nPDF 地址：{BASE}/api/runs/{run_id}/paper.pdf")
            print(f"论文目录：runs/{run_id}/paper/main.pdf")
            if status == "failed":
                bad = [s for s in steps if not s.get("ok")]
                print(f"[失败步骤] {[s.get('id') for s in bad]}")
                return 1
            return 0
        time.sleep(3)

    print("[超时] 等待超过上限，任务可能仍在后台运行。可到网页『最近运行』查看。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
