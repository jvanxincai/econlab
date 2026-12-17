"""一条命令生成完整论文：全要素生产率(tfp) 对 产品质量(quality) 的影响。

用法（在项目根目录 econlab 下）：
    .venv\\Scripts\\python.exe scripts\\gen_my_paper.py

设定已写死在本文件里，无需在网页表单里手填。脚本通过本地 API 提交任务，
等待流水线跑完，最后打印 PDF 路径。写作层会用 .env.local 里最省的 DeepSeek flash。
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8765"

# ---- 你的研究设定（数据已上传，dataset_id 来自 /api/datasets）----
DATASET_ID = "92512fe3dcc6"

STUDY = {
    "title": "全要素生产率与企业产品质量：基于企业—年份面板的实证研究",
    "outcome_label": "产品质量",
    "outcome_short": "产品质量",
    "mediator_label": "",
    "mediator_short": "",
    "unit_label": "企业",
    "cluster_label": "企业",
    "keywords": "全要素生产率；产品质量；企业面板；固定效应；聚类稳健标准误",
    "data_source": "upload",
    "has_truth": False,
}

DESIGN = {
    "kind": "panel",
    "outcome": "quality",
    "key": ["tfp"],
    "controls": ["lnsize", "lncapint", "lnage", "soe", "leverage", "roa", "HHI"],
    "fe": ["f_p_c_id", "year"],
    "cluster": "f_p_c_id",
    "year_min": 2000,
    "year_max": 2013,
    # 不启用机制/异质性/DID，先把基准结果跑通，避免额外消耗余额
    "mediators": [],
    "het": [],
    "robust": [],
    "did": {},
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
        BASE + path,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    # 0) 确认服务在跑
    try:
        get("/api/health")
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 连不上本地服务 {BASE}。请先双击『启动网页.bat』，再运行本命令。\n详情: {exc}")
        return 2

    # 1) 提交任务
    try:
        created = post("/api/runs", PAYLOAD)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        print(f"[错误] 任务提交失败（HTTP {exc.code}）：{detail}")
        return 2
    run_id = created["run_id"]
    print(f"[已提交] 运行编号：{run_id}")
    print("[提示] 基准回归 + 论文生成中，首次约需几分钟，请耐心等待……")

    # 2) 轮询直到完成
    last_step = ""
    deadline = time.monotonic() + 3600  # 最多等 1 小时
    while time.monotonic() < deadline:
        manifest = get(f"/api/runs/{run_id}/manifest")
        status = manifest.get("status")
        steps = manifest.get("steps") or []
        if steps:
            cur = steps[-1].get("title", "")
            if cur != last_step:
                last_last = f"[进行中] {cur}"
                print(last_last, flush=True)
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
        time.sleep(2)

    print("[超时] 等待超过上限，任务可能仍在后台运行。可到网页『最近运行』查看。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
