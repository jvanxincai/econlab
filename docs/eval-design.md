# econlab 评测设计（110 条测试集）

## 0. 评测对象与术语映射

econlab 是「数据 + 设定 → 实证论文」的生成流水线，不是 RAG 问答系统。因此你给的
RAG 术语需要映射到本项目的可审计单元：

| 你给的 RAG 概念 | econlab 对应物 | 来源 |
|---|---|---|
| 预期答案 | `expected.answer` + `expected.values`（系数/标准误/N） | 结果 JSON |
| 预期文档 ID | `result_ids`（`T2_c4.json` 这类结果文件） | `results/` |
| 预期分块 ID | `term_ids`（`did`、`k1` 这类系数行） | `results/*.json` 的 `terms` |
| 检索层指标 | 证据定位层：结果文件/系数行是否命中、数字是否精确、claim 是否可追溯 | 确定性代码 |
| 生成层/上下文层指标 | 文本层：忠实度、结构合规、改写质量、硬伤门禁 | 门禁 + 成对 LLM 评审 |

**数据集分两个子集，共用一套评测框架**：实证 60 条（E1–E60）+ 文本 40 条（T1–T40）。

---

## 1. 三个参考来源的可迁移点

### 1.1 daimax-appbench — 迁移「测试集分层 + 规则单一真相源」

- 四层结构 `dataset → sample → case → step`，本项目简化为 `suite → case → grader`。
- V1（基础回归）/ V2（垂直深度）双层：本项目对应 `split: v1_gate` / `v2_depth`。
- 权重、阈值、罚分系数集中在 `rules.py`（appbench 的 `evalapp/evaluation/metrics/rules.py`），
  **不在测试条目里散落**。改阈值只改一处，所有 case 立即生效。
- 评分 0–100，构建/安装失败强制 0 分：本项目对应**硬伤门禁失败则该 case 记 0，
  不参与加权平均**，避免"文字漂亮但数字错"被均分稀释。

### 1.2 Demystifying evals for AI agents — 迁移「评测方法论」

- 不追求一开始几百条：**20–50 条来自真实失败**即可起步；你要 100 条，用 60+40 分层。
- 每条要有 `reference_solution`（已知能通过所有 grader 的参考解），否则无法判断是
  agent 错了还是 grader 配置错了。
- **平衡问题集**：既测"应该发生"也测"不应该发生"。本项目 `should_pass: true/false`
  各占约一半——否则会优化出一个"什么都写、什么都说显著"的生成器。
- **评结果不评路径**（grade outcomes, not paths）：不要要求必须调用某个函数，只要
  结果文件里的数字对、正文数字与之一致即可。
- 非确定性用 `pass@k` / `pass^k`：LLM 生成有随机性，同一 case 跑 k 次，
  `pass@1` 看首次成功率，`pass^k` 看稳定性。
- **必须读 transcript**：低分先判断是生成器错、grader 错、还是 task 描述有歧义。
  CORE-Bench 从 42%→95% 的教训就是 grader 太死板（`96.12` 被判错）。
- 能力评测通过率高后"毕业"为回归评测（regression suite），CI 里每次改动都跑。

### 1.3 RewriteJudge (EMNLP 2026, github.com/ngyygm/llm-rewrite) — 迁移「中文改写判分」

- 改写质量四维度（0–5）：**意义保全 / 表达改善 / 改写适度 / 自然地道**。
  这是目前唯一有人工标注（730 对、3 标注者、ICC=0.87）支撑的中文改写评测维度。
- **成对偏好优于绝对打分**：Spearman ρ=0.688 vs 0.645。做法：不单独给每段打分，
  而是让评审比较"A 和 B 哪个更好"，聚合胜率成排序。
- **禁用 BLEU/ROUGE 做改写判分**：7 种源码相似度指标与人类判断全部负相关
  （ρ = −0.28 到 −0.60）。 faithfully 重写会得到低分， mechanical 替换反而高分。
- **偏置审计**：评审需检查 length bias / verbosity bias / position bias；
  本项目要求 `bias_score < 0.1`，超出则判该轮评审无效。
- 数据放 HuggingFace (`heihei/llm-rewrite`)，代码 MIT / 数据 CC-BY-4.0，可合法借鉴。

### 1.4 paper-skill (github.com/cLin-c/paper-skill) — 迁移「硬伤门禁」

- evidence-first：`claim–evidence map`，每项主张映射到证据，超出证据就降级或删除。
- 三态输出：`VERIFIED / UNVERIFIED / AUTHOR_INPUT_NEEDED`；
  就绪判定：`READY / READY_WITH_WARNINGS / NOT_READY`。
- 七项门控（身份、来源、主张证据、引用、报告规范、投稿包、未决输入）→ 本项目精简为
  文本硬伤四门禁。
- 明确**不预测录用概率**，只做可核查的结构判定——本项目同样不预测论文质量，只测
  可验证属性。

---

## 2. 测试集文件规范

### 2.1 目录结构（随 Git 仓库上传）

```
tests/benchmark/
├── README.md              # 字段字典 + 标注指南
├── rules.py               # 权重/阈值/容差/罚分，单一真相源
├── cases/
│   ├── empirical.jsonl    # E1–E60，每行一条实证 case
│   └── text.jsonl         # T1–T40，每行一条文本 case
├── references/            # reference_solution，已验证的参考产物
│   ├── E001/
│   └── T001/
├── run_eval.py            # 评测入口：真实跑 → 算 8 指标 → 出报告
├── graders.py             # 各 grader 实现
└── reports/               # 运行产物，.gitignore 排除
```

### 2.2 实证 case 格式（`empirical.jsonl` 每行）

```json
{
  "case_id": "E001",
  "split": "v1_gate",
  "difficulty": "easy",
  "should_pass": true,
  "input": {
    "fixture": "fx/hdfe_two_way",
    "design": {"outcome": "y", "key": "D", "controls": ["x_age", "x_edu"]},
    "prompt": "做基准回归并说明政策效应"
  },
  "expected": {
    "answer": "政策使收入提高约 0.193，在 1% 水平显著",
    "result_ids": ["T3_c2.json"],
    "term_ids": ["did"],
    "values": {"coef": 0.1930103438, "se": 0.009983349, "n": 12000},
    "tolerance": {"coef_rel": 1e-9, "se_rel": 1e-9, "n_abs": 0}
  },
  "graders": [
    {"type": "result_file_hit", "target": "expected.result_ids"},
    {"type": "term_hit", "target": "expected.term_ids"},
    {"type": "numeric_exact", "target": "expected.values", "tol": "expected.tolerance"},
    {"type": "claim_trace", "target": "expected.answer"}
  ],
  "reference_solution": "tests/benchmark/references/E001/",
  "source_of_truth": "fx/hdfe_two_way/golden.json"
}
```

`should_pass: false` 的负例示例：故意把 `expected.values.coef` 写成错的，
验证评测器能否抓出数字漂移——这是防止"评测器永远说通过"的关键。

### 2.3 文本 case 格式（`text.jsonl` 每行）

```json
{
  "case_id": "T001",
  "split": "v1_gate",
  "section": "abstract",
  "difficulty": "medium",
  "should_pass": true,
  "input": {
    "source_text": "本文考察政策对收入的影响，系数为0.193，t=19.3，标准误聚类到企业层面……",
    "candidate": "本文考察政策与收入的关系。基于12000个观测，基准结果显示……"
  },
  "expected": {
    "answer": "符合期刊体例的摘要改写（参考）",
    "must_include": ["0.193", "12000"],
    "must_not_include": ["解读：", "分析：", "建议：", "Sobel z", "t=19.3"]
  },
  "rubric": {
    "meaning_preservation": {"min": 4, "max": 5},
    "expression_improvement": {"min": 4, "max": 5},
    "appropriate_transformation": {"min": 3, "max": 5},
    "naturalness": {"min": 4, "max": 5}
  },
  "gate": {
    "structure_ok": true,
    "no_fabricated_citation": true,
    "number_consistency": true,
    "no_annotation_residue": true
  },
  "pairwise_ref": "T002",
  "reference_solution": "tests/benchmark/references/T001/"
}
```

---

## 3. 8 个指标（对应你说的检索层 + 生成层）

### 证据定位层（确定性代码，无需 LLM）

| # | 指标 | 定义 | 对应 RAG | 目标 |
|---|---|---|---|---|
| 1 | **Result Hit Rate** | `result_ids` 中实际存在且被正文引用的比例 | 文档召回率 | ≥0.95 |
| 2 | **Term Hit Rate** | `term_ids` 在对应结果文件 `terms` 中命中的比例 | 分块召回率 | ≥0.90 |
| 3 | **Numeric Exactness** | coef/se/n 在容差内一致的 case 比例 | 精确匹配 | ≥0.90 |
| 4 | **Claim Traceability** | 正文每个数值主张能反查到结果文件 + term 的比例 | 上下文忠实度 | ≥0.85 |

### 文本层（门禁代码 + 成对 LLM 评审）

| # | 指标 | 定义 | 对应 RAG | 目标 |
|---|---|---|---|---|
| 5 | **Gate Pass Rate** | 四条硬伤门禁全过的 case 比例（失败记 0，不参与均分） | 生成成功率 | ≥0.90 |
| 6 | **Structure Compliance** | 摘要/引言/文献述评/结论齐全且无批注残留 | 结构合规 | ≥0.95 |
| 7 | **Faithfulness** | 文本陈述不超出 `must_include` 与证据支持 | groundedness | ≥0.85 |
| 8 | **Rewrite Quality (pairwise)** | 四维度成对比较胜率聚合分（0–100），附 bias_score | 生成质量 | ≥0.70 |

**总分**：证据层 4 指标各 15% = 60%；文本层 4 指标各 10% = 40%。硬伤门禁失败直接 0 分。

---

## 4. 真实跑评测的流程

1. **先验证 grader**：拿 `reference_solution` 跑一遍，必须全过；不过说明 grader 配错。
2. **跑负例**：`should_pass: false` 的 case 必须被判失败；判通过说明评测器失效。
3. **真实跑**：`python tests/benchmark/run_eval.py --suite all --trials 3`。
   每个 case 独立目录，避免 trial 间状态污染（Anthropic 强调的 isolation）。
   默认生成层是确定性写作，只有评审调模型；加 `--llm-write` 后生成层也用模型现场重写
   8 个章节（temperature 0.7），此时 pass@1 与 pass^k 才会分离。两种模式产物分目录存放。
4. **算指标**：按 `rules.py` 的权重聚合，输出 `reports/summary.json` + 每 case 明细。
5. **读 transcript**：分数低先读生成文本和 grader 判定，判断是生成器错、grader 错、
   还是 task 描述歧义。不读就调参是盲调。
6. **归因调优**：见下节。
7. **转回归集**：通过率稳定 >0.95 的 case 移入 `split: regression`，CI 每次改动都跑。

---

## 5. 结果不理想时怎么调优（重点）

分数通常不会高，因为它由文档质量、分块质量、检索/定位质量、重排质量和参数共同决定。
**按顺序排查，不要一上来调 prompt**：

| 症状 | 优先归因 | 可调旋钮 |
|---|---|---|
| Result Hit Rate 低 | 结果文件没生成 / 表名变了 | 检查估计脚本是否跑全、table_id 映射 |
| Term Hit Rate 低 | 变量被固定效应吸收 / 别名没解析 | `resolve_terms` 的别名表、term spec |
| Numeric Exactness 低 | 容差设太紧 / 库版本漂移 | 先查 pyfixest 版本（必须 0.21.0），再调容差 |
| Claim Traceability 低 | 正文数字与结果文件脱钩 | 检查 `manuscript_generic.py` 的数字来源 |
| Gate Pass Rate 低 | 批注残留 / 编造引用 / 数字不一致 | 加确定性门禁，比调 prompt 有效 |
| Rewrite Quality 低 | 润色本身差 | 用成对比较找具体差在哪一维，针对性改 rubric |
| bias_score 高 | 评审偏长度/位置 | 换评审模型、随机化 A/B 顺序、加 Unknown 选项 |

**调优纪律**：一次只动一个旋钮；用 `v1_gate` 调参、`v2_depth` 做留出验证；
每轮记录配置和分数到 `reports/experiments.jsonl`，防止过拟合到测试集。

---

## 6. 文本部分双层判分的具体做法

- **第一层硬伤门禁**（确定性，必须全过）：结构齐全、无「解读/分析/建议」残留、
  无未核验引用、正文数字与结果 JSON 一致。借鉴 paper-skill 的 gate 脚本。
- **第二层润色质量**（成对比较，0–100）：每条文本 case 配一个对照版本，评审回答
  "哪个更好"，聚合胜率。四个维度独立判，不混成一个总分。借鉴 RewriteJudge。
- **不做的**：不用 BLEU/ROUGE（与人类判断负相关）、不让 LLM 直接给绝对分
  （校准漂移、判别坍缩，Prometheus 2 全部预测 3 分）。

---

## 7. Git 仓库应包含的文件

```
econlab/
├── requirements.lock.txt          # 主环境（Web + 编排 + 测试）
├── requirements-analysis.lock.txt # 分析环境（pyfixest 0.21.0）
├── 启动网页.bat / start.sh
├── CONTRIBUTING.md
├── docs/eval-design.md            # 本文档
└── tests/benchmark/               # 110 条测试集 + 评测器
```

## 8. 真实运行结果（2026-12-10）

两套生成方式各真实跑 1 轮（每轮独立临时目录执行数据生成 → 估计 → 写作）：
`--validate` 评分器方向 110/110；确定性生成总分 **100 / 100**（pass@1 100%，0 失败），
LLM 改写生成总分 **97.1 / 100**（pass@1 95.45%，5 条失败，全部落在改写质量成对评审）。
两套报告分别为 `docs/eval-report.md` 与 `docs/eval-report-llm-write.md`（入库）；
`tests/benchmark/reports/` 下的 `summary.json` 与 `cases.jsonl` 为本地运行产物、不入库，
按第 4 节命令可重新生成；字段字典见 `tests/benchmark/README.md`。

**口径修正**：检索/写作质量指标只统计正例，门禁类统计全部（负例反转 = 正确拒绝）。
否则"正确拒绝一条故意写错的标注"会被误算成检索失败。

**不入库**：`runs/`、真实数据、语音模型、参考论文全文、评测报告明细（`tests/benchmark/reports/`
整个目录，含 `summary.json` 与 `cases.jsonl`，均可按第 4 节命令重新生成）。
**入库**：两份报告正文 `docs/eval-report.md` 与 `docs/eval-report-llm-write.md`、110 条 case。
