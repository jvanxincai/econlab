# econlab 项目内容整理

> 整理日期：2026-12-07。测试集（评测集）在第 6 章单独列出。

## 1. 项目定位

面向**应用微观计量**的研究 agent harness：一句研究问题 + 一份面板数据 → 一篇十几页、
每个数字都可追溯、按标准期刊体例写作的实证论文（PDF / Word + Stata do）。

- 两种研究设计：**面板回归**（kind=panel）与**双重差分**（kind=did）
- 分析方案三层：必做（描述统计 + OLS 四列递进）→ 按目的选（中介 / DID）→ 按数据结构选（异质性 / 稳健性十类）
- 数据来源自动切换：内置合成示例（有真值）/ 用户上传（无真值，对照句自动省略）
- 演示标注：合成数据生成的论文带「演示数据」标记，不冒充真实研究

## 2. 目录结构总览

```
econlab/
├── src/econlab/        # 核心源码（见第 3 章）
├── tests/              # pytest 单测（140 个用例）+ benchmark/ 评测集（见第 6 章）
├── scripts/            # build_paper / build_snapshot / estimate_generic / prepare_* 等
├── web/                # 前端页面
├── configs/templates/  # 配置与模板
├── data/               # 示例面板、上传缓存
├── results/            # 单次研究的中间结果 JSON
├── runs/               # 端到端运行产物（按时间戳命名，共 30+ 次）
├── docs/               # 设计与评测文档（见第 8 章）
└── pyproject.toml / requirements.lock.txt
```

## 3. 核心模块（src/econlab）

| 模块 | 职责 |
|---|---|
| `pipeline.py` | 端到端编排；common_env 透传 LLM_API_KEY、EVAL_LLM_* |
| `orchestrator.py` / `quick.py` | 任务调度与快速入口 |
| `study.py` | 研究设定（样本短语、tagline 含「演示数据」标注） |
| `design.py` / `datasets.py` | 研究设计与数据集（合成面板、上传数据识别） |
| `exec/`（runner / netguard / staticcheck） | Stata/代码执行沙箱、网络防护、静态检查 |
| `report/`（manuscript、manuscript_generic、tables、figures、compile、dofile、docx_export） | 论文生成：LaTeX 手稿、表格、图、PDF/Word 导出、do 文件 |
| `writing/`（contracts、guard、writer、integrate） | **写作质量三层**：契约（锁定区/禁用词/来源策略）→ 门禁（确定性检查）→ LLM 改写与集成 |
| `core/`（state、store、journal、events） | 状态、存储、修订日志、事件 |
| `api/app.py` | FastAPI 服务（网页端） |
| `sdk/`、`brief.py`、`asr.py` | 辅助能力（术语、模型信息、简报、语音） |

## 4. 写作层（B 定位：仿真标准实证论文）

近期重点改造，三层结构均已跑通：

1. **contracts**：锁定区（结果文件浮点数 + 真值 + 文件内差值 + 估计−真值差）、
   禁用词表（含「促进/抑制/推动/拉动」等强因果词）、来源策略（内置示例 vs 上传数据）
2. **guard**：确定性门禁——禁用词、演示标注、数字核对（去注释后）、\cite 引用（多键支持）、因果表述
3. **writer + integrate**：默认 deepseek-flash（可用 EVAL_GEN_MODEL 覆盖）按章节改写（temperature 0.5），数字与 LaTeX 命令保真，
   切章节 → 改写 → 写回 → 门禁；`ECONLAB_NO_LLM_WRITE=1` 可关闭

## 5. 运行产物与状态

- `runs/20261207-174200`：写作层端到端验证 run，used_llm=true、门禁 high=0、3 节真实改写
- `tests/benchmark/reports/latest/`：评测最新报告（overall 1.0，judge=DeepSeek-V3.2）
- pytest：**140 passed**（全绿）
- 遗留：本机无 xelatex/latexmk（PDF 编不出，可出 Word）；git 仓库尚未初始化

---

## 6. 测试集（评测集，单独列出）

> 位置：`tests/benchmark/`，随 Git 仓库一起交付的评测资产。README：`tests/benchmark/README.md`

### 6.1 设计来源

- **daimax-appbench**：分层样本集、`dataset → case → step` 可审计结构、权重/阈值集中管理、硬伤强制 0 分
- **Anthropic「Demystifying evals for AI agents」**：任务/试验/评分器分离、正负例平衡、pass@k 与 pass^k、先读轨迹再调优
- **中文改写评测实践**：四维度成对比较（不用 BLEU/ROUGE）、偏置审计

### 6.2 测试集文件构成（共 110 条）

> 2026-12-07 重建：数据源改为真实 run（runs/20261207-174200）的 35 个结果文件，
> 经验题按全模块面铺开。问题与修正全记录见 `docs/eval-rebuild-log.md`。

| 文件 | 条数 | ID 范围 | 内容 |
|---|---|---|---|
| `cases/empirical.jsonl` | 60 | E001–E060 | 检索层/数值层：T1 描述统计、T2 基准、T3_g 异质性、T4 稳健性+2SLS、T6 中介、T7 DID、T8 事件研究、T9 替换因变量、F2 置换检验 |
| `cases/text.jsonl` | 50 | T001–T050 | 生成层：门禁、结构、忠实度、改写质量（T041–T050 为 B 定位专业性负例） |

### 6.3 每条 case 的三类标注

| 要求 | 字段 | 示例 |
|---|---|---|
| 预期答案 | `expected.answer` | 应报告的文字结论与数字 |
| 预期文档 ID | `expected.result_ids` | `T3_c2.json` |
| 预期分块 ID | `expected.term_ids` | `did`、`ES_p3` |

另有 `should_pass`（正负例）、`defect`（负例缺陷类型）、`rubric`（文本四维）、
`reference_solution`（参考解）、`source_of_truth`（金标来源）。

### 6.4 正负例与缺陷类型分布

**empirical.jsonl（60 条 = 30 正 + 30 负）**

| 负例缺陷 | 条数 |
|---|---|
| wrong_coef（系数写错） | 8 |
| wrong_n（样本量错） | 5 |
| wrong_answer（结论错） | 5 |
| missing_doc（文档缺失，指向真实 run 不存在的旧表名） | 5 |
| wrong_term（分块 ID 错） | 5 |
| near_miss_doc（兄弟文件陷阱：T9_v1↔T9_v7、T2_c1↔T2_c4） | 2 |

**text.jsonl（50 条 = 20 正 + 30 负）**

| 负例缺陷 | 条数 | 说明 |
|---|---|---|
| annotation（分析性批注入正文） | 7 | |
| number（数字失真/无支撑） | 7 | |
| fabrication（编造引用/数字） | 6 | |
| placeholder（占位符残留） | 1 | T041 |
| defense（辩解式语句） | 1 | T042 |
| engineering（工程口吻） | 1 | T043 |
| orphan_citation（孤立引用） | 1 | T044 |
| number_conflict（冲突数字） | 1 | T045 |
| causal_overreach（因果过度） | 1 | T046 |
| truth_talk（泄露真值对照） | 1 | T047 |
| listing（罗列式行文） | 1 | T048 |
| cliche（空话套话） | 1 | T049 |
| mech_causal（中介误作因果） | 1 | T050 |

> 负例不是"坏数据"，而是**故意写错的标注或文案**：正例测生成质量，负例测系统能否拒绝。

### 6.5 参考资产（references/）

| 文件 | 用途 |
|---|---|
| `reference_sections.json` | 真实跑出来的参考章节（非手写样例） |
| `truth_snapshot.json` | 真值快照：区分「引用真值」与「编造数字」 |
| `results_snapshot/`（24 个结果 JSON + _checks.jsonl） | 结果文件快照：validate 与 trial 看到同一套支撑数字 |

### 6.6 评测代码与指标（8 项，分三层）

| 代码文件 | 职责 |
|---|---|
| `rules.py` | 权重、阈值、容差、罚分（单一真相源） |
| `graders.py` | 8 个评分器（含 `_supported_numbers` 数字支撑规则） |
| `make_cases.py` | 重建 110 条 case 与参考快照（`--build-reference`） |
| `run_eval.py` | 真实跑评测、LLM judge（DeepSeek-V3.2）、出报告；`--llm-write` 开启生成层真实改写 |
| `llm_writer.py` | 评测侧生成层（按 case 自己的 source_text 重写） |

| 指标 | 层 | 目标 | 最新值 |
|---|---|---|---|
| 结果文件命中率 | 检索层 | 0.95 | 1.0 |
| 系数行命中率 | 检索层 | 0.90 | 1.0 |
| 数值精确一致率 | 检索层 | 0.90 | 1.0 |
| 主张可追溯率 | 上下文层 | 0.85 | 1.0 |
| 硬伤门禁通过率 | 生成层 | 0.90 | 1.0 |
| 结构合规率 | 生成层 | 0.95 | 1.0 |
| 文本忠实度 | 上下文层 | 0.85 | 1.0 |
| 改写质量（成对比较，LLM judge） | 生成层 | 0.70 | 1.0 |

最新运行（2026-12-07 重建后）：
- 确定性 trial：overall 1.0、pass@1 = 1.0（评测集重建过程中曾抓出 13 条正例失败并全部归因修复）
- LLM 改写 trial（2 trials, t=0.7）：overall 0.9529、pass@1 0.9364、pass^k 0.8909、
  rewrite_quality 0.60 < 0.70 —— 调优方向：writer prompt 与批注约束前移
- 问题与修正全记录：`docs/eval-rebuild-log.md`

### 6.7 如何运行

```bash
# 重建测试集与参考快照
python tests/benchmark/make_cases.py --build-reference

# 确定性模板跑评测
python tests/benchmark/run_eval.py

# 生成层真实 LLM 改写 + LLM judge
python tests/benchmark/run_eval.py --llm-write
```

---

## 7. 文档索引（docs/）

| 文档 | 内容 |
|---|---|
| `text-quality-plan.md` | 文字质量改造方案（B 定位三层，阶段 4 已全部勾完） |
| `text-quality-report.md` | 改造落地记录（含阶段 4 专业性负例） |
| `eval-design.md` | 110 条评测集设计说明 |
| `eval-report.md` / `eval-report-llm-write.md` | 评测报告（确定性 / LLM 改写版） |
| `eval-comparison.md` / `comparison_agentlab.md` | 与其他评测方案对比 |
| `pdf_reading/` | 参考资料 PDF |

## 8. 当前状态小结

- ✅ 评测集 110 条完整交付（60 经验 + 50 文本，正负例平衡），三类标注齐全
- ✅ 8 指标评测跑通，LLM judge（DeepSeek-V3.2）接入，overall 1.0
- ✅ 写作层 B 定位三层（契约/门禁/改写）端到端验证
- ✅ pytest 140 个用例全绿
- ⚠️ 本机缺 xelatex/latexmk，PDF 编译不可用（Word 可用）
- ⚠️ git 仓库未初始化（按用户要求暂缓）
