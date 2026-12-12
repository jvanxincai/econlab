# econlab Agent 评测集（110 条）

这是随 Git 仓库一起交付的评测资产。思路来自三个参考来源：

- **daimax-appbench**：分层样本集、`dataset → case → step` 的可审计结构、权重/阈值集中在 `rules.py`、硬伤失败强制 0 分。
- **Demystifying evals for AI agents**：任务/试验/评分器/轨迹/结果分离；正负例平衡；优先评 outcome 而非路径；`pass@k` 与 `pass^k`；分数低先读轨迹再调优。
- **中文改写评测实践**：四维度成对比较，不用 BLEU/ROUGE 判改写质量；偏置审计。

## 1. 目录

```
tests/benchmark/
├── rules.py                # 权重、阈值、容差、罚分（单一真相源）
├── graders.py              # 8 个评分器
├── make_cases.py           # 生成 110 条 case（可重建参考章节与结果快照）
├── run_eval.py             # 真实跑评测 + 出报告
├── cases/
│   ├── empirical.jsonl     # E001–E060
│   └── text.jsonl          # T001–T050（T041–T050 为 B 定位专业性负例）
├── references/
│   ├── reference_sections.json  # 真实 run 的参考章节（不是手写样例）
│   ├── truth_snapshot.json      # 真值快照：区分"引用真值"与"编造数字"
│   ├── results_snapshot/        # 结果文件快照：validate 与 trial 看到同一套支撑数字
│   └── run_meta.json            # 快照来源 run 记录
└── reports/latest/         # 运行产物，不入库
```

## 2. 每条 case 的三类标注

对应 RAG 式评测要求：

| 要求 | econlab 里的字段 | 含义 |
|---|---|---|
| 预期答案 | `expected.answer` | 应报告的文字结论与数字 |
| 预期文档 ID | `expected.result_ids` | 结果 JSON 文件，如 `T3_g1a.json` |
| 预期分块 ID | `expected.term_ids` | 结果 JSON 里的系数行 / 行式文件伪分块，如 `key`、`ES_p3`、`y` |

另外还有 `should_pass`（正负例）、`defect`（负例缺陷类型）、`rubric`（文本四维）、
`reference_solution`（已知能通过的参考解）和 `source_of_truth`（金标来源）。

负例不是"坏数据"，而是**故意写错的标注或文案**：正例测生成质量，负例测系统能否拒绝。
两者各 50 条（正 50 / 负 60），避免只优化出"什么都说通过"的生成器。

### empirical 60 条的模块覆盖（30 正 + 30 负）

T1 描述统计 ×5 · T2 基准四列 ×8 · T3_g 异质性六列 ×10 · T4 稳健性含 2SLS ×9 ·
T6a/T6s 中介三步法+检验表（含 a×b 多跳勾稽）×9 · T7 DID 静态 ×5 · T8 事件研究 ×5 ·
T9 替换因变量 ×5 · F2 置换检验 ×1。
负例缺陷：wrong_coef 8 · wrong_n 5 · wrong_answer 5 · missing_doc 5（指向真实 run
中不存在的旧表名）· wrong_term 5 · near_miss_doc 2（T9_v1↔T9_v7、T2_c1↔T2_c4 兄弟文件陷阱）。

### 专业性负例（T041–T050，B 定位）

在真实参考章节上追加一段缺陷文案，测文本门禁能否抓住文字质量改造中清理过的缺陷：

| defect | 缺陷 | 对应门禁检查 |
|---|---|---|
| `placeholder` | 占位符残留（"若干家庭构成的面板"） | `no_placeholder` |
| `defense` | 辩护口吻（"这不是妥协"） | `no_banned_phrases` |
| `engineering` | 工程贡献当学术贡献（"数据哈希/反查"） | `no_banned_phrases` |
| `orphan_citation` | 孤儿引用（人名不在文末文献表） | `no_orphan_cite` |
| `number_conflict` | 数字打架（同一量两个值） | `numbers_supported` |
| `causal_overreach` | 因果越界（无识别却用因果词） | `no_causal_overreach`（按例开） |
| `truth_talk` | 真值叙事越界 | `no_truth_talk`（按例开） |
| `listing` | 报菜名式文献罗列 | `no_listing`（按例开） |
| `cliche` | 套话（"值得注意的是…具有重要意义"） | `no_banned_phrases` |
| `mech_causal` | 机制份额归因越界 | `no_causal_overreach`（按例开） |

恒开检查（占位符/禁用词/孤儿引用/数字支撑）作用于全部 50 条文本 case，
正例能过说明参考章节本身干净；按例开关（因果/真值/报菜名）只在声明禁止的 case 上评，
因为固定 DID 基准里因果表述与真值叙事是合法的。

数字支撑规则：结果文件里的数、真值本身、同一文件内两数之差（组间均值差）、
估计−真值偏差都算合法；跨文件任意两数之差不放行，否则冲突数字抓不住。

## 3. 运行

```bash
# 主环境 Python：写作层需要 matplotlib，分析环境只跑估计
.venv/Scripts/python.exe tests/benchmark/run_eval.py --validate   # 先验证 grader
.venv/Scripts/python.exe tests/benchmark/run_eval.py --trials 3   # 确定性生成 + 模型评审
.venv/Scripts/python.exe tests/benchmark/run_eval.py --llm-write --trials 3  # 生成层也用模型
```

`--llm-write` 让大模型现场重写 8 个章节（temperature 默认 0.7，`EVAL_GEN_TEMPERATURE` 可调），
正例文本题的候选文本由模型重写该 case 自己的 `source_text`（保证必含数字来源一致），
负例保留固定缺陷文案以测试门禁。产物写到 `reports/llm_write/` 与
`docs/eval-report-llm-write.md`，不影响确定性基线报告。对比两种模式可看生成随机性
是否让 pass@1 与 pass^k 分离。

每轮使用独立临时目录，真实执行 `make_data → estimate_generic → build_paper`（面板通用
流水线，与参考快照同一条确定性链路）；`--fx-trial` 回退旧 fx 固定协议路径。
`--validate` 用参考快照验证评分器本身，不跑 agent；任何方向错判都会退出码 1。

> 2026-12-07 重建：测试集改为以真实 run（`runs/20261207-174200`）的 35 个结果文件为
> 数据源，60 条经验题按全模块面铺开（描述统计/基准/异质性/稳健性+2SLS/中介/事件研究/
> 置换检验），消灭了旧版「37 条问同一个系数」的偏科；评分器支持行式结果文件与多跳勾稽。
> 问题与修正全记录见 [docs/eval-rebuild-log.md](../../docs/eval-rebuild-log.md)。

真实 LLM judge **默认开启**：改写质量（成对比较）由模型按四个维度打分， winner 由维度总分决定，
并做 A/B 位置随机化；报告里标注 `llm:<model>`。默认走 DeepSeek OpenAI 兼容端点（最省模型 deepseek-flash），可用环境变量覆盖：

```bash
EVAL_LLM_BASE_URL=https://.../v1 EVAL_LLM_MODEL=... EVAL_LLM_API_KEY=... \
  .venv/Scripts/python.exe tests/benchmark/run_eval.py --trials 3
# 关闭模型评审、回退确定性代理：
.venv/Scripts/python.exe tests/benchmark/run_eval.py --trials 3 --no-llm
```

检索、数值、结构、忠实度、硬伤门禁是事实核对，继续用代码评分器；实测模型会把合法派生数字
（如 21.3%、0.004）误判为编造，所以不让模型判事实。`--validate` 始终用确定性路径校准评分器。

## 4. 八个指标与口径

| # | 指标 | 层 | 统计范围 |
|---|---|---|---|
| 1 | Result Hit Rate | 检索 | 正例实证 30 |
| 2 | Term Hit Rate | 检索 | 正例实证 30 |
| 3 | Numeric Exactness | 检索 | 正例实证 30 |
| 4 | Claim Traceability | 上下文 | 正例实证 30 |
| 5 | Gate Pass Rate | 生成 | 全部 100（负例反转 = 正确拒绝） |
| 6 | Structure Compliance | 生成 | 正例 50 |
| 7 | Faithfulness | 上下文 | 正例 50 |
| 8 | Rewrite Quality (pairwise) | 生成 | 正例文本 20 |

**质量类指标只统计正例**：负例里的"预期答案"是故意写错的，不能把正确拒绝反向算成检索失败。
硬伤门禁失败的正例直接记 0，不会被其它维度均分稀释。

总分 = 证据层 4 项 × 15% + 文本层 4 项 × 10%。`pass@1` 看首次成功率，
`pass^k` 看 k 次都成功的稳定性；默认确定性生成下两者接近，`--llm-write` 下会分离。

## 5. 结果不理想时怎么调

按顺序排查，不要一上来改 prompt：

| 症状 | 优先归因 | 旋钮 |
|---|---|---|
| Result Hit 低 | 估计脚本没跑全 / 表名映射错 | 组件清单、table_id 映射 |
| Term Hit 低 | 变量被固定效应吸收 / 别名没解析 | term spec、alias 表 |
| Numeric Exact 低 | 库版本漂移或容差过紧 | pyfixest 必须 0.21.0；再调容差 |
| Claim Trace 低 | 正文数字与结果 JSON 脱钩 | 写作层数字来源、表格是否引用该系数 |
| Gate 低 | 批注残留 / 编造引用 / 数字不一致 | 确定性门禁优先于 prompt |
| Structure 低 | 章节拼接缺失 | 写作模板 |
| Faithfulness 低 | 无证据数字 | 结果 JSON 对照与 must_not_include |
| Rewrite 低 / bias 高 | 评审偏长度或位置 | 随机化 A/B、换评审、加 Unknown 选项 |

纪律：一次只动一个旋钮；`v1_gate` 调参、`v2_depth` 留出验证；稳定 `pass^k > 0.95`
的 case 可"毕业"为回归集进 CI。分数到 100% 后该 suite 只能防回归，需补更难 case。

## 6. 当前局限

- 改写质量默认由真实模型评审（成对比较 + A/B 随机化），`--no-llm` 回退确定性代理。
- 默认生成层确定性，因此 pass@1 与 pass^k 接近；`--llm-write` 接模型生成后两者会分离
  （2026-12-07 实测：pass@1 0.9364 / pass^k 0.8909，LLM 批注残留被门禁抓住）。
- 数据源当前为一份真实演示 run 的产物（面板通用流水线，35 个结果文件）；分位数回归、
  平方项、子样本、加权等稳健性选项尚未勾选，第二份数据源与上传路径待纳入。
