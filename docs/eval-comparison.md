# 评测模式对比：确定性生成 vs 大模型生成

同一套 110 条测试集、同一个模型评审、各跑 1 轮（入库报告的真实口径），唯一差别是生成层。
数字以入库报告 `docs/eval-report.md` 与 `docs/eval-report-llm-write.md` 为准；
本地运行产物 `tests/benchmark/reports/*/summary.json` 可用文末命令重新生成。

| | 确定性生成（默认） | 大模型生成（`--llm-write`） |
|---|---|---|
| 总分 | 100.0 / 100 | 97.1 / 100 |
| pass@1 | 100% | 95.45% |
| pass^k（k=1，与 pass@1 相同） | 100% | 95.45% |
| 失败 case | 0 | 5 |
| 改写质量（模型成对评） | 100% | 72.5% |
| 结构合规 | 100% | 98.5% |
| 文本忠实度 | 100% | 100% |
| 检索 4 项 | 100% | 100% |
| 硬伤门禁 | 100% | 100% |

> 口径说明：入库的两份报告都是 **1 轮**运行，因此 pass@1 与 pass^k 数值相同。
> 要观察两者分离，按文末命令用 `--trials 3` 重跑；分轮明细写入不入库的 `reports/*/cases.jsonl`。

## 这次为什么要接生成层

上一版只有评审用模型，生成是确定性模板，三轮输出逐字相同，所以 pass@1 与 pass^k
必然相等——那只测了「评分器」，没测「随机生成下的稳定性」。按 Demystifying evals
for AI agents 的做法，接入采样生成后，两个指标才会分离，评测才有意义。

## 实现

- `tests/benchmark/llm_writer.py`：模型现场重写 8 个章节，temperature 默认 0.7
  （`EVAL_GEN_TEMPERATURE` 可调），并行请求。
- 正例文本题：候选文本改为模型重写该 case 自己的 `source_text`，保证必含数字同源。
- 负例文本题：保留固定缺陷文案，继续测试门禁能否抓错。
- 两份产物互不覆盖：确定性写 `reports/latest/` 与 `docs/eval-report.md`；
  生成式写 `reports/llm_write/` 与 `docs/eval-report-llm-write.md`。

## 结果怎么读

- **检索层仍是 100%**：估计数值来自固定协议、结果文件由代码生成，与写作随机性无关。
  这套指标测的是「定位与精确匹配」，本来就不该被语言采样影响。
- **改写质量从 100% 降到 72.5%**：这才是真实信号。确定性模式下候选文本来自模板、
  参照文本是故意埋缺陷的版本，模型评审每次都判候选赢；生成模式下两版都是模型改写，
  质量接近，评审会在 candidate / reference / tie 之间摇摆——入库这轮的 5 条失败
  全部来自这一项，而非数字错误。
- **结构合规 98.5%、忠实度 100%**：偶有模型句式偏口语，但不构成硬伤；必含数字一项不丢。
- **pass@1 95.45%**：这是当前 1 轮的真实单次成功率。接采样生成的目的正是让 pass@1
  与 pass^k 在 `--trials 3` 下分离，量化「随机生成的方差成本」——确定性基线看不到这一项。

## 调优顺序（分数低时）

1. 先看 `docs/eval-report-llm-write.md` 的失败 case 与每轮证据（`reports/llm_write/cases.jsonl`）。
2. 区分是**生成缺陷**（数字漏写、句式口语）还是**评审噪声**（两版接近时来回判）。
   本轮 5 条失败 case 全部来自后者，不是生成器变差。
3. 评审噪声：降低 temperature、增加维度细则、或引入第三个 judge 投票；不要把噪声当缺陷去改 prompt。
4. 生成缺陷：在写作 prompt 里强化数字保留约束；`must_include` 是硬伤门禁，失败直接 0 分。
5. 检索层若掉分才去查估计脚本、table_id 映射、pyfixest 版本——本轮不涉及。

## 复现

```bash
.venv/Scripts/python.exe tests/benchmark/run_eval.py --validate
.venv/Scripts/python.exe tests/benchmark/run_eval.py --trials 3
.venv/Scripts/python.exe tests/benchmark/run_eval.py --llm-write --trials 3
```
