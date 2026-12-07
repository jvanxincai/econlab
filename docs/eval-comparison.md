# 评测模式对比：确定性生成 vs 大模型生成

同一套 100 条测试集、同一个模型评审、同样跑三轮，唯一差别是生成层。

| | 确定性生成（默认） | 大模型生成（`--llm-write`） |
|---|---|---|
| 总分 | 99.0 / 100 | 94.5 / 100 |
| pass@1 | 100% | 94% |
| pass³ | 100% | **87%** |
| 失败 case | 0 | 9 |
| 改写质量（模型成对评） | 100% | 55.8% |
| 结构合规 | 100% | 99% |
| 文本忠实度 | 90% | 90% |
| 检索 4 项 | 100% | 100% |
| 硬伤门禁 | 100% | 100% |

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
- **改写质量从 100% 降到 55.8%**：这才是真实信号。确定性模式下候选文本来自模板、
  参照文本是故意埋缺陷的版本，模型评审每次都判候选赢；生成模式下两版都是模型改写，
  质量接近，评审会在 candidate / reference / tie 之间摇摆——这就是 pass@1 与 pass^k
  分离的直接来源（11 条 case 的分数在三轮间变化）。
- **结构合规 99%、忠实度 90%**：偶有一轮模型漏写某个数字或句式偏口语，但不构成硬伤。
- **pass@1 94% vs pass³ 87%**：单次成功率尚可，但要求三轮全过的稳定性只有 87%。
  这 7 个百分点的差就是「随机生成的方差成本」，是确定性基线看不到的。

## 调优顺序（分数低时）

1. 先看 `docs/eval-report-llm-write.md` 的失败 case 与每轮证据（`reports/llm_write/cases.jsonl`）。
2. 区分是**生成缺陷**（数字漏写、句式口语）还是**评审噪声**（两版接近时来回判）。
   本轮 11 条波动 case 主要来自后者，不是生成器变差。
3. 评审噪声：降低 temperature、增加维度细则、或引入第三个 judge 投票；不要把噪声当缺陷去改 prompt。
4. 生成缺陷：在写作 prompt 里强化数字保留约束；`must_include` 是硬伤门禁，失败直接 0 分。
5. 检索层若掉分才去查估计脚本、table_id 映射、pyfixest 版本——本轮不涉及。

## 复现

```bash
.venv/Scripts/python.exe tests/benchmark/run_eval.py --validate
.venv/Scripts/python.exe tests/benchmark/run_eval.py --trials 3
.venv/Scripts/python.exe tests/benchmark/run_eval.py --llm-write --trials 3
```
