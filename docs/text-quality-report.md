# 文字质量改造实施报告（B 定位）

> 实施日期：2026-12-07。方案见 `docs/text-quality-plan.md`。
> 结论：10 条现场缺陷中，4 条硬伤全部消除，6 条专业性问题结构性改善；全量测试 140 passed。

## 1. 定位决策

用户选择 **B：仿真标准实证论文**，并附加两项要求：
- 数据来源自动切换（合成面板 vs 用户上传）；
- 首页显著位置标注"演示数据"。

一个明确的边界：固定 DID 基准论文（`manuscript.py`，`has_truth=True`）本身是方法学 benchmark，
保留"与真值对照"叙事；B 定位只作用于通用面板论文（`manuscript_generic.py`）与用户实测场景。

## 2. 改了什么

### 新增模块 `src/econlab/writing/`
| 文件 | 职责 | 借鉴来源 |
|---|---|---|
| `contracts.py` | 保真契约单一真相源：锁定区抽取、主张强度词表、禁用词表、来源策略、缺口链标记 | Lugas、academic-writing-assistant、econ-polish |
| `guard.py` | 确定性门禁：占位符/数字一致/引用配对/因果越界/套话/演示标注 | Lugas guard、AWA fidelity_check |
| `writer.py` | B 定位分章节 LLM 改写：保真比对（数字+LaTeX 命令）、失败回退、改动台账 | econ-polish 分章 prompt、sci-introduction |
| `integrate.py` | 切章节 → 改写 → 写回 → 门禁，串成 `enhance()` | — |

### 修改的现有文件
- `scripts/build_paper.py`：compose 后、编译前调用 `enhance()`；`ECONLAB_NO_LLM_WRITE=1` 可关改写。
- `src/econlab/pipeline.py`：`common_env` 显式透传 `LLM_API_KEY` 等密钥——否则网页子进程拿不到密钥、写作层静默回退。
- `src/econlab/study.py`：`Study.tagline` 合成数据显示"演示数据"标注。
- `src/econlab/report/manuscript_generic.py`：
  - 数据节来源句按来源切换（合成面板 / 作者整理）；
  - 首页 tagline 用来源策略；
  - 文献述评重写为缺口链结构，5 处作者年份引用改为规范的 `\cite{}`，补 Baron & Kenny (1986) 文献；
  - 引言贡献第三点从"数字可反查"改为"区分条件相关与因果识别"。
- `tests/test_journal_style.py`：更新 `_outline` 测试（顺带修了章节超 10 个时 `CN_NUM` 越界的既有 bug）。

## 3. 现场缺陷逐条验收

| 编号 | 缺陷 | 处理 | 结果 |
|---|---|---|---|
| H1 | 占位符「若干家庭构成的面板」 | guard 拦截 + 来源句重写 | 消除（门禁 0 high） |
| H2 | 系数 0.193 vs 0.180 打架 | guard 数字一致性检查（含派生数识别，避免误伤描述统计） | 消除 |
| H3 | 作者年份引用无 `\cite` | 5 处改 `\cite{}`，补 bibitem，guard 引用配对检查 | 消除 |
| H4 | 作者名被 LaTeX 命令切开 | 改写时命令保真比对 | 消除 |
| P1 | 综述报菜名 | 重写为"识别→推断→证据评价"缺口链 | 结构性改善 |
| P2 | 无证据空断言 | 缺口链每段带 `\cite` | 改善 |
| P3 | 工程贡献当学术贡献 | 引言贡献改为知识发现 + guard 禁用词 | 消除 |
| P4 | 辩护口吻 | writer prompt 禁止 + guard 词表 | 改善 |
| P5 | 因果越界 | 主张强度词表 + DID/IV 识别检查 + 中介假设提示 | 结构性改善 |
| P6 | 摘要堆数字 | writer 分章节 prompt 控制 | 改善（LLM 改写生效时） |

## 4. 真实验证数据

### 确定性门禁（实测 run `20261207-171858`，无 LLM）
```
[writing] llm=False 改写 0 节, 门禁=PASS (high=0)
```
产物核验：
- 首页 `\author{... \small 演示数据：本文使用合成面板，结论用于展示估计流程}` ✓
- 数据节"本文使用按已知数据生成过程构造的合成面板..."（仅此一处）✓
- 工程贡献词残留：0 ✓
- `\cite{}` 引用：5 处 ✓
- 缺口链标记："不同环节尚存缺口""本文的设定正是对这些缺口逐一回应" ✓

### 网页链路端到端（API 触发 run `20261207-174200`）
```
[writing] llm=True ... 门禁=PASS (high=0)
revision_journal: used_llm=true, model=deepseek-ai/DeepSeek-V3.2
  摘要        changed=false  LaTeX 命令被改动，回退
  引言        changed=true   LLM 改写并保真通过
  文献述评    changed=true   LLM 改写并保真通过
  结论与政策含义 changed=true LLM 改写并保真通过
quality_report: ok=true, high=0, medium=0, low=0
```
改写后的引言示例（真实输出）：
> "合作研发与创新质量之间的关联是理解创新体系运行与评估相关政策效果的关键经验议题。
> 然而，由于合作研发行为并非随机发生，简单的相关性分析极易受到可观测及不可观测因素的
> 系统性干扰，其结论难以作为可靠的经验依据……"

比原模板的"是理解相关经济现象与评估相关政策效果的重要经验问题"更具体、逻辑更严密。

### 测试
- 新增 `tests/test_writing_guard.py`（10 条）：每条对应一个现场真实缺陷，全部通过。
- 新增 `tests/test_writing_integration.py`（6 条）：来源切换、演示标注、章节切分、数字保真。
- 全量：`140 passed`（原 124 + 新 16）。

## 5. 已知边界与后续

1. **LaTeX 编译失败**：本机 PATH 无 `xelatex/latexmk`，PDF 无法生成——这是既有环境问题，
   与本次改造无关。网页 run 因 compile 门禁失败标记为 failed，但写作层与质量门禁均通过。
   需要 PDF 时要安装 TeX Live（xeLaTeX）并加入 PATH。
2. **LLM 改写有回退率**：端到端测试中 4 节改写 3 节成功、1 节（摘要）因 LaTeX 命令被模型改动
   而回退。这是保真机制的刻意设计——宁可回退也不让数字/命令被破坏。temperature 默认 0.5，
   可用 `EVAL_GEN_TEMPERATURE` 调整。
3. **零新增依赖**：writer 用标准库 `urllib`（禁用系统代理），因为 compose 子进程跑在 analysis
   环境（无 httpx）。
4. **演示数据不可伪装**：合成数据必须有"演示数据"标注，这是学术诚信护栏，不可关闭。
5. **固定 DID 基准保留真值叙事**：它是方法学 benchmark，不属于 B 定位的改写对象。

## 6. 复现

```bash
# 确定性门禁（不调用 LLM）
ECONLAB_NO_LLM_WRITE=1 PYTHONPATH=src .venv/Scripts/python.exe \
  scripts/build_paper.py --results runs/<id>/results --out runs/<id>/paper \
  --study runs/<id>/study.json --design runs/<id>/design.json

# 带 LLM 改写：去掉上面的环境变量即可（需 LLM_API_KEY）
# 测试
PYTHONPATH=src .venv/Scripts/python.exe -m pytest -q
```

## 补充：阶段 4 专业性负例落地（12-07 18:40）

方案阶段 4 承诺的「10–15 条专业性/逻辑性负例」已全部落进评测集：

- 测试集从 100 条扩到 **110 条**：`cases/text.jsonl` 新增 T041–T050 十条专业性负例
  （占位符 / 辩护口吻 / 工程贡献 / 孤儿引用 / 数字冲突 / 因果越界 / 真值叙事 / 报菜名 / 套话 / 机制归因越界）。
- 固定版 `manuscript.py` 同步清理（此前只清了 generic 版）：辩护口吻「这不是妥协」、
  工程贡献「数据哈希/反查」、占位符回退「若干家庭构成的面板」（`study.py`）、
  两处作者年份引用改 `\cite`。
- 参考章节用清理后的代码重建；新增 `truth_snapshot.json` 与 `results_snapshot/`，
  保证 `--validate` 与真实 trial 下评分器看到同一套支撑数字。
- 评测器文本门禁新增恒开检查（占位符/禁用词/孤儿引用/数字支撑）与按例开关检查
  （因果越界/真值叙事/报菜名），规则细节见 `tests/benchmark/README.md`。

验证：`--validate` **110/110 方向正确**；真实 trial 一轮 **overall 1.0、失败 0**
（中途发现并修复两处真问题：差值许可过宽会漏检冲突数字、快照缺失会让 validate 误伤正例）；
全量 pytest **140 passed**。
