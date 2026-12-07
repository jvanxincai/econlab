# 评测集重建记录：发现的问题与修正（2026-12-07）

本文档按用户要求，完整记录本轮评测集重建过程中**发现的问题、根因与修正**。
重建动机来自用户三点批评：①实证模块很多部分没被测到；②数量够但质量差；③最初
三条要求（daimax-appbench / Anthropic evals / 真实跑评测 + 调优）没有认真落实。

## 1. 覆盖盘点发现的问题（重建前）

| # | 问题 | 证据 |
|---|---|---|
| P1 | **评测跑的不是真实模块** | 评测用自造快照（T3_c1–c4、T5、T6_c1–c6），真实 run 产物是 T3_g1a–g3b、T4_c1–c7、T9_v1–v7——考卷和考生学的东西对不上 |
| P2 | **同质重复，偏科严重** | 60 条经验题里 37 条问同一个 `did` 系数；T1 描述统计、异质性、稳健性、2SLS、中介检验表、置换检验全部 0 覆盖 |
| P3 | **正例评分同义反复** | 检索层拿预期 ID 对参考快照，而快照就从预期生成——分数恒 1.0，杀死了「调优信号」 |
| P4 | **单一数据源** | 110 条全部出自一份 fx/hdfe_two_way 合成 DID 面板，考不出泛化 |
| P5 | **行式产物无法评测** | T1/T6s/F2 没有 `terms` 键，评分器直接失明 |

## 2. 重建内容

1. **换考卷**：`make_cases.py --from-run` 以真实 run（runs/20261207-174200）的 35 个
   结果文件原样入快照，章节从该 run 的 paper/main.tex 切节；fx 固定协议路径保留为
   `--from-fx` 回退。
2. **按模块铺开**（empirical 60 = 30 正 + 30 负）：
   T1 描述统计 ×5、T2 基准 ×8、T3_g 异质性六列 ×10、T4 稳健性（含 2SLS）×9、
   T6a/T6s 中介三步法+检验表 ×9（含 a×b 多跳勾稽）、T7 DID ×5、T8 事件研究 ×5、
   T9 替换因变量 ×5、F2 置换检验 ×1、另有 5 条 missing_doc 指向真实 run 中不存在的
   旧表名（T3_c2、T4_c8、T6a_s9 等）。
   负例缺陷分布：wrong_coef 8、wrong_n 5、wrong_answer 5、missing_doc 5、
   wrong_term 5、**near_miss_doc 2**（T9_v1↔T9_v7、T2_c1↔T2_c4 兄弟文件陷阱）。
3. **trial 真跑流水线**：`run_eval.run_trial` 改为真实执行
   make_data（固定种子）→ estimate_generic → build_paper，与快照同一条确定性链路；
   估计层回归（系数漂移、文件缺失）会让正例真实掉分。
4. **评分器泛化**（graders.py）：
   - `terms_of()`：行式文件按行合成伪分块（T1 按变量代码、T6s 按中介名、F2 按行号）
   - `numeric_exact`：values 任意数值键可查（mean/sd/diff/t/sobel_z/boot_ci/n_clusters…）
   - `claim_traceability`：支撑集扩为全部 result_ids 联合（多跳勾稽可跨文件取证），
     并加**呈现粒度容忍**（见 F3）
   - `term_hit`：多跳 case 按 specs↔terms 位置配对逐文件检查
   - `_structural_ok`：行式文件（无 terms、有 rows）结构同样合格

## 3. 重建过程中评测集自己抓出的问题（F 系列）

这些是 `--validate` / 首轮真实 trial 暴露的，全部已修：

| # | 现象 | 根因 | 修正 |
|---|---|---|---|
| F1 | T1/F2 正例 `json_shape` 误判失败 | 结构检查硬性要求 `terms` 键 | `_structural_ok` 接受行式文件 |
| F2 | 中介多跳 case term_hit 只有 1/3 | term_hit 只查第一个文件的 terms | specs 与 terms 等长时按位配对 |
| F3 | E001（t=74.261）/E022（boot_ci 0.061）claim_trace 失败 | 论文呈现粒度与 JSON 不同：正文写 74.26（2 位）、表格写 0.0607（4 位） | claim_trace 加 ±0.0015 舍入容忍；这本身也是一条有用的发现：**正文数字粒度不必与 JSON 完全一致，但必须可舍入对齐** |
| F4 | 文献述评等纯论证章节被判 must_include 失败 | 章节没有 3 位小数数字，旧逻辑硬凑系数进 must_include | must_include 只列正文中真实存在的数字；无数字章节的负例退化文案追加无支撑数字保证可检 |
| F5 | trial 在 build_paper 一步炸掉 | 本机缺 latexmk/xelatex，`[verify] FAIL` 以非零码退出，但 main.tex/tables/analysis.do 已产出（fx 路径进程内调用从未暴露） | build_paper 非零退出且 main.tex 存在时放行评分 |
| F6 | LLM judge 网络超时炸掉整轮评测 | judge `_post` 的 httpx ReadTimeout 未捕获 | 重试 1 次 + 失败回退确定性代理，单例失败不再扩散 |
| F7 | trial 面板路径与 build_paper 约定不符 | info 文件须在 `<out>/../data/panel_info.json` | trial 面板改放 `tmp/data/` |

## 4. 重建前后结果对比

| 轮次 | overall | pass@1 | pass^k | 说明 |
|---|---|---|---|---|
| 旧集（重建前） | 1.0 | 1.0 | 1.0 | 同义反复，无调优信号 |
| 新集 --validate | 110/110 方向正确 | — | — | 评分器自检（修复 F1–F4 后） |
| 新集确定性 trial | 1.0 | 1.0 | 1.0 | 首轮曾 0.9904（E001/E022 粒度问题，F3 修复后归位） |
| **新集 LLM 改写 trial（2 trials, t=0.7）** | **0.9529** | **0.9364** | **0.8909** | pass@1 与 pass^k 首次分离，8 条真实失败 |

LLM 改写轮的调优信号：

1. **rewrite_quality_pairwise = 0.60 < 目标 0.70**：LLM judge 在 20 条成对比较里更偏
   参考文本——下一步调 writer prompt（B 定位三层的改写指令）与温度，而不是改评分器。
2. **gate_pass_rate 0.9636**：trial 1 里 LLM 重写在部分章节残留「解读：」式批注
   （T006/T008/T021/T022/T025），门禁全部抓住——门禁工作正常，应把约束前移到
   writer prompt（批注只进网页卡片，不进正文）。
3. faithfulness 0.9733 / structure 0.9925：接近达标，优先级低于前两项。

## 5. 已知局限（下一轮）

- 仍是**单数据源**（一份演示面板）：计划真实跑第二份不同设计（勾分位数回归、平方项、
  子样本、加权）纳入测试集；上传数据路径（demo_upload.csv）待覆盖
- 负例仍是「标注/文案级」缺陷：协议纪律类（诱导改设定）与诊断判断类（平行趋势存疑）
  尚未入库
- 分数波动目前只来自生成层；检索层的真实重排/干扰项实验需要接 context 组装链路
