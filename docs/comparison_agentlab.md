# econlab（127.0.0.1:8765） vs AgentLaboratory（GitHub）全方位对比与优化清单

> 比较日期：2026-11-10
> 参考项目：[SamuelSchmidgall/AgentLaboratory](https://github.com/SamuelSchmidgall/AgentLaboratory)（arXiv 2501.04227，MIT 许可）
> 本地对象：`econlab/` 项目，`http://127.0.0.1:8765/` 单页工作台

---

## 一、核心定位差异（决定一切可比性的前提）

| | econlab | AgentLaboratory |
|---|---|---|
| 类型 | **垂直领域**「应用微观计量」实证论文生成 harness | **通用** ML/AI 科研自动化框架 |
| 输入 | 一句研究问题 + 一份面板数据（CSV/DTA/XLSX 或内置示例） | 研究想法 + YAML 配置 + task_notes；LLM 多 agent 自主推进 |
| 产出 | 8–14 页、每个数字可追溯的实证论文 PDF/Word/Stata do | LaTeX/PDF 科研报告（以 MATH 等 ML 基准实验为例） |
| 灵魂 | **方法论严谨 + 结果可信度机制** | **LLM agent 编排** |
| 是否已接 LLM | 否（规则/模板驱动，README 已规划接入） | 是（OpenAI o1/gpt-4o/o3-mini、DeepSeek） |

**结论**：二者定位不同（垂直计量 vs 通用 ML 科研），很多维度是「互补」而非「谁更好」。下方对比据此区分「短板 / 优势 / 可借鉴」。

---

## 二、六维对比表

### 1. 页面可视化
| | econlab | AgentLaboratory |
|---|---|---|
| 界面形态 | Web 单页工作台（左侧表单 + 右侧「复现文件」面板 + PDF 内联预览工具条） | **无 Web UI**，纯 CLI / YAML 驱动 |
| 图表 | matplotlib 静态 PNG（事件研究 / 安慰剂 / 跨设定系数图），嵌入 PDF；**网页内无交互图表** | 无统一规范，图表由 agent 自行生成 |
| 实拍素材 | `docs/cluster-optional.png`、`docs/bundle-compare.png`、`docs/heterogeneity-cut.png`（开发期 puppeteer 验证：PDF 内联不自动下载、聚类下拉首项、复现文件 6 按钮、阈值框可编辑） | 仅官网流程图，无 GUI 截图 |

### 2. 实际运行
| | econlab | AgentLaboratory |
|---|---|---|
| 启动 | `启动网页.bat` → 127.0.0.1:8765；上传或内置示例 | `python ai_lab_repo.py --yaml-location …`；需 OpenAI/DeepSeek API key |
| 执行 | 子进程执行器 + 断网沙箱；`runs/<id>/` 留痕 | LLM 多 agent 协作（文献 → 实验 → 写作） |
| 容错 | 跑挂只丢一节；**无断点续跑** | `state_saves` checkpoint 可恢复 |

### 3. 结果可信度
| | econlab | AgentLaboratory |
|---|---|---|
| 机制 | **强**：claim 门禁（正文每个数字来自 `results/*.json`、门禁核对「文中数在表里」）；`content_sha256` 内容寻址；golden test 重跑 40+ 系数；不解析 stdout；SDK 契约 | **弱/无**：靠 LLM agent 自主跑实验与写作，正确性依赖模型；论文自陈 AI 产出质量有限；仅 checkpoint 防丢失，**无数字可追溯** |
| 跑不出来的处理 | 写进 `_plan.json` 的 `*_skipped` 并如实说明「为什么少一列」 | 由 agent 自行决定，可能静默 |

### 4. 实证流程
| | econlab | AgentLaboratory |
|---|---|---|
| 流程 | 设计 → 整理面板 → 逐列估计（基准四列 / DID / 中介三步法 + Sobel·Goodman·Aroian·Bootstrap / 异质性 4 切法 / 稳健性 10 类 / 标准误 7 口径）→ 组装论文 | 文献综述 → ML 实验（数据集/模型）→ 报告撰写 |
| 覆盖 | 计量「标准动作」全覆盖 | 科研「全周期」全覆盖，但非计量 |

### 5. 图表规范
| | econlab | AgentLaboratory |
|---|---|---|
| 表格 | **强统一**：booktabs 三线表、siunitx 数字对齐、`adjustbox` 防溢出、Word 宋体居中 | 无统一规范 |
| 图 | matplotlib 统一配色/字体(YaHei)/误差棒兜底、CJK 防 tofu | agent 自定 |

### 6. 技术栈
| | econlab | AgentLaboratory |
|---|---|---|
| 语言/框架 | FastAPI/uvicorn(py3.13) + pandas/pyfixest/statsmodels/matplotlib(py3.11) + LaTeX(latexmk) + pandoc；**双 venv 隔离** | Python3.12 + LLM API(OpenAI/DeepSeek) + arXiv/HF/LaTeX 工具 |
| 核心差异 | 规则/模板驱动，**未接 LLM** | **LLM agent 编排**是核心 |

---

## 三、可优化清单

### A. econlab 应借鉴 AgentLaboratory（补自身短板）
| 优先级 | 项 | 说明 |
|---|---|---|
| **P0** | 接入 LLM（README 已规划） | 把「写 estimate 脚本 / 生成文献综述 / 智能结果解读」交给 LLM agent——AL 的核心能力，也是 econlab 当前最大空白。**约束**：替换的只是「谁写脚本」，执行器、SDK 契约、claim 门禁一律不变 |
| **P1** | 断点续跑 / checkpoint | `runs/` 已有 `log.jsonl` 但崩溃后不能从某步恢复；借鉴 AL 的 `state_saves`，支持「从失败步骤重启」 |
| **P1** | 人在回路审阅点 | AL 有 copilot mode；econlab 可在「设计确认」「结果审核」加人工确认节点 |
| **P2** | 可复用 YAML 配置 | AL 用 YAML 描述实验；econlab 可把研究设计模板 + 分析方案做成可保存/复用配置 |
| **P2** | 多语言输出 | AL 支持 `language` flag；econlab 仅中文，可加英文论文输出（国际期刊） |

### B. econlab 自身短板（对比凸显，与 AL 无关）
| 优先级 | 项 | 说明 |
|---|---|---|
| **P0** | 网页端交互式可视化弱 | 只有 PDF 嵌入，无网页内图表 / hover / 筛选；应把 matplotlib 三张图在网页直接渲染，并加「结果仪表盘」（核心系数、显著性、样本量一眼看） |
| **P1** | 实证方法边界（README 已列） | 缺 RDD、交错采纳 DID（Callaway–Sant'Anna）、IV 中介、Conley 空间聚类、wild cluster bootstrap；优先补 **staggered DID** 与 **wild cluster bootstrap** |
| **P1** | 文献综述硬编码 12 条 | 应改为检索增强（接 arXiv API，同 AL 用 arXiv 工具），但须标注真实来源、不伪造引用 |
| **P2** | 单次全量生成（20–30s） | 无「只跑某节 / 增量重算」；加按需生成，改设计后只重跑受影响表 |
| **P2** | 无多 run 协作/累积 | AL 有 AgentRxiv；econlab 可做成「多个 run 之间复用设计 / 结果」，便于系列研究 |

### C. 反向：AgentLaboratory 应借鉴 econlab（体现 econlab 优势，供参考）
| 优先级 | 项 | 说明 |
|---|---|---|
| — | 数字可信度门禁 | AL 产出缺乏可追溯性，易「论文数字幻觉」；可借鉴 econlab 的 claim 门禁 + 内容寻址 |
| — | 统一图表/表格规范 | AL 图表无规范；可借鉴 booktabs/siunitx 提升观感与严谨度 |

---

## 四、econlab 界面实拍（开发期已验证，复用既有截图）

- `docs/cluster-optional.png`：聚类层级下拉首项「（不聚类：异方差稳健）」
- `docs/bundle-compare.png`：右侧「复现文件」6 个下载按钮 + 比较 PDF
- `docs/heterogeneity-cut.png`：自定义异质性「按指定阈值」阈值框可编辑

> 说明：AgentLaboratory 无 GUI，故「页面可视化」维度 econlab 直接胜出；其运行形态以 CLI（`python ai_lab_repo.py --yaml-location experiment_configs/MATH_agentlab.yaml`）描述。

---

## 五、参考来源
- 本地侧：`econlab/README.md`、`.workbuddy/memory/2026-11-07~09.md`、`src/econlab/report/figures.py`、`src/econlab/api/app.py`
- 对方侧：AgentLaboratory GitHub README（arXiv 2501.04227；CLI/YAML；LLM backends OpenAI/DeepSeek；stages: Literature→Experimentation→Report；`state_saves` checkpoint；MIT）
