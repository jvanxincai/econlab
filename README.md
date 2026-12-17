# 🧪 econlab — 应用微观计量论文生成 Agent

![CI](https://github.com/jvanxincai/econlab/actions/workflows/ci.yml/badge.svg)

![Python 3.13](https://img.shields.io/badge/Python-3.13-blue)

![License: MIT](https://img.shields.io/badge/License-MIT-green)



> 一句研究问题 + 一份面板数据 → 一篇十几页、每个数字都可追溯、按标准期刊体例写作的实证论文（PDF / Word + Stata do）。

econlab 是一个面向**应用微观计量**的研究工作台。它不满足于只输出一段文本：从研究设计、面板整理、逐列估计，到保真门禁、期刊体例写作、PDF / Word / Stata do 导出，把整条计量流程做成一个可交互、可复现、可审计的流水线。

论文正文按标准期刊体例组织（摘要 / 引言 / 文献述评 / 数据与变量 / 实证策略 / 基准结果 / 结论）；分析性批注只留在网页「图表」卡片，不进正文。

### 🔗 在线访问

| 入口                 | 地址                                                                         |
| :----------------- | :------------------------------------------------------------------------- |
| 📱 **在线体验（论文工作台）** | <https://econlab-paper-workbench.app.workbuddy.host/?sharecode=BHOGUPGRSX> |
| 🐙 **GitHub 仓库**   | <https://github.com/jvanxincai/econlab>                                    |
| 💻 本地启动            | 见下方「🚀 三十秒跑起来」，默认 `http://127.0.0.1:8765/`                                 |
| 📜 开源许可            | [MIT](LICENSE)（改编部分的第三方声明见 `THIRD_PARTY_NOTICES.md`）                       |

### 📑 目录

**先上手**

- [📸 效果展示](#showcase) · [🚀 三十秒跑起来](#quickstart) · [⚡ 快速任务](#quicktask)

**了解它能做什么**

- [✨ 项目亮点](#highlights) · [📊 分析方案](#analysis) · [📄 论文结构与产物](#output)

**看懂怎么实现**

- [🏗️ 技术架构](#architecture) · [📁 项目结构](#structure) · [✍️ 写作层与保真门禁](#writing)

**其他**

- [🧪 测试与验证](#testing) · [📝 最近更新](#changelog) · [✅ 完成度](#status) · [⚠️ 边界](#limits) · [🌱 后续方向](#roadmap) · [🤝 参与协作](#contributing)

---

## <a id="showcase"></a>📸 效果展示

**① 新建任务：把研究设计变成一篇可复核的论文**（表单设定 + 右侧研究蓝图 + 成果条）

![新建任务界面](./assets/01-new-task.png)

**② 论文 PDF：网页内直接预览成稿**（22 页，可下载 Word / Stata do）

![论文 PDF 预览](./assets/02-paper-pdf.png)

**③ 图表与分析：每张表图下面跟着一段可核对的分析文字**

![图表与分析](./assets/03-tables.png)

> 💡 **数字点击溯源**：表格里的系数可直接点击（带虚线下划线），自动切到论文 PDF 并定位到该表所在页；每张表标题右侧也有「在论文中查看 ↗」。页码取自 LaTeX 编译生成的 `main.aux`（`\newlabel{tab:ID}`），是论文里的真实页，未编译时数字自动变为不可点。

**④ 结果 JSON：每个系数、标准误、样本量、公式都可追溯**

![结果 JSON](./assets/04-results-json.png)

---

## <a id="changelog"></a>📝 最近更新

<details>

<summary>**查看版本更新记录（最新：2026-12-14）**</summary>

- `2026-12-14`
  - 新建任务表单改为三步向导（描述与设定 → 变量与模型 → 分析与数据），每步只显示一组字段；DOM 与字段 id 不变，一键描述回填 / 组件勾选 / 蓝图实时更新照常工作。
  - 数字点击溯源：网页表格系数可点击跳到论文 PDF 对应表页，页码取自 `main.aux`；新增 `manifest.table_pages` 字段与 4 项测试。
  - 修复因果词检查对「使用 / 即使 / 促使」的误伤（单字「使」子串匹配导致普通固定效应回归被误判因果越界）。
  - 补 GitHub Actions CI（pytest + 评测自检，windows-latest），补 MIT LICENSE，收敛评测数字口径。
- `2026-12-13`
  - 修复理论章复审稿丢失占位标记导致的保真回退，新增单节补救脚本 `scripts/rewrite_theory_only.py`，不必整轮重跑 13 节。
  - LLM 密钥改由 gitignore 忽略的 `.env.local` 加载；writer 并发降到可配置的 2，适配低余额账户。
- `2026-12-12`
  - 文献检索从网页前台移入写作层：LLM 在写「文献述评 / 理论分析」时自主调用 `search_literature`，新引用键自动放行、bibitem 自动补齐。
  - 新增文献元数据核验、中文主题英译与观点归属核验；默认 LLM 端点切到 DeepSeek flash，并对 DeepSeek 关闭 thinking（原推理 token 耗尽导致正文为空）。
- `2026-12-11`
  - 理论章按 CSSCI 顶刊范式重写：理论先行、文献有归属、机制具体化、假说落到可检验渠道；实证章节细分为结果 / 机制 / 异质性 / 稳健性 / 推断口径。
- `2026-12-10`
  - 论文结构重组：理论/结论分小节、假说呼应链、修正占位标记与误报；「文字质量写作层」成型。

完整提交历史见 `git log`。

</details>

> **数据边界**：内置示例是固定种子的合成面板，只用于方法演示；真实选题的制度背景与领域文献无法从数据反推，系统不会编造引用或研究背景。

---

## <a id="highlights"></a>✨ 项目亮点

- 🧪 **两套研究设计**：面板回归（`kind=panel`）与双重差分（`kind=did`），两套界面、两条流水线。
- 📊 **三层分析方案**：必做的描述统计 + OLS 四列基准，按目的选的中介 / DID，按数据结构选的异质性 / 十类稳健性。
- 🔢 **数字全程可追溯**：正文没有手写数字，全部从 `results/*.json` 读取并过保真门禁；跑不出来的列写明原因，不静默消失。
- 📄 **标准期刊体例**：摘要四层、引言问题—方法—发现—贡献、文献述评缺口链、结论发现—含义—局限；正文不写教程式批注。
- ✍️ **证据约束写作层**：compose 之后、编译之前插入保真门禁 + LLM 改写，数字 / LaTeX 命令 / 引用逐章比对，越界即回退原文。
- 🧩 **组件化运行**：C1–C7 独立工作流，可只跑所选组件出速览，不强制生成全文。
- 📚 **内置文献检索核验**：写作时由 LLM 内部调用 OpenAlex / Crossref 检索并核验，结果不放在网页前台。
- 🧪 **随仓库交付的评测资产**：110 条测试集（实证 60 + 文本 40），确定性生成 100 / 100、LLM 改写 97.1 / 100（各 1 轮，报告随仓库交付）。

---

## <a id="architecture"></a>🏗️ 技术架构

### 技术栈

- Web 编排环境：Python 3.13 + FastAPI + uvicorn + SSE
- 计量执行环境：Python 3.13 + pandas + pyfixest(0.21.0) + matplotlib
- 论文渲染：LaTeX（latexmk / xelatex）+ pandoc 转 Word
- 写作层：OpenAI-compatible LLM（默认 DeepSeek flash）+ 保真门禁
- 文献检索：OpenAlex 主检索 + Crossref 降级
- 前端：`web/index.html` 单页工作台，无构建步骤

### 核心架构分层

| 层级       | 关键文件                                     | 职责                                                   |
| :------- | :--------------------------------------- | :--------------------------------------------------- |
| 前端       | `web/index.html`                         | 新建任务 / 快速任务 / 结果下载三标签，无构建                            |
| 接口层      | `src/econlab/api/app.py`                 | FastAPI + SSE，run 列表与文件下载                            |
| 输入层      | `design.py` / `brief.py`                 | 逐项研究设定；一句话 → Design 的规则解析 + 识别回执                     |
| 编排层      | `pipeline.py` / `core/` / `exec/`        | 按 `design.kind` 分流；事件溯源、内容寻址、子进程执行、断网沙箱              |
| SDK 回传通道 | `sdk/`                                   | 生成脚本唯一回传口（含置信区间兜底），不解析 stdout                        |
| 计量执行     | `scripts/prepare_*.py` / `estimate_*.py` | 整理面板、逐列估计，在 `.venv-analysis` 中运行                     |
| 报告层      | `report/`                                | booktabs 渲染、系数图、正文组装、LaTeX 编译、Stata do、pandoc 转 Word |
| 写作层      | `writing/`                               | 保真门禁 + LLM 改写 + 文献检索工具调用                             |
| 文献层      | `literature/`                            | 主题检索、元数据核验、观点归属、中文主题英译                               |
| 文本变量层   | `textvar.py` / `scripts/textvar_run.py`  | 文本→数值变量（词典/TF-IDF/主题/复杂度），FE 吸收检测 + 暴露度交互，可选出 T10      |

### 系统数据流

从你在网页填表到拿到论文，数据按下面这条链路流转（虚线是结果回流到网页）：

```mermaid
flowchart TD
    User(("研究者"))

    subgraph Frontend["Frontend · web/index.html"]
        direction TB
        FE1["新建任务 / 快速任务"]
        FE2["api 调用"]
        FE1 --> FE2
    end

    subgraph Backend["Backend · FastAPI"]
        direction TB
        BE1["app.py<br/>接口 + SSE 推送"]
        BE2["pipeline.py<br/>按 design.kind 分流"]
        BE1 --> BE2

        subgraph Exec["计量执行 · .venv-analysis"]
            direction TB
            EX1["prepare_*.py<br/>整理面板"]
            EX2["estimate_*.py<br/>逐列估计"]
            EX3["sdk/ emit<br/>系数回传通道"]
            EX1 --> EX2 --> EX3
        end
        BE2 --> EX1
    end

    subgraph Output["产出层"]
        direction TB
        OT1[("results/*.json<br/>内容寻址")]
        OT2["report/ 表格与图"]
        OT3["writing/ 保真门禁 + LLM 改写"]
        OT4["main.tex → PDF / Word / do"]
        OT1 --> OT2 --> OT3 --> OT4
    end

    User --> FE1
    FE2 --> BE1
    EX3 --> OT1
    OT4 -.->|下载 / 预览| FE1

    classDef uiNode fill:#eef2ff,stroke:#6366f1,color:#111;
    classDef apiNode fill:#fef2f2,stroke:#ef4444,color:#111;
    classDef execNode fill:#f0fdfa,stroke:#14b8a6,color:#111;
    classDef outNode fill:#fefce8,stroke:#eab308,color:#111;
    classDef dataNode fill:#f0fdf4,stroke:#22c55e,color:#111;

    class User,FE1,FE2 uiNode;
    class BE1,BE2 apiNode;
    class EX1,EX2,EX3 execNode;
    class OT2,OT3,OT4 outNode;
    class OT1 dataNode;
```

一句话记住：**设计 → 整理 → 估计 → 存结果 → 出图表 → 写正文 → 成 PDF**。中间任何一步的数字都来自 `results/*.json`，写作层只负责把数字"翻译"成期刊语言，不能自己编——越界就被保真门禁挡回原稿。

> 想深入每一层用了哪些文件，见上面的「核心架构分层」表。

### 计量分析流程

这一步完全离线、不联网：输入面板数据，逐列跑出系数，存成内容寻址的结果 JSON。圆柱是数据，方框是脚本。

```mermaid
flowchart TD
    subgraph Offline["Offline · 本地计量分析"]
        direction TB
        D1[("data<br/>内置示例 / 上传的 CSV·DTA·XLSX")]
        S1["prepare_generic.py / prepare_panel.py<br/>读取 · 转换 · 整理面板"]
        D2[("data/panel.csv<br/>标准化分析面板")]
        S2["estimate_generic.py / fx/hdfe_two_way/.../run_all.py<br/>逐列估计 · 稳健性 · 机制"]
        D3[("results/*.json<br/>系数 / 标准误 / 样本量")]
        D1 --> S1 --> D2 --> S2 --> D3
    end

    classDef dataNode fill:#fffbeb,stroke:#eab308,color:#111;
    classDef scriptNode fill:#ffffff,stroke:#eab308,color:#111;
    class D1,D2,D3 dataNode;
    class S1,S2 scriptNode;
```

这份 `results/*.json` 就是后面写作层的**唯一数字来源**：论文正文里每个系数都从这里读，不手写、不编造。

### 两种研究设计，两条流水线

| 设计                     | 你在页面上给什么                                                     | 出什么                                   |
| :--------------------- | :----------------------------------------------------------- | :------------------------------------ |
| **面板回归**（`kind=panel`） | 因变量、核心解释变量、控制变量、固定效应、聚类层级 + **分析方案**（勾 DID / 中介 / 异质性 / 稳健性） | 6–17 页，页数随勾选浮动：描述统计 + 基准四列 + 你要的哪几节   |
| **双重差分**（`kind=did`）   | 结果变量、处理指示、单位 id、年份、政策实施年                                     | 11 页：7 张表 + 事件研究 + 机制 + 置换检验 + 已知真值对照 |

### 两个解释器，别搞混

| 环境               | Python | 装什么                            | 干什么       |
| :--------------- | :----- | :----------------------------- | :-------- |
| `.venv`          | 3.13   | fastapi / uvicorn / pytest     | Web、流水线编排 |
| `.venv-analysis` | 3.13   | pandas / pyfixest / matplotlib | 跑估计脚本与绘图  |

生成的代码永远在 analysis venv 里跑，跑挂了也拖不垮 Web 进程。

#### 环境重建

两个环境都可能因目录迁移而丢失解释器（只剩 `Lib/site-packages`）。重建步骤：

```bash
python -m venv .venv
python -m venv .venv-analysis
.venv/Scripts/python.exe -m pip install -r requirements.lock.txt
.venv-analysis/Scripts/python.exe -m pip install -r requirements-analysis.lock.txt
```

**pyfixest 必须锁 0.21.0**：项目代码用 `{"CRV1": "id", "CRV3": "year"}` 做双向聚类，0.70 起拒绝这种多键字典。`fx/hdfe_two_way/golden.json` 的金标数字也是在该版本下生成，升级会让 40+ 个系数漂移并被测试拦下。

`fx/hdfe_two_way/golden.json` 与测试用的合成面板由 `fx/generic_demo/make_data.py` 现场生成，不依赖 `runs/` 下的历史产物（运行缓存，随时可能不存在）。

---

## <a id="structure"></a>📁 项目结构

```text
econlab/
├── src/econlab/
│   ├── design.py                              研究设计（因变量/核心变量/控制/固定效应/聚类/分组）
│   ├── brief.py                               文字研究简述 → Design 的规则解析 + 识别回执
│   ├── core/    events journal state store    事件溯源、内容寻址
│   ├── exec/    runner staticcheck netguard   子进程执行、静态预检、断网沙箱
│   ├── sdk/     emit terms modelinfo           生成脚本的唯一回传通道（含置信区间兜底）
│   ├── report/  tables figures manuscript*    booktabs 渲染、系数图、正文组装、latexmk
│   │            dofile.py docx_export.py       Stata do 复现文件 / pandoc 转 Word 并居中表格
│   ├── writing/ contracts guard writer       保真门禁 + LLM 改写 + integrate + lit_tools
│   ├── literature/ verify search terms       文献检索 / 核验 / 观点归属 / 中文主题英译
│   ├── pipeline.py                             按 design.kind 分两条流水线
│   └── api/app.py                              FastAPI + SSE
├── web/index.html                              单页工作台（无构建步骤）
├── fx/generic_demo/make_data.py                 面板回归内置示例（中文列名）
├── fx/hdfe_two_way/                             DID 冻结协议（7 表 / 7 term / 6 项稳健性）
├── scripts/
│   ├── prepare_generic.py  estimate_generic.py 面板回归：整理面板 / 逐列估计
│   ├── prepare_panel.py                        双重差分：列映射
│   └── build_paper.py      serve.py            论文组装 / 网页服务
├── fx/hdfe_two_way/estimates/run_all.py         双重差分：逐表估计（冻结协议）
├── tests/                                       222 个测试 + benchmark 评测集
├── docs/                                        架构、评测与文字质量文档
├── .github/workflows/ci.yml                     CI：单元测试 + 评测自检（windows-latest）
└── README.md
```

---

## <a id="quickstart"></a>🚀 三十秒跑起来

双击 **`启动网页.bat`**（macOS/Linux 用 `bash start.sh`），浏览器打开 `http://127.0.0.1:8765/`。启动脚本会自动设置 `PYTHONPATH` 并调用 `.venv` 的解释器；若 `.venv` 缺失，按「技术架构 → 环境重建」恢复。

### ① 新建任务（默认标签页）

两套输入方式，结果走同一条流水线：

- **文字描述**（推荐先试）：选好数据来源后，在顶部「用一句话描述研究」里写清楚谁是被解释变量、核心解释变量、控制变量、中介变量，以及要做哪些分析（基准回归、按东中西部划分的异质性、替换核心解释变量做稳健性、DID……），点「识别并填入」。系统按真实列名解析，把结果回填到下面的表单，并给出**识别回执**：哪句话认成了哪个字段、用了哪一列。认不出的列会红字列出让你手填——**绝不拿一个"看起来像"的列名顶上去**。这只是填入表单，不直接跑；核对/修改后再点「开始生成论文」。
- **逐项勾选**：手动填下面所有设定。

**组件化运行**：每个实证模块是独立工作流（C1 基准 / C2 口径一致性 / C3 异质性 / C4 稳健性 / C5 中介 / C6 DID / C7 描述）。中枢按文字或勾选调动：说「做完整实证论文」全跑并出 PDF；说「只做异质性」只跑 C3 及其依赖底座 C1；点「只跑所选组件（速览）」出表格+系数图+分析文字+执行回执，**不出 PDF/Word/do**。执行清单里会写清调动了哪些、跳过了哪些及原因，延续可审计定位。

手动勾选走**三步向导**（顶部步骤条可任意跳转，每步只显示一组字段，右侧「研究蓝图」全程可见）：

- **第 1 步 · 描述与设定**：可用一句话描述研究自动回填；或选研究设计（面板回归 / 双重差分）、勾实证组件、填题目与分析单位名称；
- **第 2 步 · 变量与模型**：因变量、核心解释变量（多选，先选的作为被报告的主系数）、控制变量、固定效应、聚类层级、权重、样本区间；下面实时显示公式 `创新质量 ~ 合作研发 + 企业规模 + … | 企业编号 + 年份 + 技术领域`；
- **第 3 步 · 分析与数据**：两条绿色必做条 + 四张卡片（DID / 中介 / 异质性 / 稳健性，勾上才展开填参数）、数据来源（内置示例 / 上传），最后点「开始生成论文」。

> 数据源与变量有先后依赖：默认内置示例在进页面时已填好变量下拉框，可直接填；若在第 3 步上传自己的数据，变量下拉框会按新数据重填，页面会提示回到第 2 步核对。

跑完顶部出现完成条：**✓ 已生成 22 页论文、11 张表 ｜ 输出目录 `runs/<id>/` ｜ 打开 PDF / 看表格 / 看结果 JSON**（只勾必做时约 6 页）。右侧面板可滚动；勾得越多页数越多。

---

<a id="quicktask"></a>


## ⚡ 快速任务：先看清数据长什么样，再决定怎么建模

顶部「快速任务」标签页不写论文，只出**图表 + 一段文字分析**，用来在动笔前把数据摸一遍。

- **数据源**：下拉框里是内置示例；右边那条虚线框就是**上传栏**——点「上传我的数据」选 CSV / TSV / DTA / XLS / XLSX，或者直接把文件拖进虚线框。上传成功后自动切到这份数据（不用再回下拉框里找），并回显"已选为数据源"。
- **六类任务**：描述统计、分布、相关系数、分组比较、时间趋势、简单回归。写一句话即可，前端把说法解析成 `task`（`summary` / `dist` / `corr` / `trend` / `group` / `reg`）交给脚本，每类出 1–2 张卡（多为一图一表；描述统计只出一张八列表）。
- **两段式版面**：上面是「输出结果」（表格与图），下面是「结果分析」（文字）。两边一一对应，卡片里只放结果本身，不混排文字。
- **结果分析按卡片分段**，每段先写清是哪张表/图，再以「分析：」开头，说数之外的东西：数本身的含义（0/1 变量的离散度不能跟连续变量比、均值与中位数背离说明右偏、R² 只有 0.09 说明还没解释掉大头）；下一步做什么（变量要不要取对数、相关强的那一对要不要查共线性、换个设定去「新建任务」）。
- 表格卡与图卡用的是同一套 `card.layout`，前端按 `kind` 分派渲染（`tableFromRows`），所以新增一张表不用改前端。

---

<a id="analysis"></a>
## 📊 分析方案：三层，必做的自动跑，选择性的按需勾

**第一层：必做（不勾也在）**

| 分析 | 具体做什么 |
| :--- | :--- |
| 描述性统计 | 变量、观测数、均值、P25、P75、标准差、最大值、最小值（八列，正文另给相关系数与共线性提示） |
| OLS 基准回归 | 四列单调递进：混合 OLS → 加控制变量 → 加固定效应 → 聚类到设计指定的层级（前三列异方差稳健）。聚类层级**可以留空**，留空时用异方差稳健（HC1） |

**第二层：按研究目的选**

| 分析 | 完整流程 |
| :--- | :--- |
| **中介机制检验** | 三步法共用同一子样本：(1) `y ~ X` 得 c；(2) `M ~ X` 得 a；(3) `y ~ X + M` 得 b 与 c′；另出一张检验表，并列 Sobel / Goodman / Aroian 三个解析近似 + 按聚类层级重抽 500 次的 Bootstrap（标准误、95% 百分位区间、p）；正文逐项解读四者不一致时该信谁 |
| **双重差分 DID** | 勾处理组 0/1 列 + 政策年 + 事件窗口 + 安慰剂次数 → 静态两列（含/不含控制变量）→ 事件研究（逐期系数，判断平行趋势）→ 安慰剂（按单位重抽处理组，画系数分布与经验 p） |

**第三层：按数据结构选**

| 分析 | 预设 | 自定义 |
| :--- | :--- | :--- |
| **异质性** | 产权性质、行业特征、企业规模、地域特征四个按钮一键加行 | 任意分组变量 × 四种切法（按 0/1 / 中位数 / 均值 / 你填的阈值）+ 左右标签自己写。切点会落进 `_plan.json`、写进正文（"soe（按阈值 0.5 分组）"），`analysis.do` 照同一个数重跑 |
| **稳健性** | 常用组合 / 缩尾+滞后 / 缩短区间 / 2SLS 四个快捷组合 | 十类逐项勾：1%/99% 缩尾、替换因变量、替换核心解释变量、核心解释变量滞后 k 期、缩短样本区间、自定义子样本（列 运算符 取值）、2SLS（工具变量列；另出**表 4s** 报第一阶段 F、Anderson 规范相关性 LM、Cragg–Donald Wald F）、加权估计、**核心变量平方项**（检验非线性）、**分位数回归 25/50/75**（检验分布异质性） |

跑不出来的项不会静默消失：`_plan.json` 里记 `t3_skipped` 与原因（被固定效应吸收 / 子样本太小 / 组内无变异），正文据此说明"为什么少了一列"。

- **平方项**：核心变量是 0/1 时 `x² ≡ x`，与主效应完全共线，直接跳过并写明原因；连续变量则把 `x²` 插到核心变量之后，表里多一行。
- **分位数回归**：一个勾摊成 25/50/75 三列。固定效应按基数分流——低基数（≤60 组）放成虚拟变量真正估计，高基数只登记在 `fe_not_absorbed` 里，避免 `qreg` 因成百上千个哑变量退化。

### 数据来源

| 路径 | 输入 | 论文里的"真值" |
| :--- | :--- | :--- |
| 内置示例 | 固定种子的合成面板 | 面板示例 2 500 家企业 × 10 年（含中介、工具变量、政策冲击）；DID 示例 1 200 户 × 12 年（真实 ATT 已知） |
| 上传数据 | 你的 CSV / DTA / XLSX | 无真值，所有"与真值对照"的句子自动省略 |

上传数据做 DID 时，**只有列名带 `treat` / `policy` / `政策` / `试点` 等语义的 0/1 列才会被自动识别为处理组**。`soe`、`public` 这类「单位内恒定但不对应政策」的属性列仍可在下拉里选，但会标成「属性列（慎选）」并给出警示；政策实施年份不再按年份中位数猜测，还会校验是否落在数据年份范围内。上传数据按内容哈希缓存，旧的画像结果在接口出口处统一降级，不必重新上传文件。

### 对照一篇真实实证论文的设计清单

拿一篇典型的「ESG 与机构投资者」式中文实证论文逐条对过（左列是论文里的做法，右列是本工具里怎么勾出来）：

| 论文里的做法 | 怎么勾 | 状态 |
| :--- | :--- | :--- |
| 描述统计 + 分组均值差 t 检验 | 必做 | ✅ 表 2 自动带 |
| 基准 OLS 四列递进，企业 + 年份双向固定效应，公司层聚类 | 必做；固定效应多选「企业编号 + 年份」；聚类选企业 | ✅ 表 3 |
| 分位数回归 25/50/75 分位 | 稳健性 → 分位数回归 | ✅ 摊成三列（新增） |
| 核心变量平方项看非线性 / U 型 | 稳健性 → 核心变量平方项 | ✅（新增） |
| 替换核心解释变量（换一家 ESG 评级） | 稳健性 → 替换核心解释变量 | ✅ |
| 缩短样本期（剔除政策后年份 / 只留某几年） | 稳健性 → 缩短样本区间 | ✅ |
| 2SLS，同行业同年度均值作工具变量，报第一阶段 F、Anderson LM、Cragg–Donald F | 稳健性 → 2SLS，填工具变量列 | ✅ 系数进表 8，检验进表 4s |
| 中介：绿色创新 / 企业声誉 / 内部控制 | 中介机制检验，中介变量多选 | ✅ 三步法 + Sobel/Goodman/Aroian + Bootstrap |
| 异质性：产权性质、重污染行业、地区 | 异质性分组，四种切法 | ✅ |
| DID：碳排放权交易试点 | 研究设计切「双重差分」 | ✅ 静态 + 事件研究 + 安慰剂 |
| 中介的 Bootstrap 置信区间 | 中介机制检验 | ✅ 与 Sobel/Goodman/Aroian 并列报告 |
| 交错采纳的 Callaway–Sant'Anna 估计 | — | ❌ 未实现 |

这篇论文的表格结构基本能一对一勾出来；差的是两处方法论上的进阶做法，它们在正文里被写成"局限"，不会被假装做过。

---

<a id="output"></a>
## 📄 论文结构与产物

### 论文结构（面板回归，全勾时）

| 表 / 图 | 内容 | 列数 |
| :--- | :--- | :--- |
| 表 1 | 变量与模型设定（原列名 → 模型内名字 → 角色） | 3 列 × N 变量 |
| 表 2 | 描述性统计：变量 / 观测数 / 均值 / P25 / P75 / 标准差 / 最大值 / 最小值 | 8 |
| 表 3 | 基准回归：(1) 混合 OLS (2) 加控制变量 (3) 加固定效应 (4) 聚类到设计层级 | 4 |
| 表 4 | 双重差分：静态两列（含/不含控制变量） | 2 |
| 表 4s | 2SLS 的识别与弱工具检验：第一阶段 F / Anderson 规范相关性 LM / Cragg–Donald Wald F /（工具多于一个时）Sargan | 5 列 × 3–4 行 |
| 表 5 | 事件研究：相对政策年的逐期系数 | 窗口 ×2+1 |
| 表 6 | 机制检验：三步法三列一表（c / a / b 与 c′） | 3 |
| 表 6b | 中介检验统计量：Sobel / Goodman / Aroian / Bootstrap | 1 |
| 表 7 | 异质性：每个分组一列（组数由勾选决定） | 2×组数 |
| 表 8 | 稳健性：基准 + 各检验（列数 = 1 + 真正跑成的项数，跳过的项写进表注） | 2–9 |
| 表 9 | 推断口径比较：七种设定并列（不聚类 / 个体 / 年份 / 双向 × 是否加控制变量） | 7 |
| 图 1 | 事件研究动态效应与 95% 置信区间 | — |
| 图 2 | 安慰剂检验：随机处理组的系数分布 | — |
| 图 3 | 跨设定核心系数与 95% 置信区间 | — |

正文按实际跑出来的内容拼：没勾 DID 就没有第五节与图 1、图 2，没勾中介就没有机制节，章节编号与"全文章节导览"同步重排。DID 设计下是另一套 7 表 2 图的结构，见 `docs/`。

**论文正文按标准期刊体例写作**，不写「解读 / 分析 / 建议」这类分析批注：摘要是「背景与问题 → 数据与方法 → 研究发现（分点）→ 研究意义」，引言是「问题提出 → 识别困难与本文方法 → 主要发现（第一/第二/第三）→ 边际贡献 → 结构安排」，结论是「主要发现 → 政策含义 → 局限与展望」。各结果章节用「表 X 报告了…，由结果可知…，这意味着…，与预期一致」的连贯叙述，不虚构制度背景、不虚构文献引用、不声明本次没跑的检验。

分析性的内容（量级是否经济意义显著、R² 高低、平行趋势是否成立、工具是否够强、下一步该补什么）全部移到网页的**「图表」标签**：每张表、每张图下面都跟着一段分析文字，由 `_note()` 登记，内容是 `_plain_tex()` 去掉 `\ref`、`\num`、`$` 之后的纯文本，存在 `tables/*.layout.json` 的 `analysis` 字段里，图的那份存在 `figures/<F1>.analysis.txt`。论文与网页分工明确，不再把教程式批注塞进期刊正文。Word 由 `main.tex` 经 pandoc 转出，因此与 PDF **逐字一致**。

**按需补两张「按论证任务选图」的图**：已完成的 run 可以只补图、不重跑估计——

```bash
.venv-analysis/Scripts/python.exe scripts/extra_figures.py --run runs/<id>
```

生成 F4 **分箱散点**（核心解释变量对因变量、按分位数分箱并残差化控制变量，先看清关系形态再决定线性设定）与 F5 **规格曲线**（同一系数在一串设定下的估计按大小排序并带 95% 置信区间，看结论是集中还是随设定摆动）。两图都只读现成的 `data/panel.csv` 与 `results/*.json`，与表格同源；缺数据会打印跳过原因、不影响其它产物。落盘后 manifest 自动收录到「图表」（F4/F5 是可选图，缺省不存在），写进 `figures/F4|F5.analysis.txt` 的批注同样出现在网页卡片，不进期刊正文。图型选型来自写作课程资料，与正文原有的 F1 系数图 / F2 安慰剂 / F3 事件研究互补。

**文本即变量（text-as-variable）**：`src/econlab/textvar.py` 把非结构化文本转成可进回归的数值列，覆盖课程资料的方法谱系——词典语调（正/负词占比、净语调）、TF-IDF 关键词强度、主题命中占比、文本复杂度（字数/句数/平均句长），并能直接从一份**已完成的文本分析结果 JSON**（如按年计数的政策文本分析）构造年度变量（政策密度 `tvf_docs`、经济政策不确定性 `tvf_epu`、主题集中度 HHI 等）。全离线、不花任何 LLM 余额。

对已完成的 run，一条命令把文本变量接进回归：

```bash
.venv-analysis/Scripts/python.exe scripts/textvar_run.py \
    --run runs/<id> --analysis 文本分析结果.json --exposure soe
```

脚本按年合并文本变量；**关键计量约束**：年度宏观变量（如 EPU）在「企业 FE + 年份 FE」下会被年份 FE 完全吸收——`check_absorption` 显式报警，并用 `add_exposure_interaction` 生成「文本变量 × 企业暴露度」交互项（EPU 文献标准做法）使其可识别。产出：一张可溯源的 `results/T10.json`（含核心变量与文本变量系数，manifest 自动收录到网页「结果」区）、增强面板 `data/panel_textvar.csv`、变量定义表 `results/textvar_definitions.csv` 与执行记录 `results/textvar_meta.json`。这是**独立 opt-in 附录**，不改主回归、不塞进论文正文。Python API：`from_analysis_result` / `from_documents` / `check_absorption` / `add_exposure_interaction`。

### 结果在哪里

页面右侧有一块**复现文件**，这次运行真正留下的文件各给一个下载按钮（没有的就不显示）；「论文 PDF」标签里也能直接下 Word 与 PDF。打开页面不会自动下载任何东西。

| 你要的 | 位置 |
| :--- | :--- |
| 论文 PDF | `runs/<id>/paper/main.pdf`（页面「论文 PDF」标签内联预览，需要时点「下载 PDF」；不点不会下载） |
| 论文 Word | `runs/<id>/paper/main.docx`（pandoc 由 `main.tex` 转出，表格已设为居中、正文中文用宋体） |
| **Stata do 文件** | `runs/<id>/analysis.do`——照着这次实际跑成的列生成，`reghdfe` / `qreg` / `esttab` 全套，改改路径就能在 Stata 里复现 |
| **标准误设定比较 PDF** | `runs/<id>/method_compare.pdf`——同一模型七种推断口径并列，含逐列 Stata 命令 |
| LaTeX 源码 | `runs/<id>/paper/main.tex` + `paper/tables/*.tex` |
| 每个系数、标准误、样本量 | `runs/<id>/results/T2_c4.json` 等，一份结果一个 JSON，带 `content_sha256` |
| 这次到底跑了哪些列、哪些被跳过 | `runs/<id>/results/_plan.json`（`t3_skipped` 里带跳过原因） |
| 整理后的分析面板 | `runs/<id>/data/panel.csv`，列名映射在 `panel_info.json` |
| 这次用的设定 | `runs/<id>/design.json`、`study.json` |

### 为什么数字可信

1. **正文没有手写数字。** 每个数字通过 `Results.cited()` 从 `results/*.json` 读取并登记 claim id，门禁核对"文中出现的数确实在表里"。
2. **不解析 stdout。** 脚本调用 `emit_estimate(table_id, model, terms)`，SDK 在 `model.coef().index` 上按 `exact / regex / combine / wald` 解析系数名，匹配不到抛可修复的 `CONTRACT` 错误。
3. **状态与产物按内容寻址。** `content_sha256` 在论文报告的精度（10 位有效数字）上计算——pyfixest 的组内 R² 是并行归约，末位会抖，位级哈希会给出假阴性。
4. **跑不出来的列不写。** 核心解释变量被固定效应吸收、某组子样本没有残余变异时，`estimate_generic.py` 不产出该列，`_plan.json` 记下原因，正文据此决定"报告几列、为什么少一列"。
5. **正文叙述里的数也是数。** 摘要、引言、结论与各结果章节的数字都从同一份 `results/*.json` 取、按表里同样的精度格式化，因此同样过门禁；缺一个数（比如多工具时的 CD），句子就改走"需用 ivreg2 复核"这条分支，而不是留个占位符。

---

<a id="writing"></a>
## ✍️ 文字质量：写作层与保真门禁

论文文字不再是纯模板拼接：`src/econlab/writing/` 在 compose 之后、编译之前插入一层**证据约束下的写作层**（默认开启，需 LLM 密钥；无密钥自动回退模板，不阻塞）。

### 写作层工作流：文献检索 + 保真门禁

下图是这一层的完整链路。文献检索是**写作链内部能力**——LLM 在写「文献述评 / 理论分析」时按需调用，前台页面不感知；保真门禁逐章比对，越界即回退原文。

```mermaid
flowchart TD
    D0[("compose 拼装初稿<br/>main.tex 逐章")]

    subgraph S1["① 结构保护 · writer.py"]
        direction TB
        M1["结构 mask<br/>表格 / 公式 / 图 → KEEP 占位块"]
    end

    subgraph S2["② 分章 LLM 改写 · DeepSeek flash（thinking 关闭）"]
        direction TB
        L1["Audit → Rewrite<br/>按章节范式改写口吻"]
        L2["Review 复审<br/>首轮稿再润色"]
        L1 --> L2
    end

    subgraph S3["③ 文献检索工具 · 写作链内部调用，前台不可见"]
        direction TB
        T1["function calling<br/>search_literature(topics)"]
        T2["中文主题英译"]
        T3["OpenAlex 主检索<br/>Crossref 降级"]
        T4["元数据核验<br/>仅保留 verified"]
        T5["受控 cite key + bibitem"]
        T1 --> T2 --> T3 --> T4 --> T5
    end

    subgraph S4["④ 保真门禁 · fidelity_ok"]
        direction TB
        G1["数字一致 / 合法派生数"]
        G2["LaTeX 命令白名单 / 引用配对"]
        G3["KEEP 占位块数量与顺序"]
        G4["禁用词 / 套话 / 因果越界"]
        G5{"全部通过？"}
        G1 --> G5
        G2 --> G5
        G3 --> G5
        G4 --> G5
    end

    subgraph S5["⑤ 确定性收尾 · integrate.py"]
        direction TB
        C1["还原 KEEP 占位块"]
        C2["drop_undefined_cites<br/>剔除未定义引用"]
        C3["补齐新增 bibitem"]
        C1 --> C2 --> C3
    end

    D0 --> M1 --> L1
    L1 -.->|"文献章按需调用"| T1
    T5 -.->|"key 放行 + bibitem 回传"| L1
    L2 --> G1
    G5 -->|"是"| C1
    G5 -.->|"否 → 该章回退原文 / 首轮稿"| C1
    C3 --> D1[("改写稿 main.tex<br/>→ PDF / Word")]
    C3 --> D2[("revision_journal.json<br/>quality_report.json")]

    classDef dataNode fill:#f0fdf4,stroke:#22c55e,color:#111;
    classDef maskNode fill:#f0fdfa,stroke:#14b8a6,color:#111;
    classDef llmNode fill:#eef2ff,stroke:#6366f1,color:#111;
    classDef toolNode fill:#f5f3ff,stroke:#8b5cf6,color:#111;
    classDef gateNode fill:#fef2f2,stroke:#ef4444,color:#111;
    classDef cleanNode fill:#fefce8,stroke:#eab308,color:#111;

    class D0,D1,D2 dataNode;
    class M1 maskNode;
    class L1,L2 llmNode;
    class T1,T2,T3,T4,T5 toolNode;
    class G1,G2,G3,G4,G5 gateNode;
    class C1,C2,C3 cleanNode;
```

一句话记住：**先给结构戴保护罩（KEEP 占位），再让 LLM 改写，译出的新文献经核验才发 key，改完过门禁——数字、命令、引用、占位块任一项越界就回退原文，最后确定性还原并补齐 bibitem**。正文的数字仍全部来自 `results/*.json`，写作层只做"翻译"，不做"创作"。

- **保真层**（`contracts.py` / `guard.py`）：确定性检查占位符、数字一致、引用配对、因果越界、报菜名与套话，结果写到 `paper/quality_report.json`。数字检查会识别合法派生数（描述统计、极差），不误伤。另有三条源自写作课程资料的规范提醒（均 `low`，不阻塞构建）：变量定义三要素（Variable/Definition/Source）、前视/时点口径、异质性分组的组间差异检验（diff/t-test）。
- **写作层**（`writer.py`）：按章节用 LLM 改写为标准实证论文口吻（摘要四层、引言问题—方法—发现—贡献、文献述评缺口链、结论发现—边界—含义），每章做数字 + LaTeX 命令保真比对，改动或命中禁用词即回退原文；改动台账写到 `paper/revision_journal.json`。
- **文献检索工具**（`lit_tools.py`）：写「文献述评 / 理论分析」时，LLM 通过 function calling 自主调用 `search_literature` 检索真实文献，新引用键自动放行、bibitem 自动补齐；检索结果不放在网页前台。
- **B 定位 + 来源切换**：正文按标准实证论文写，合成数据的说明下沉到数据节并只在首页标"演示数据"；用户上传数据则不标。固定 DID 基准（`has_truth=True`）保留真值叙事，因为它是方法学 benchmark。

关闭改写只跑门禁：`ECONLAB_NO_LLM_WRITE=1`。LLM 密钥可写入 gitignore 忽略的 `.env.local`（`LLM_API_KEY`），默认端点为 DeepSeek flash；详见 `docs/text-quality-plan.md` 与 `docs/text-quality-report.md`（含 10 条现场缺陷的逐条验收与真实验证数据）。

---

<a id="testing"></a>
## 🧪 测试与验证

### 单元测试

```bash
.venv/Scripts/python.exe -m pytest -q     # 222 passed
```

GitHub Actions（`.github/workflows/ci.yml`）在 main 分支 push 与所有 PR 上并行跑两条线：222 个单元测试（含 golden 系数重算）与评测器自检（110/110）。CI 跑在 `windows-latest`，因为测试硬编码 `.venv-analysis/Scripts/python.exe`；CI 不注入 LLM 密钥，写作层自动降级走模板，已实测无密钥下 222 项仍全过。

其中 `test_fixture_golden.py` 会在分析环境里重跑全部 DID 脚本，逐个核对 40+ 个系数与内容哈希——这是唯一能抓住"库升级把论文数字悄悄挪了"的测试。

其余各组覆盖：IV 诊断（表 4s 四行与判定分支）、快速任务的解读块、阅读段落顺序、文字描述的变量角色识别与列名强校验、组件化选择性执行、期刊结构门禁，以及写作层文献检索的工具调用、新键放行与 bibitem 收集。


### Agent 评测（110 条测试集）

`tests/benchmark/` 是一套随仓库交付的评测资产：实证 60 条 + 文本 40 条，正负例各 50。每条都标注**预期答案 / 预期文档 ID（结果 JSON）/ 预期分块 ID（系数行）**，字段字典见 `tests/benchmark/README.md`。评分器自检、真实跑评测、出报告的命令：

```bash
.venv/Scripts/python.exe tests/benchmark/run_eval.py --validate   # 110/110 方向正确
.venv/Scripts/python.exe tests/benchmark/run_eval.py --trials 1               # 确定性生成
.venv/Scripts/python.exe tests/benchmark/run_eval.py --llm-write --trials 1   # LLM 改写生成
```

两套真实运行的结果（各 1 轮，报告随仓库交付）：

| 生成方式 | 总分 | pass@1 | 失败 case | 报告 |
| :--- | ---: | ---: | ---: | :--- |
| 确定性模板（默认） | **100 / 100** | 100% | 0 | `docs/eval-report.md` |
| LLM 改写（DeepSeek） | **97.1 / 100** | 95.45% | 5 | `docs/eval-report-llm-write.md` |

LLM 生成的 5 条失败**全部落在「改写质量（成对比较）」**，是两版质量接近时评审在 candidate / reference / tie 之间的判定波动，不是数字算错——检索 4 项、数值精确一致、硬伤门禁均为 100%。逐 case 证据、调优顺序与完整指标表见两份入库报告 `docs/eval-report.md` 与 `docs/eval-report-llm-write.md`；`tests/benchmark/reports/` 下的 `summary.json` 与 `cases.jsonl` 是本地运行产物、不入库（跑上面命令可重新生成）。

---

<a id="status"></a>
## ✅ 当前完成度

- ✅ **两套研究设计**：面板回归与 DID 两条流水线，界面与估计脚本分离。
- ✅ **三层分析方案**：必做描述统计与基准四列 + 中介 / DID + 异质性 / 十类稳健性，跳过项留痕。
- ✅ **数字可信链路**：正文数字全部内容寻址、过保真门禁；`analysis.do` 复刻本次实际跑成的列。
- ✅ **期刊体例写作**：摘要 / 引言 / 文献述评 / 结论按范式组织，批注下沉网页，Word 与 PDF 逐字一致。
- ✅ **文字质量写作层**：保真门禁 + 分章 LLM 改写 + 文献检索核验，越界回退原文。
- ✅ **组件化与快速任务**：C1–C7 独立工作流；六类快速摸数任务。
- ✅ **评测体系**：110 条测试集，确定性 100 / 100 + LLM 改写 97.1 / 100；单元测试 222 passed。
- ⚠️ **数据边界**：内置示例为合成面板；真实选题的制度背景与主题文献需作者补充，系统不编造。
- ⚠️ **外部模型依赖**：写作层需 LLM 密钥；无密钥自动回退模板，不阻塞主流程。

---

<a id="limits"></a>
## ⚠️ 当前边界

- 识别策略是"固定效应 + 条件独立假设"，外加一套可选的干净 DID（处理组列 × 政策年）。RDD、交错采纳（staggered）的事件研究**还没做**。2SLS 出现在稳健性检验里，系数进表 8，识别检验单列一张表 4s（Anderson 规范相关性 LM 检验不可识别、Cragg–Donald Wald F 判弱工具，临界值用 Stock–Yogo 10% 最大 IV 偏差的 16.38）；但工具变量多于一个时真正的 CD 是最小特征值，本工具只能给单工具情形的解析值，多工具时该行**留空**并在表注里写明"需用 `ivreg2` 复核"，不编数。正文的识别讨论仍按固定效应写法组织。
- 题目与协议尚未接 LLM。接上模型后替换的是"谁写 estimate 脚本"，执行器、SDK 契约、表格渲染、验核门禁都不变。
- 论文正文的**写作结构与语体**已按标准期刊改造（摘要/引言/文献述评/结论），但围绕具体选题的**制度背景与领域文献综述**无法从数据反推：文献述评一节只梳理真实存在的方法论文献，并明确注明主题文献需作者按选题补充。系统不会编造引用或研究背景。
- 稳健性里"勾了但这份数据上做不了"的项不会静默消失：`_plan.json` 的 `t4_skipped` 记原因（样本不足 / 缺列 / 缩尾后与基准完全相同…），表注与正文一律按**真正跑成的列**写。单项失败只让那一列消失，不会让整篇论文失败。
- 没有单独的个体 id 列时，组内滞后按"取值最多的固定效应"当单位；如果那一列恰好是年份列，就显式放弃滞后而不是把年份当单位（早先这里直接抛 ValueError）。
- 中介用三步法，检验统计量给了 Sobel / Goodman / Aroian 与 Bootstrap 四套；**没有**做工具变量中介（这仍写在正文的局限里，没有假装做过）。
- 推断口径比较表的七列是常见的七种做法，不是穷举：没有系统聚类（Conley）、没有 wild cluster bootstrap。年份数很少时（<20）按年份聚类的标准误本身不可靠，正文会点明这一点。
- 分位数回归的固定效应按基数分流：低基数（≤60 组）放虚拟变量真估，高基数不吸收、只记进 `fe_not_absorbed`。想让高基数面板也能跑分位数，得先在手写脚本里做组内变换——这条没做。
- `analysis.do` 复刻的是**这次实际跑成的列**，包括缩尾、滞后、子样本、2SLS、加权、平方项、分位数、异质性分样本、中介三步法、DID 静态/事件/安慰剂；但它是"照着计划重写一遍 Stata 代码"，不保证与 Python 结果逐位相同（缩尾的插值方式、`reghdfe` 与 `pyfixest` 的自由度调整会有小差）。
- 安慰剂检验按单位重抽处理组，适用于处理状态在样本期内稳定的设计；交错采纳的政策需要另写重抽逻辑。

---

<a id="roadmap"></a>
## 🌱 后续优化方向

- 🚧 **交错采纳 DID**：接入 Callaway–Sant'Anna 估计与相应的事件研究、安慰剂重抽逻辑。
- 🚧 **进阶识别策略**：RDD 与更一般的准实验设计。
- 🚧 **更全的推断口径**：系统聚类（Conley）、wild cluster bootstrap。
- 🚧 **工具变量中介**：在三步法之外补 IV 中介路径。
- 🚧 **高基数分位数回归**：在手写脚本里做组内变换，让高基数面板也能跑分位数。
- 🚧 **题目与协议接 LLM**：由模型生成 estimate 脚本，执行器 / SDK 契约 / 验核门禁保持不变。
- 🚧 **主题文献综述**：在现有真实方法论文献之外，按具体选题补充可核验的领域文献。

---

<a id="contributing"></a>
## 🤝 参与协作

多人开发请先看 [CONTRIBUTING.md](CONTRIBUTING.md)：环境搭建、分支命名、提交规范、PR 要求与数据合规。

简要流程：`git checkout -b feature/xxx` → 改完跑 `pytest -q` → 提 PR 并至少一位成员审阅 → 合并回 `main`。
