# econlab 协作开发规范

本文件约定多人协作的基本规则。目标是：任何人 clone 下来都能跑通测试、改动可审查、出错能回滚。

## 1. 环境搭建

```bash
# 1. 进入项目目录
cd econlab

# 2. 创建两个虚拟环境（分析环境装 matplotlib/pandas 等，Web 环境装 fastapi/uvicorn）
python -m venv .venv
python -m venv .venv-analysis
.venv/Scripts/python.exe -m pip install -e ".[dev]"
.venv-analysis/Scripts/python.exe -m pip install -e ".[dev]"

# 3. 跑测试确认环境可用
PYTHONPATH=src .venv/Scripts/python.exe -m pytest -q    # 应全部通过

# 4. 启动网页（可选）
PYTHONPATH=src .venv/Scripts/python.exe scripts/serve.py --port 8765
```

依赖版本见 `pyproject.toml`。语音识别模型不入库，用 `scripts/setup_asr.py` 单独下载。
真实数据、运行产物、参考论文全文均被 `.gitignore` 排除， clone 后需要自己准备。

**克隆 CNB 私有仓库**（CNB 只支持 HTTPS + 访问令牌，不支持 SSH）：

```bash
# 用户名固定填 cnb，密码填在 CNB「个人设置 → 访问令牌」创建的令牌
git clone https://cnb.cool/<组织>/<仓库名>
```

令牌按需勾选「仓库读写」权限并设置到期时间；第一次推送成功后可用
`git config credential.helper store` 让本机记住凭据（注意这会明文存储令牌）。

## 2. 分支规则

- `main` 是稳定分支，**禁止直接 push**，所有改动通过 PR/MR 合入。
- 分支从最新的 `main` 切出，命名格式：

| 类型 | 格式 | 示例 |
|---|---|---|
| 新功能 | `feature/<简短描述>` | `feature/stepwise-controls` |
| 修复 | `fix/<简短描述>` | `fix/table-note-align` |
| 文档 | `docs/<简短描述>` | `docs/contributing-guide` |
| 实验 | `exp/<简短描述>` | `exp/heterogeneity-values` |

```bash
git checkout main
git pull origin main
git checkout -b feature/your-change
```

## 3. 提交规范

采用 Conventional Commits，一条提交只做一件事：

```
<type>(<scope>): <中文简述>

[可选正文：为什么这么改，不只是改了什么]
```

常用 `type`：`feat` 新功能、`fix` 修复、`docs` 文档、`test` 测试、`refactor` 重构、`chore` 杂项。
示例：

```
fix(tables): 把 adjustbox 包住整个 threeparttable，修复表注漂移
feat(brief): 支持「东中西部」多分类异质性分组
```

## 4. PR / MR 要求

提 PR 前必须自查：

1. **测试通过**：`PYTHONPATH=src .venv/Scripts/python.exe -m pytest -q`
2. **数字可审计**：改动写作模板时，正文里出现的每个数字仍须来自 `results/*.json`，不得写死；
   有对应的 claim 门禁测试就补一条。
3. **不编造**：不新增虚构的文献引用、制度背景或变量名；认不出的输入进 unresolved，不猜。
4. **描述清楚**：PR 说明写清「改了什么 / 为什么 / 怎么验证」，涉及论文正文的附上生成稿截图或 PDF。

PR 至少一位成员审阅后再合并；合并用 Squash，保持 `main` 历史线性。

## 5. 数据与合规

- `data/uploads/`、`data/*.csv`、`models/`、`runs/` 里的真实数据、语音模型和运行产物**一律不入库**。
- 参考论文的全文提取（`docs/pdf_reading/`）因版权原因不入库，本地保留即可。
- 涉及真实研究数据时，确认数据使用授权；不要把含个人信息、未公开数据的文件提交或推送到公开仓库。
- 需要共享示例数据时，脱敏后放入 `fx/` 或 `data/demo_upload.csv`，并在 PR 里说明数据来源。

## 6. 冲突与回滚

- 分支落后于 `main` 时先 `git fetch origin && git rebase origin/main`，不要在旧基础上硬推。
- 改坏了用 `git revert <commit>` 生成反向提交，不要 `reset --hard` 后强推公共分支。
- 不确定时先在群里问一声，比覆盖别人半天的活便宜得多。
