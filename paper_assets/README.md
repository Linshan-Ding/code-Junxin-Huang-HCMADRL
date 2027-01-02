# paper_assets：论文数据、图表与表格生成

[返回仓库使用指南](../README.md)

这里保存论文图表的生成工具与聚合数据。训练方法、依赖和实验入口见根 README；本指南说明如何从**已有实验结果**重生成论文产物，不需要先训练模型。

论文仓库 `Junxin_Huang_HCMAGRL_RMS_FRT` 保存稿件源码、类文件、参考文献，以及编译所需的图、表格与宏。代码仓库负责生成这些产物；论文编译读取生成后的 PDF 和 TeX 文件，不直接读取原始实验 CSV。

## 工业案例论文导出

工业电机案例使用独立的 `industrial_case` 流程。数据来源、完整训练／基线／评测步骤、断点恢复和计算预算见[根 README 的十节复现手册](../README.md#工业电机案例)。本节负责将正式结果转换为论文产物；不通过旧的 `build_data.py` 或 `make_tables.py` 聚合。

```text
公开来源与派生参数 → MOTOR_FULL 输入
    → 75 次学习方法训练＋规则／TwoStage／NSGA-II
    → 107 份评估记录与事件轨迹
    → full/aggregate：detail、summary、portfolios、sensitivity、manifest
    → run_07_export_paper.py：正式门槛检查＋图表／表格／宏／结果文字（默认不着色）
    → run_08_compile_check.py：main.pdf＋main.log＋check.py
```

### 导出前检查

- 已完成根 README 第 3—8 节，或 `scripts/industrial/run_all.py`，保留全部正式记录。`run_all.py` 只生成实验数据，不自动写入论文。
- 在 [运行设置](../scripts/industrial/_settings.py) 中确认 `RESULT_ROOT` 和 `PAPER_ROOT`。前者与训练时一致且不包含 `full/` 后缀；后者必须包含 `main.tex`。
- `PAPER_ROOT` 默认使用 `HCMAGRL_PAPER`，未设置时指向代码仓库的兄弟目录 `Junxin_Huang_HCMAGRL_RMS_FRT`。新入口不依赖旧工具的 `HCMAGRL_CODE` 默认值。
- 正式导出重新核验原始运行记录、签名、预算和轨迹，**仅保留聚合 CSV 不足以重新导出工业案例**。这一点与下文可直接利用已有聚合 CSV 重绘的原合成实验不同。

### 第 07 步：导出图表、表格和结果宏

从**代码仓库根目录**运行；其他设备替换解释器与仓库路径：

```powershell
Set-Location 'D:\Python project\code-Junxin-Huang-HCMADRL'
& 'E:\anaconda3\envs\python3.13\python.exe' scripts/industrial/run_07_export_paper.py
```

**输入：**`RESULT_ROOT/full/` 的清单、参考值、107 份正式评估和数据来源参数。**成功判据：**退出码 0、日志中显示正式导出完成及 `[FINISHED]`，并核对下表。**耗时：**通常秒级至分钟级；此步骤不训练模型、不搜索新解。**重跑行为：**重新审计并覆盖本次工业案例的派生产物。

| 输出位置 | 内容 |
| --- | --- |
| `paper_assets/figures/data/industrial/` | 本次正式聚合 CSV 和完整性清单副本 |
| 论文 `tables/industrial_case.tex`、`industrial_cost_fit.tex`、`industrial_modules.tex` | 来源参数、成本拟合、完整模块表 |
| 论文 `tables/industrial_results.tex`、`industrial_runtime.tex` | 方法比较、运行时间和原矩阵成本重算表 |
| 论文 `tables/industrial_result_figures.tex`、`industrial_findings.tex` | 结果图引用和由实际数据生成的比较文字 |
| 论文 `macros/industrial-results.tex` | 数值宏及正式结果就绪标记 |
| 论文 `figures/fig_industrial_system.pdf` | 五工位和逻辑模块示意图 |
| 论文 `figures/fig_industrial_performance.pdf` | Pareto／固定调度时间敏感性组合图 |
| 论文 `figures/fig_industrial_gantt.pdf` | HMAGRL 种子 42、平衡权重与 TwoStage 甘特图；正文已不使用，导出后不必提交到论文仓库。绘图代码所在的 `industrial_case/export.py` 计入实验结果签名，因此未作改动 |
| 本目录 `figures/_proofs/industrial/*.png` | 三张图的目检稿 |

导出使用已有 NumPy／Pandas／Matplotlib 环境，示意图也是 Matplotlib 矢量图，不需要先编译 TikZ。PDF 最终宽度为 164.6 mm。新增案例只有少量代表解，绘制实际非支配点，不对稀疏点做核密度估计；原合成实验 Pareto 联合图的特殊样式继续保留。

覆盖范围限于工业案例独立命名的表格、宏、图片及上述工业聚合目录，原实验产物不受影响。产物默认不着色；要把它们标成修订文字时，用底层命令 `python -m industrial_case export-paper --profile full --revision-color blue`。只持有导出的两张结果表而没有聚合 CSV 时，`python3 scripts/make_industrial_macros.py` 用同一公式（`industrial_case/macros.py`）从表格重建 `macros/industrial-results.tex`。同样只持有已审计产物时，`python3 scripts/make_industrial_figures.py` 编译 Figure 15 的 TikZ 源码（`industrial_case/figures/fig_industrial_system.tex`），用论文中的方法名从表格自身数值重写两张结果表，并按 `figures/data/industrial/plotted.json` 重绘 Figure 16；JSON 中甘特图的两个调度只供 `verify_model_accounting.py` 核对，正文已不使用甘特图。该 JSON 由 `python3 scripts/recover_industrial_plots.py` 从论文仓库历史版本（默认 `48f3cfb`）中审计导出的两张矢量图读出，需要 PyMuPDF；写出前会核对公开需求与加工时间、各工位安装与拆卸的众数时间，以及结果表中的确定性方法数值。三者都调用 `industrial_case/export.py` 的同一绘图与制表函数，之后正式导出得到的图表风格相同。记录齐全仍可能存在不可行运行，应同时查看可行率和有效样本数，不删除失败记录。

### 第 08 步：编译、检查与目检

**前置条件：**论文源码及其引用产物齐备。正式实验完成后编译正式稿；也可独立运行本步骤检查当前“待完整实验”草稿。

```powershell
& 'E:\anaconda3\envs\python3.13\python.exe' scripts/industrial/run_08_compile_check.py
```

编译器查找顺序为：`_settings.py` 中的显式 `LATEX_COMPILER` → PATH 中的 Tectonic → 本机已有捆绑 Tectonic → PATH 中的 `latexmk`。显式路径错误会直接报错；未找到工具时提示设置路径，不自动安装。Tectonic 保留日志和中间文件，首次使用可能需要联网补齐宏包。

**输出：**论文目录的 `main.pdf`、`main.log` 及其他编译中间文件；启动日志位于 `RESULT_ROOT/runner_logs/`。**成功判据：**编译成功后才调用现有 `check.py`；其输出 `all checks passed.`，整个入口退出码为 0。**耗时与重跑：**有缓存时通常秒级至分钟级；重新编译并检查当前稿件，不更改实验记录。

最后打开 PDF，目检案例参数表、方法比较表、三张图和补充表。`check.py` 不验证科学结论，且 `note` 提示不会导致失败；本机原稿标题／类文件的 overfull 提示需要与新增案例页面的版面问题区分。

PyCharm 可直接右键上述脚本运行，参数留空，解释器使用本机项目 Python。跨平台已选定正确 Python 环境时，可在 Bash 进入代码仓库后执行同名 `python scripts/industrial/run_07_export_paper.py`、`python scripts/industrial/run_08_compile_check.py`；循环、路径解析和编译操作均由 Python 处理。

### 草稿、失败与验证边界

当前正式实验尚未执行，已有稿件保留“待完整实验”说明。零参数第 07 步始终要求正式数据，不会自动退回草稿，也不读取 smoke 数字。

如需重新生成来源表、示意图和待实验占位，底层高级接口仍支持 `python -m industrial_case export-paper --profile full --draft`；使用自定义结果目录时保持与运行设置一致。草稿模式拒绝覆盖已就绪的正式结果。普通复现流程无需执行这个接口。

缺失正式运行、签名不匹配或预算不足时，正式导出在写入论文产物前失败；修复相应上游阶段后重跑。编译失败则阅读本次日志，保留已导出的图表。当前入口验收只执行独立目录的 smoke、失败门槛测试及现有草稿编译，详情见[验证记录](../industrial_case/VALIDATION.md)。

## 生成流程与输入输出

```text
代码仓库 data/、result/（日志、评估 CSV、HCMADRL.xlsx）
    └── scripts/build_data.py
          └── paper_assets/figures/data/*.csv
                ├── scripts/make_tables.py → 论文仓库 tables/*.tex、macros/results.tex
                └── figures/src/plot_*.py  → 论文仓库 figures/*.pdf
                                          → 本目录 figures/_proofs/*.png

figures/src/fig-{architecture,hetero-graph,action-sets,hmagrl-framework,edge-attention}.tex
  + figures/scifig-preamble-v2.tex + figures/scifig-pictograms.tex
    └── scripts/make_schematics.py → pdflatex → figures/figcheck.py
          ├── 论文仓库 figures/<同名>.pdf（图 2 至图 6）
          └── 本目录 figures/_proofs/<同名>{,.check}.png

论文仓库 main.tex + 生成产物
    └── latexmk → main.pdf、main.log
          └── scripts/check.py → 一致性检查结果
```

| 工具 | 输入 | 输出与副作用 |
| --- | --- | --- |
| [scripts/build_data.py](scripts/build_data.py) | `HCMAGRL_CODE` 下的算例、训练日志、评估明细及 Excel | 覆盖本目录 `figures/data/` 下对应的聚合 CSV |
| [scripts/verify_model_accounting.py](scripts/verify_model_accounting.py) | 提交 `c2c632c` 父版本中的 135 个 HMAGRL 检查点（`git show` 读取，不加载 torch）、各运行的 `worker_details.csv`、工业案例 smoke 运行与 `figures/data/industrial/plotted.json` | 覆盖本目录 `figures/data/model_check.csv` 与 `return_identity.csv`；任何约束违反或目标值不符时以非零码退出 |
| [scripts/make_tables.py](scripts/make_tables.py) | 本目录的聚合 CSV | 覆盖论文仓库 `tables/` 下生成的表格和 `macros/results.tex`，文件不带注释头 |
| [scripts/make_industrial_macros.py](scripts/make_industrial_macros.py) | 论文仓库 `tables/industrial_results.tex` 与 `industrial_runtime.tex` | 覆盖论文仓库 `macros/industrial-results.tex`，与 run_07 共用 `industrial_case/macros.py` 的公式 |
| [scripts/make_industrial_figures.py](scripts/make_industrial_figures.py) | `industrial_case/figures/fig_industrial_system.tex`、论文仓库两张工业结果表、本目录 `figures/data/industrial/plotted.json` | 覆盖论文仓库 `figures/fig_industrial_{system,performance}.pdf` 与两张工业结果表（只改方法名，数值不变） |
| [scripts/recover_industrial_plots.py](scripts/recover_industrial_plots.py) | 论文仓库指定历史版本中审计导出的 `fig_industrial_performance.pdf` 与 `fig_industrial_gantt.pdf` | 写入本目录 `figures/data/industrial/plotted.json`；核对不通过时不写出 |
| [scripts/make_submission.py](scripts/make_submission.py) | 论文仓库 `submission.yaml`（作者信息唯一来源）、`main.tex` 的标题、`cas-refs.bib`、本目录 `templates/*.tpl.tex` | 覆盖论文仓库 `submission/{Title_Page,Cover_Letter}.{tex,pdf}` 与 `frontmatter-authors.tex`（`main.tex` 输入的作者块；`anonymous: true` 时为空文件），写出的文件不带注释；`anonymous: true` 时标题页另印正文隐去的 CRediT 分工、数据与代码地址（`repository`）和利益冲突声明；`declarations.title_page_sentence: false` 时投稿信省去“另附标题页”一句，匿名投稿也照此省去；`declarations.originality` 与 `all_authors_approved` 写成整句时替换标准句；投稿信正文三段，依次写研究问题与建模（`problem`），方法与定性结果（`idea`、`result`），本刊近作、本文在其上的推进与读者契合（`fit_statement` 或 `fit_topic`、`fit_citekeys`、`fit_gap`、`significance`）；`fit_statement` 非空时作为第三段开头原样印出，其中的 `\cite{key}` 印成作者–年份引文，所引文献须与 `fit_citekeys` 一致，信末参考文献列表只印这些文献；`fit_statement` 为空时由 `fit_topic` 生成开头；`fit_gap`、`fit_close` 与 `significance` 留空时省略；`closing` 为结尾致谢句，留空时用默认句 |
| `figures/src/plot_*.py` | 本目录的聚合 CSV；部分示例数值直接定义在绘图脚本中 | 覆盖论文仓库同名 PDF，以及本目录 `figures/_proofs/` 中的 PNG |
| [scripts/make_schematics.py](scripts/make_schematics.py) | `figures/src/` 下图 2 至图 6 的五个源码（`fig-architecture`、`fig-hetero-graph`、`fig-action-sets`、`fig-hmagrl-framework`、`fig-edge-attention`）、`figures/scifig-preamble-v2.tex`、`figures/scifig-pictograms.tex` | 在临时目录逐个编译（固定 `SOURCE_DATE_EPOCH`、去掉 PDF 尾部 ID，源码不变则 PDF 逐字节相同），`figures/figcheck.py` 零 FAIL 零 note 且宽度不超过版心 164.6 mm 才放行；覆盖论文仓库 `figures/` 下的同名 PDF，目检稿写入本目录 `figures/_proofs/` |
| [scripts/check.py](scripts/check.py) | 论文源码、图文件、参考文献、最新 `main.log`，以及 `submission.yaml` 与生成的投稿件 | 打印 15 项检查结果（一致性、投稿硬性限制、双盲匿名、投稿包一致性），不修改稿件 |

输入数据主要包括：

- `data/<算例>/`：生成实例维度与统计信息。
- `result/<方法>/<实验>/log.csv`：生成按回合的曲线和运行时间统计。
- `result/<方法>/<实验>/worker_details.csv`：每条训练轨迹的完工时间、成本、环境转移数与回报，供等预算比较和回报恒等式核对；同目录 `config_snapshot.yaml` 给出每回合的 rollout worker 数。
- `result/eval/eval_detail.csv`：生成评估聚合、非支配点及统计检验结果。
- `result/HCMADRL.xlsx` 的 `RL`、`Ablation`、`VS DABC` 工作表：提供多目标指标、胜率及公开 RMSSP 基准数据。

聚合目录已包含 `instances.csv`、`convergence.csv`、`convergence_reference.csv`、`eval_cells.csv`、`pareto_points.csv`、`stats_pairwise.csv`、`budget_aligned.csv`、`budget_curves.csv`、`indicators.csv`、`indicator_winrate.csv`、`benchmark_rmssp.csv`、`runtime.csv`、`model_check.csv` 和 `return_identity.csv`。**仅重绘现有图表时，可以跳过 `build_data.py`，直接使用这些文件。**

重新聚合不会自动运行模型，也不会从新训练的 `.pt` 生成评估 CSV。若替换了实验数据，需要先按输入格式准备相应日志、评估明细与 Excel；部分聚合函数会跳过缺失的训练日志，因此脚本运行成功也不能单独证明实验覆盖完整。

## 环境与路径

### 依赖

Python 数据工具需要 `numpy`、`pandas`、`scipy`、`openpyxl`、`matplotlib`、`seaborn`。论文数据图不依赖 PyTorch、Visdom 或 CPLEX。`check.py` 只使用 Python 标准库（投稿包一致性项另需 `pyyaml`，缺失时跳过并提示）；`make_submission.py` 需要 `pyyaml` 与 `pdflatex`。

示意图需要 `pdflatex` 及 `standalone`、TikZ、pgfplots、AMS 数学包与 `newtx`（TeX Live 自带），`figcheck.py` 另需 PyMuPDF；论文编译需要 `latexmk` 和论文源码使用的 LaTeX 包。数据图本身不要求先安装 LaTeX。字体设置见 [figures/scifig_style.py](figures/scifig_style.py) 和各绘图脚本。

### 路径变量的实际含义

| 环境变量 | 当前默认值 | 影响范围 |
| --- | --- | --- |
| `HCMAGRL_CODE` | `/home/user/code-Junxin-Huang-HCMADRL`，是固定的旧路径 | 仅控制 `build_data.py` 读取的代码仓库根目录 |
| `HCMAGRL_PAPER` | 相对于工具所在仓库的兄弟目录 `Junxin_Huang_HCMAGRL_RMS_FRT` | 表格、宏、PDF 的输出目录，以及论文检查的默认目录 |

`HCMAGRL_CODE` 应指向包含 `data/` 和 `result/` 的**代码仓库根目录**，不是 `result/` 本身。它不改变聚合 CSV 的输出位置；聚合 CSV 始终写入运行中的这份工具链所在的 `figures/data/`。绘图和表格脚本也始终从该目录读取 CSV。

下面的示例显式设置两条路径。命令会写入或覆盖上述生成产物；论文仓库应已存在且包含完整稿件源码。

## PowerShell 操作流程

### 设置环境

以下使用本机默认解释器；其他环境请替换解释器及两个仓库路径：

```powershell
$Python = 'E:\anaconda3\envs\python3.13\python.exe'
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:HCMAGRL_CODE = 'D:\Python project\code-Junxin-Huang-HCMADRL'
$env:HCMAGRL_PAPER = 'D:\Python project\Junxin_Huang_HCMAGRL_RMS_FRT'
Set-Location (Join-Path $env:HCMAGRL_CODE 'paper_assets')

& $Python -m pip install numpy pandas scipy openpyxl matplotlib seaborn pyyaml
```

每个新终端需要重新设置这些变量。下列步骤默认顺序执行，除示意图和论文编译的临时目录切换外，当前工作目录保持为 `paper_assets/`。

### 聚合原始结果（按需）

仅在需要重新从原始数据生成聚合 CSV 时执行；使用仓库已有 CSV 可跳过此步：

```powershell
& $Python .\scripts\build_data.py
if ($LASTEXITCODE -ne 0) { throw '数据聚合失败，请先检查输入文件和路径。' }
```

### 生成表格与结果宏

```powershell
& $Python .\scripts\make_tables.py
if ($LASTEXITCODE -ne 0) { throw '表格生成失败。' }
```

生成的表格覆盖实例、主要目标结果、统计检验、排名、多目标指标、基准对比与运行时间。正文中的结果宏写入论文仓库 `macros/results.tex`；这些生成文件的修改应从上游数据与生成脚本入手，否则重生成时会被覆盖。

### 生成数据图

```powershell
Get-ChildItem -LiteralPath .\figures\src -Filter 'plot_*.py' |
    Sort-Object Name |
    ForEach-Object {
        & $Python $_.FullName
        if ($LASTEXITCODE -ne 0) { throw "绘图失败：$($_.Name)" }
    }
```

PDF 写入 `$env:HCMAGRL_PAPER\figures`，PNG 目检稿写入本目录 `figures/_proofs/`。只重绘某一类图时，也可单独运行相应 `plot_*.py`；这些脚本没有通用的输入输出路径命令行参数。

### 编译并复制示意图

```powershell
& $Python .\scripts\make_schematics.py
if ($LASTEXITCODE -ne 0) { throw '示意图编译或 figcheck 未通过，见 figures/_proofs/*.check.png。' }
```

论文中的示意图都由本目录的 TikZ 源码生成：图 2 至图 6（`fig-architecture`、`fig-hetero-graph`、`fig-action-sets`、`fig-hmagrl-framework`、`fig-edge-attention`）由 `make_schematics.py` 编译，共用 `scifig-pictograms.tex` 中的图元、节点符号与关系线型；图 15 工业产线图（`fig_industrial_system`）由 `make_industrial_figures.py` 编译。图 3 至图 6 早先的 Visio 导出图（`fig-graph-state`、`fig-action-mask`、`fig-framework`、`fig-attention`）正文不再引用，已从论文仓库删除，需要时可从论文仓库的 git 历史取回；`figures/src/` 下与它们同名的 `.tex` 是更早的 TikZ 草稿，不参与构建，也不要编译后复制到论文仓库。

### 编译论文并检查

```powershell
Push-Location $env:HCMAGRL_PAPER
try {
    & latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
    if ($LASTEXITCODE -ne 0) { throw '论文编译失败，请检查 main.log。' }
}
finally {
    Pop-Location
}

& $Python .\scripts\check.py --paper $env:HCMAGRL_PAPER --venue eaai
if ($LASTEXITCODE -ne 0) { throw '论文一致性检查未通过。' }
```

论文仓库只保存 Overleaf 编译和投稿需要的文件，不带说明文档。与它有关的几点记在这里：

- `main.pdf` 和 `submission/*.pdf` 不纳入版本管理。论文仓库与 Overleaf 同步，每次生成都会变化的二进制文件容易与 Overleaf 端的修改冲突，投稿前在本地运行 `make_submission.py` 生成即可。
- 在 Overleaf 中打开 `submission/Title_Page.tex` 或 `submission/Cover_Letter.tex` 后点 Recompile，编译的就是当前打开的文件。Overleaf 编译一个项目里的所有文件时都用作业名 `output` 和同一个保留的目录，因此这两个文件会先遇到正稿留下的 `output.aux`。其中宏包写入的命令（例如 `algpseudocodex` 竖线的 `\pgfsyspdfmark`）它们并不认识，报错满 100 个就会终止，得不到 PDF。模板在 `\begin{document}` 前用 `\let\@input\@gobble` 跳过 `.aux`，所以这两个文件里不能使用 `\ref` 和 `\cite`。`make_submission.py` 编译时先放入正稿的 `main.aux`，用来检查这一点。
- 双盲投稿要同时设置两处：`submission.yaml` 中的 `anonymous: true`，以及 `main.tex` 文档类的 `doubleblind` 选项。`check.py` 核对两者一致。
- `cas-common.sty` 给 `\ead` 配的图标取自 Elsevier 模板包的 `thumbnails/`，论文仓库没有这个目录。`main.tex` 重定义了 `\Ginclude@graphics`，只跳过路径含 `thumbnails/` 的图片，其他图片缺失时照常报错。
- `cas-common.sty` 把自己计算总页数前的 `\clearpage` 注释掉了，页脚总页数会少一页，所以 `main.tex` 改用 `lastpage` 宏包给出的总页数。
- 算法伪代码用 `algpseudocodex` 宏包，语法与 `algpseudocode` 相同，两者不能同时加载。缩进竖线的粗细和颜色由 `main.tex` 中的 `\tikzset{algpxIndentLine/...}` 设定。选项 `noEnd=false` 保留 `end for` 等结束行，去掉该选项则不印结束行，改由竖线末端的折角表示。
- 日志中约 117 pt 的 overfull hbox 来自模板的 `\maketitle`，页面上没有可见溢出，`check.py` 只把它列为 note。

## Bash 等价流程

在 Bash 中执行以下流程，先把两个路径改为实际仓库路径。`python3` 应指向已安装上述依赖的解释器；Windows 的 `E:\...\python.exe` 路径不适用于此示例。

```bash
set -e
export PYTHONUTF8=1
export HCMAGRL_CODE='/path/to/code-Junxin-Huang-HCMADRL'
export HCMAGRL_PAPER='/path/to/Junxin_Huang_HCMAGRL_RMS_FRT'
cd "$HCMAGRL_CODE/paper_assets"

# 仅当需要更新聚合数据时，取消下一行注释。
# python3 scripts/build_data.py
python3 scripts/make_tables.py
for script in figures/src/plot_*.py; do
    python3 "$script"
done

python3 scripts/make_schematics.py
(
    cd "$HCMAGRL_PAPER"
    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
)
python3 scripts/check.py --paper "$HCMAGRL_PAPER" --venue eaai
```

## 图表风格与命名

[figures/scifig_style.py](figures/scifig_style.py) 为常规数据图设置颜色、线型、标记、字号和印刷尺寸；`save()` 统一输出论文 PDF 与本地 PNG。

图 2 系统架构图按 opt-paper-scifig 技能的路线 B 绘制，风格契约为 v2 [figures/scifig-preamble-v2.tex](figures/scifig-preamble-v2.tex)（newtx 字体、Okabe–Ito 配色、节点与线宽层级）。它是方法章的第一张图，也是全文唯一把车间现场和信息系统画在一起的图，所以没有用技能的图标模式，而是画成一幅车间场景插画，图元比方法章其它示意图更具体：

- 图元全部是 TikZ 矢量自绘，以 pic 的形式集中在 [figures/scifig-pictograms.tex](figures/scifig-pictograms.tex)，每类实体只定义一次，不用字体图标，也不用外部图片。
- 车间实体（带夹爪的模块、三色状态灯、工具车、工件、戴安全帽的工人）沿用图 15 的画法，同一实体在两张图里外观一致。状态图小图沿用图 3 的节点符号：黄圆为工序，蓝方为单元，红菱形为模块。
- 配色只用 Okabe–Ito 与图 15 的材质色。四块底板依次是工人时间采集（橙）、决策层（蓝）、车间信息系统（绿）和车间现场（灰色地面）。
- 整张图画单元 m2 正在换装的时刻。上层智能体的票据、终端上的工单和工人手中的模块都是紫色（模块类型 C），MES 看板上和现场 m2 的状态灯都是黄色，读者可以顺着颜色追踪一次换装。
- 编号徽章 1、2、3 标出引言三条贡献所在的环节。橙色线是工人记录的重构时间，黑色线是车间状态与决策，细灰线是物料与人工作业，虚线是离线训练（训练得到的参数 θ 同时送往编码器和两个智能体）。

绘制分图元样张、拓扑、表达三版，逐版编译并用 [figures/figcheck.py](figures/figcheck.py)（技能 `tikz-templates.md` 第 5 节原样复制）检查，要求零 FAIL 零 note；最后另出一张灰度渲染，核对黑白印刷时各环节和四种线仍可区分。图 15 与 `figures/src/` 下的早期 TikZ 草稿沿用旧的 [figures/scifig-preamble.tex](figures/scifig-preamble.tex)，其样式名与 v2 冲突，两份前导文件因此分开存放。统一使用实线，以稀疏标记区分方法。图 7、图 8（`fig_convergence_rl`、`fig_convergence_ablation`）按训练回合绘制，纵轴为完工时间与重构成本除以该算例的公共参考值，即九种方法中 α_t = 1 时最好的评估平均完工时间与 α_t = 0 时最好的评估平均成本。细线为每个回合跨 27 个算例的中位数，粗线为 21 回合中心滑动平均，阴影为四分位距，数据由 `build_data.py` 的 `build_convergence()` 写入 `convergence.csv`。竖线标出 HMAGRL 在等权重下达到族预算的中位回合，读自 `budget_aligned.csv`。图 7 画六个和四个 worker 两条，图 8 只画六个 worker 一条，因为四个 worker 时要到训练末尾才达到消融族的预算。附录 C 的两张图（`fig_convergence_rl_budget`、`fig_convergence_ablation_budget`）以环境转移数除以族预算为横轴（对数坐标，竖线标出族预算），每个点为该运行最近 36 条训练轨迹的均值，细线为跨 27 个算例的中位数，粗线为对数网格上 9 点中心滑动平均，阴影为平滑后的四分位距，数据由 `build_budget()` 写入 `budget_curves.csv`。`fig_efficiency` 的 (b) 图同样按回合绘制，由 `scifig_style.learning_curves()` 完成，但决策步数没有评估参考值，所以每条记录除以同一算例上九种方法中最好的最终值（最后 50 个回合的均值）。各指标所用的参考值及其来源方法记在 `convergence_reference.csv`。正文引用的曲线数值由 `make_tables.py` 的 `convergence_macros()` 与 `budget_tables()` 生成，并断言正文用文字陈述的排序，重新聚合后若排序改变，脚本会直接报错。

[figures/src/plot_pareto_joint.py](figures/src/plot_pareto_joint.py) 移植自仓库根目录的 `plot_pareto_front.py`。正文使用的两张联合分布图保留 seaborn JointGrid 风格、Set1 配色与填充核密度，输出 `fig_pareto_joint_rl.pdf` 和 `fig_pareto_joint_abl.pdf`。与根脚本相比，这里按方法分组、从聚合评估 CSV 取数据、每张图放置两个算例，并绘制非支配前沿连接线；具体差异写在脚本文档字符串中。

另一个 [figures/src/plot_pareto.py](figures/src/plot_pareto.py) 输出 `fig_pareto_rl.pdf` 与 `fig_pareto_ablation.pdf`，属于常规多面板图。两种脚本输出名不同，批量运行不会互相覆盖。

方法名映射在 `scripts/build_data.py` 中定义，包括 `HCMADRL → HCMAGRL`、`TD3 → D-DRL` 及四种消融名称。原始结果目录仍使用旧名称，重命名目录前需要同步处理数据读取逻辑。聚合 CSV 中所提方法的键仍是早期工作名 `HCMAGRL`，论文则称之为 HMAGRL：作图脚本经 `scifig_style.read_data()` 读入时换名，`make_tables.py` 的 `TEX` 与 `industrial_case/macros.py` 的 `TABLE_LABEL` 在制表时换名，因此图表只显示 HMAGRL。

## 等预算比较、统计检验与模型核对

各方法每回合的 rollout worker 数不同：HMAGRL 在 M=4 及 M8_A6 的 12 个算例上为 4、其余 15 个为 6，消融变体为 4，基线为 1，因此 500 回合时 HMAGRL 的轨迹数是基线的 4 到 6 倍。`build_data.py` 的 `build_budget()` 从 `worker_details.csv` 按（回合，worker）顺序累计环境转移数，给出两种对齐：族预算（比较族内各方法 500 回合总转移数的最小值，每个方法取在该预算内结束的最后一个回合），以及 480 条轨迹（6、4、1 个 worker 分别对应第 80、120、480 回合）。对齐点取最近 36 条训练轨迹的均值（24 条作敏感性检查），并保留第 500 回合的训练值，用于与评估值校准。结果写入 `budget_aligned.csv` 与 `budget_curves.csv`。

`make_tables.py` 的 `budget_tables()` 以算例为单位：每个算例的统计量是五个权重上 log(F_HMAGRL / F_X) 的均值，F 使用公共参考值；族内四个比较做精确 Wilcoxon 符号秩检验并作 Holm 校正，27 个算例区组上的 Friedman 检验作为总体检验，不做 Nemenyi。输出 `tables/statistics.tex`（评估、族预算、480 条轨迹三种对齐）、`tables/ranks.tex`（平均秩与 Friedman χ²）、`tables/budget_sensitivity.tex`（24 条窗口，以及只用 α_t ∈ {0,1} 的免参考检验）及对应宏，并断言正文陈述的每个结论，例如基线在三种对齐下均显著、消融中只有类型化异构图在三种对齐下均显著。这是对既有日志的事后分析：等预算处的数值来自随机训练策略，没有对应的评估。

`verify_model_accounting.py` 不运行策略。它从 git 历史读取 135 个 HMAGRL 检查点中保存的调度，映射为第 3.4 节修正后模型的变量并逐条检查约束，要求重算的完工时间与成本与仿真记录完全一致；在全部 1215 个运行的每条轨迹上核对第 4.2.4 节命题的回报恒等式；并核对工业案例的 smoke 运行与已审计甘特图中的两个调度，后一项核对不再写入论文。结果写入 `model_check.csv` 与 `return_identity.csv`，`make_tables.py` 的 `model_check_macros()` 由此生成附录 B 引用的宏。

## 一致性检查与验证边界

`check.py` 覆盖 15 类检查：标签与引用、浮动体引用、图文件存在性、参考文献键与引用、图片缩放、编译日志中的未定义引用和溢出、浮动体定位参数，摘要、highlights、关键词和标题约束，以及双盲稿的匿名检查和投稿包与正文的一致性。

检查器默认使用 `eaai` 规则：双盲评审，启用匿名检查；摘要、highlights 与关键词上限暂用 Elsevier 通用值，尚未与 EAAI 投稿指南核对。`--venue` 还接受 `acme`、`aei`、`cie`、`cii`、`elsevier`、`ieee-trans`、`jms`、`rcim`。这些是脚本内置规则，不能代替投稿时的期刊要求核对。`--paper` 可覆盖 `HCMAGRL_PAPER`，例如：

```powershell
& $Python .\scripts\check.py --paper $env:HCMAGRL_PAPER --venue eaai
```

需要先成功编译论文，生成最新的 `main.log`；缺少日志会报 `FAIL`。出现 `FAIL` 时退出码为 1，无失败时打印 `all checks passed.` 并以 0 退出。部分问题只输出 `note`，例如未引用的文献条目、较大的 overfull hbox 和标题长度提示，仍应人工检查。该脚本不验证实验统计结论，也不能替代 PDF 版面与 PNG 图像的目检。

原合成实验文档最初核验了路径、参数及生成关系，没有重新聚合其数据。工业案例入口本次另有独立 smoke、恢复与错误门槛测试，并通过新编译入口检查了当前待实验稿件；没有启动正式训练或写入正式结果。环境与数据版本变化后，应按相应步骤重新验证实际输出。
