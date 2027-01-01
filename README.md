# HeuristicEEG

Heuristic Learning (HL) for EEG decoding. 根据训练反馈构造、改写、组合和选择可执行的启发式程序，推理阶段不需要 LLM。

本仓库包含两套独立的 EEG 实验，各自拥有不同的任务、数据划分、代码和报告。

## 1. PhysioNet-MI · 四分类运动想象

109 名被试，9,837 个试次；按被试固定划分 70 / 19 / 20。50 个独立候选程序，覆盖 R1–R9。

![PhysioNet-MI balanced accuracy](physionet_mi/figures/ba_comparison.svg)

![R1–R9 candidate performance](physionet_mi/figures/r1_r9_performance.svg)

- 原始正式测试 BA：64.61%。
- 验证集最佳：60.62%（R7.2）；该程序回顾性 Test BA 为 66.99%。
- 回顾性 Test BA 最高：67.55%（R7.3）；REVE 64.80%、MIND 61.40% 为文献参考，MIND 使用不同被试划分。

[实验报告与方法](physionet_mi/README.md) · [续研记录](physionet_mi/rounds/README.md) · [完整候选数据](results/visualization/) · [复现协议](physionet_mi/protocol.md)

## 2. Shin2017A · 左右手二分类

29 名被试，1,740 个试次，五折跨被试评估。不限体积主分析 Accuracy 为 67.46%，5 KB 版本观察值为 69.46%，EEGNeX 参考值为 67.32%。统计区间跨过零，未证明显著优越性。

[实验报告](shin2017a/README.md) · [方法](shin2017a/study/methods.md) · [模型](shin2017a/models/) · [结果](shin2017a/results/) · [图表](shin2017a/figures/)

## 仓库结构

```text
HeuristicEEG/
├── physionet_mi/        # PhysioNet-MI 四分类：代码、模型结果、图表、R1–R9
├── shin2017a/           # Shin2017A 二分类：代码、模型、五折结果和图表
├── results/visualization/ # PhysioNet-MI 回顾性归档（保留历史路径）
└── tests/              # PhysioNet-MI 回归测试
```

### 复现

PhysioNet-MI：在仓库根目录运行。

```bash
python -m pip install -r physionet_mi/requirements.txt
python -m physionet_mi.replay
python -m physionet_mi.retrospective.export
node physionet_mi/figures/render_overview.mjs
```

Shin2017A：进入独立工作目录运行。

```bash
cd shin2017a
python -m pip install -r requirements.txt
python replay.py --report
```

原始实验代码、参数和数据文件保持原有内容。Shin2017A 原根目录路径现位于 `shin2017a/`，历史版本仍保留在 Git 提交中。两套实验的分数不能直接混为同一排行榜。

Inspired by [Learning Beyond Gradients](https://github.com/Trinkle23897/learning-beyond-gradients) and [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/).
