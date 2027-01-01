# HeuristicEEG

## PhysioNet-MI 四分类实验

**EEG-HL 实测平衡准确率 64.61%**，95% 被试 bootstrap 区间为 58.66%–70.41%。使用全部 109 名被试、9,837 个四秒窗口，按 REVE 的 70 / 19 / 20 固定被试划分。测试前锁定程序和参数。REVE 与 MIND 的分数仅引用论文。

HL 是用实验反馈改写和选择程序的学习范式。本次 EEG-HL 从 70 名训练者的错误中构造四分类规则，和下方早期 Shin 二分类及其跨库迁移实验分开报告。

[实验报告与方法](physionet_mi/README.md) · [主图 PDF](physionet_mi/figures/physionet_mi.pdf) · [逐被试结果](physionet_mi/results/subjects.csv) · [混淆矩阵](physionet_mi/figures/confusion.png)

![PhysioNet-MI 四分类实测与论文参考](physionet_mi/figures/physionet_mi.png)

**[六轮续研与逐人对比](physionet_mi/rounds/README.md)**　同一验证集上，平衡准确率从 57.09% 提高到 60.62%（+3.52 个百分点），19 人中有 15 人提高。上方测试成绩属于原程序。后续[回顾性测试分析](results/visualization/README.md)复用了测试集，覆盖 51 个清单条目、50 个独立程序，未据此重新选型。

## Shin2017A 左右手运动想象实验

用代码搜索左右手运动想象的解码规则。新解码器只用信号处理、统计量和闭式判别，独立推理只需 NumPy，LLM Token 消耗为零。灵感来自 [Learning Beyond Gradients](https://github.com/Trinkle23897/learning-beyond-gradients) 与 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)。

**Shin2017A 的 29 名被试、1,740 次试次上，预先指定的不限体积版达到 67.46%，原七个模型中最高的 EEGNeX 为 67.32%。** 四个预设档位中，5 KB 版观察值最高，为 **69.46%**。两项差异的区间都跨过零，尚无统计证据证明超过 EEGNeX。这个结果是当前预算下的实测表现，不能解释为性能上限。

[数据划分](study/split.json) · [实验合同](study/protocol.md) · [数学与生理解释](study/methods.md) · [学习笔记](study/memory.md) · [逐折记录](results/fold_metrics.csv) · [独立复现核对](study/reproduction.json)

## 跨被试主实验

沿用原工程 seed 42 的五折划分。每折在训练被试上拟合，用 3 名验证被试选程序，在完全不同的测试被试上评分。五折等权，每名测试被试有 30 次左手、30 次右手试次，故 Accuracy 和 Balanced Accuracy 相同。表中 F1 为 macro-F1，AUROC 以右手为正类。七个原模型包括五个神经网络和两个传统模型，已逐条核对 12,180 条归档预测及 35 个模型折指标。没有训练或运行神经网络。

| 系列 | 方法 | Acc / BA (%) | AUROC | F1 |
|---|---|---:|---:|---:|
| 进化 | 不限体积，主分析 | 67.46 | .7367 | .6733 |
| 进化 | 1 KB | 64.78 | .6974 | .6457 |
| 进化 | 5 KB | **69.46** | .7602 | .6936 |
| 进化 | 20 KB | 67.46 | .7367 | .6733 |
| 搜索对照 | 随机组合 | 64.83 | .6972 | .6443 |
| 新增传统 | CSP-LDA | 63.27 | .6703 | .6304 |
| 新增传统 | FBCSP | 60.19 | .6483 | .5982 |
| 新增传统 | Log-Euclidean MDM | 59.83 | .6508 | .5946 |
| 原工程 | EEGNeX | 67.32 | .7336 | .6678 |
| 原工程 | DeepConvNet | 66.66 | .7314 | .6605 |
| 原工程 | EEGNet | 63.13 | .6742 | .6311 |
| 原工程 | ShallowConvNet | 62.66 | .6967 | .6215 |
| 原工程 | EEG Conformer | 60.04 | .6378 | .5999 |
| 原工程 | Bandpower + RBF-SVM | 57.90 | .6378 | .5752 |
| 原工程 | Tangent + Logistic | 52.38 | .5397 | .5133 |

![五折平均准确率与配对差值](figures/comparison.png)

**图 1　测试准确率和被试配对差。** 线段为折内按被试重采样 20,000 次的 95% 区间。a 为五折均值，b 为不限体积版减去各对照，单位为百分点。[矢量 PDF](figures/comparison.pdf) · [汇总数据](results/summary.csv) · [配对统计](results/paired.csv)

- 主分析相对 EEGNeX 为 **+0.13** 个百分点，95% CI [−2.69, +3.01]，29 人中 15 胜、3 平、11 负。双侧符号翻转检验原始 p = .945，11 项 Holm 校正后 p = 1。
- 相对等调用预算随机搜索为 **+2.62** 个百分点，95% CI [−0.89, +5.97]，校正 p = .487。验证集上的优势没有转化成显著的测试差异。
- 5 KB 相对 EEGNeX 为 **+2.13** 个百分点，95% CI [−0.56, +4.82]，原始 p = .196。[四档事后比较](results/exploratory_caps.csv)校正后 p = 1。5 KB 和不限体积版只在第 3 折不同。这一折验证分数从 71.67% 降至 70.56%，测试从 60.56% 升至 70.56%。5 KB 版在该折只用标记前后各 2 秒的电位变化，可能利用了提示相关信号。
- 训练集在折间重叠，每折测试者只有 5–6 人。区间和检验条件于这次划分及已拟合程序，不能代表重复训练的不确定性。

## 搜索过程、程序大小与效率

先冻结[五折搜索代码](https://github.com/vexpaer/HeuristicEEG/tree/protocol-v1)，再查看开发结果。每折 48 种单算子分别探索空间参考、频谱侧化、相位、时间动态与电位。进化臂优先重组验证错误重合度低、性能好且小的父程序，另评估 40 个二元和 40 个三元程序。随机臂使用相同起点、组合规模、求解器排期和调用预算。没有对测试结果作反馈更新。

**每臂每折 128 个不同程序**。进化臂五折共 640 次拟合，按算子组合去重后 391 种。随机臂也为 640 次，前 48 次每折共用相同设计。开发阶段五折平均最优 BA 从 68.56% 提到 75.67%，随机臂到 71.44%。只跑了一个种子。首次运行共享特征提取及读取共 11.13 秒，进化和随机搜索各用 14.96、7.37 秒。等预算指验证次数相同，未强求等 CPU 时间。这些时间不含代码编写、下载、性能分析和最终确认，未计量开发期 LLM Token。[成本](results/search_cost.csv) · [每次验证和 Pareto 标记](results/trajectory.csv)

![进化轨迹、模型体积与推理时延](figures/search.png)

**图 2　验证进展与部署代价。** a 为每折截至当前的最好验证 BA 再取均值。b、c 为锁定的各方案在相同外折测试集上的准确率。20 KB 和不限档五折均选出同一程序，合并为一个点。[矢量 PDF](figures/search.pdf) · [部署数据](results/deployments.csv)

| 体积限制 | 源码 B | 拟合参数 B | 其他 B | 总量 B 均值 / 最大 | 延迟 ms | 临时内存 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 1 KB | 534.2 | 208.8 | 0 | 743 / 858 | .216 | 1.27 |
| 5 KB | 845.2 | 2814.4 | 0 | 3659.6 / 4973 | .412 | 2.09 |
| 20 KB | 910.8 | 4171.2 | 0 | 5082 / 12085 | .459 | 2.23 |
| 不限 | 910.8 | 4171.2 | 0 | 5082 / 12085 | .459 | 2.23 |

每折独立满足 1 KB = 1,000 B。表内除最大值均为五折均值。源码含空间索引和频带等常量，参数含偏置，不含通用 Python、NumPy、统一读入器和输入 EEG。CPU 单线程、批量 1，三次预热后在 45 次调用上取折内中位数，内存为 tracemalloc 捕获的临时分配峰值。已有七模型只核对归档结果，未推算其历史耗时和内存。延迟从预处理好的完整试次开始计，不包括采集等待。

## 泛化与消融

结构继承自完全不含该人的外折。两种个体校准只重新拟合参数。跨轮使用第 1、3 轮训练，第 5 轮测试。**没有跨天复测**，跨轮只作为跨会话的近似。不同测试集合的分数应分开解读，直接横向比较请看最后一列。

| 不限体积版 | 测试数 | Accuracy | AUROC | 同一批 232 次测试的 Accuracy |
|---|---:|---:|---:|---:|
| 同被试，每轮前 12 次训练、后 8 次测试 | 696 | 65.67% | .7088 | 65.75% |
| 同被试，跨轮 | 580 | 60.10% | .6562 | 63.08% |
| 未见被试，无个体校准 | 1740 | 67.46% | .7367 | 63.75% |

![被试分布、相同试次泛化与时间消融](figures/generalization.png)

**图 3　个体差异与信号来源。** a 每名被试 60 次，两模型在同一人上配对，分隔线为外折边界。b 固定第 5 轮最后 8 次。c 保持入选程序不变，训练与测试同时将窗外信号置零再拟合，线段为 95% 被试 bootstrap 区间。仅保留 2–10 秒降至 61.39%，不能排除视觉提示或运动准备的作用。换成统一 LDA 得 66.18%，只保留第一个算子得 61.86%。[矢量 PDF](figures/generalization.pdf) · [被试数据](results/subjects.csv) · [全部消融](results/summary.csv)

## 单独的反馈实验和独立跨库验证

第 0 折自动赢家的 33 个验证错误中有 20 个来自同一被试。训练数据的左右谱差在约 12 Hz、23 Hz 最明显。由此写了三轮共 103 个额外程序，先尝试扣除相邻频带及同侧背景，再增加双极导联的任务期与结束后差分，最后尝试用符号投票和早晚分段压缩。第三轮同分但更大，保留第二轮。额外提取及搜索约 18.75 秒。**只在第 0 折确认**，未用这条支线改写五折主分析。完整过程见 [学习记录](study/memory.md) 和 [锁定提交](https://github.com/vexpaer/HeuristicEEG/tree/manual-lock)。

- 第 0 折验证 3 人，自动版 81.67% → 第一轮 82.22% → 第二轮 85.56%。最终未见 6 人、360 试次上分别为 70.83%、70.83%、72.78%。本折 EEGNeX 为 75.28%。移除第二轮的结束段差分回到 70.83%，移除曲率项反而得到 73.33%。消融仅用于解释，未据此更改模型。
- [EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/) 用单独的 4 秒版本，只在 Shin 第 0 折训练的 20 人上拟合。官方 327 个 EDF 均核验 SHA-256，4 人因记录规格或事件窗不完整排除。独立 105 人、4,725 次的 **Accuracy 61.84%**，95% CI [59.62%, 64.15%]，BA 61.84%，AUROC .6661，macro-F1 .6184。未在目标数据上拟合或调阈值。任务时长和通道布局不同，不能和 Shin 分数直接排名。[纳排记录](results/external.json) · [逐次预测](results/external.csv)

![频谱诊断、Pareto 解、手工学习和跨数据集分布](figures/diagnostics.png)

**图 4　从开发证据到独立验证。** a 第 0 折 20 名训练者的左右中心区 log 功率差，右手标记取正、左手取负，阴影为 5,000 次被试 bootstrap 逐点 95% 区间。b 该折 128 个候选，绿色标出同时考虑准确率、大小和延迟的非支配解，延迟维度未画出。c 仅为补充支线。d 直方图每人一次，虚线为 50%，实线为均值。[矢量 PDF](figures/diagnostics.pdf) · [频谱数据](results/development_effect.csv)

## 使用与复现

### 单次推理

已导出的 [各折程序](models/) 独立工作，无网络、无 LLM、无训练框架。例如输入为原工程预处理后的 30 × 2800、200 Hz 的单试次 .npy，按 [通道顺序](study/split.json) 排列。只需 NumPy。输出为类别和有符号分数，大于零判为右手。请只执行可信程序。

~~~powershell
python -I decode.py models/fold0/HL5 trial.npy
~~~

任意历史候选可从已归档算子和参数生成独立的 predict.py、weights.bin 两个文件。下例分别提取第 0 折自动赢家和手工支线赢家。生成工具使用项目依赖，解码过程不需要它。

~~~powershell
python export_candidate.py results/fold0/evolution 96 .local/export96
python export_candidate.py results/manual/r2 17 .local/export17
~~~

### 复算与重跑

在新克隆中使用 Python 3.13 和 PowerShell 7。仅复算表格、图和回归测试不需要 EEG 或联网下载数据。图另有可编辑的 SVG 和 PDF。

~~~powershell
python -m pip install -r requirements.txt
python replay.py --report
~~~

全流程需只读访问原工程的 data/preprocessed/Shin2017_hBCI、outputs/shin2017_unimodal_seed42、共享被试 ZIP 与对应代码。公开数据通过 curl 下载到被忽略的 .local，私有 Shin 文件和神经网络权重不随仓库分发。复现会重写当前克隆内的输出，建议使用单独克隆，清空缓存时只处理该克隆。运行前请确认数据使用权限。

~~~powershell
$env:EEG_BENCH = 'E:\eeg-fnirs bench'
python replay.py
~~~

用独立克隆从空特征缓存、已校验的 EDF 重跑。对比了 134 份程序、系数、预测和汇总文件，以及 13 份去计时字段的程序日志，均匹配。两次计时会不同。在原克隆可运行 `python verify_replay.py <复现克隆目录>`。详见[复现记录](study/reproduction.json)。后续实验请从 [学习笔记](study/memory.md) 继续，现有测试集已揭示，新方法需另留未见确认数据。

### 工程索引

| 内容 | 文件 |
|---|---|
| 数学、生理假设、限制与数据引用 | [方法](study/methods.md) |
| 数据契约和来源 | [导入](data.py) · [原工程哈希](study/reference_sources.json) |
| 规则编译、拟合和自动重组 | [grammar.py](grammar.py) · [search.py](search.py) · [经典对照](classics.py) |
| 三轮人工改写 | [诊断](diagnose.py) · [第一轮](manual.py) · [第二轮](refine.py) · [第三轮](compact.py) |
| 全部候选、参数、验证误差与测试预测 | [五折目录](results/) · [示例候选档案](results/fold0/evolution/programs.json) |
| 评估、效率、迁移和统计 | [evaluate.py](evaluate.py) · [profile_models.py](profile_models.py) · [external.py](external.py) · [analyze.py](analyze.py) |
| 绘图及回归保护 | [figures.py](figures.py) · [tests](tests/) |

**数据边界。** 按要求复用已预处理输入。原工程上游使用过 ICA 与 ICLabel，无法把从原始采集开始的整条链称作无预训练模型。仓库中的新搜索、拟合和解码均不使用神经网络、梯度下降或预训练模型。
