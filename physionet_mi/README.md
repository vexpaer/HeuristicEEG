# EEG-HL 在 PhysioNet-MI 上的四分类实验

[返回 HeuristicEEG](../README.md) · [Shin2017A 二分类](../shin2017a/README.md)

## 总览：R1–R9 的完整程序探索

50 个独立候选程序（51 个清单条目，去掉重复 carryover）。前期 Original、Revised、Integrated / Motor-focused 分别为 R1、R2、R3。

![四分类 BA 对比](figures/ba_comparison.svg)

![R1–R9 验证与测试曲线](figures/r1_r9_performance.svg)

| 方案 | Validation BA | Test BA |
|---|---:|---:|
| 原始锁定程序（R3） | 57.09% | 64.61%（原始正式测试） |
| HL Best Validation（R7.2） | **60.62%** | 66.99%（回顾性） |
| HL Best Test（R7.3） | 60.38% | **67.55%**（回顾性） |
| REVE-Base Fine-tuned | — | 64.80%（论文） |
| MIND-EEG-Large Full fine-tuning | — | 61.40%（预印本） |

R7.2 = `r7_pulses_24`，R7.3 = `r7_pulses_40`，编号按每轮清单顺序。Test 是冻结全部候选后对既有测试人群的回顾性分析，不用于重新选型。MIND 的被试划分不同，图中两条模型参考线均为文献值；不是统一重跑结果。折线按候选清单连接，不代表逐个程序的直接祖先关系。

[完整候选数据](../results/visualization/candidate_metrics.csv) · [谱系](../results/visualization/candidate_lineage.csv) · [逐被试数据](../results/visualization/subject_metrics.csv) · [分析协议](../results/visualization/README.md) · [绘图源码](figures/render_overview.mjs)

## 最佳验证集程序的工作原理

![Pulse-aware EEG decoding](figures/hl_pulse_decoder.svg)

验证集选中的 `r7_pulses_24` 使用 47 种信号视图、三个判别轴及每轴 24 条启发式表达式。共有 50,874 个数值参数（含偏置），FP64 视图系数 406,392 字节，紧凑 JSON 程序图（含组合权重与偏置）3,861 字节，两者合计 410,253 字节（约 410 KB），不含通用信号处理和推理源码及运行时依赖。该无神经网络的解码器在验证集取得 60.62% BA，在回顾性测试中取得 66.99% BA，推理不调用 LLM。图中波形仅为机制示意。

---

## 原始正式实验

**原始研究锁定后只运行了一个测试方案。** 在从未参与本次构造或选择的 20 名测试被试上，EEG-HL 的平衡准确率为 **64.61%**，95% 被试 bootstrap 区间 **58.66%–70.41%**。预测正确 1,165 / 1,803。REVE-Base 微调版论文值为 64.80%，点估计相差 −0.19 个百分点。没有共同的逐试次预测，无法从这个差值推断优劣或等效性。

![EEG-HL 实测、论文报告与逐被试分布](figures/physionet_mi.png)

[主图 PNG](figures/physionet_mi.png) · [矢量 PDF](figures/physionet_mi.pdf) · [总体指标](results/overall.csv) · [逐被试 CSV](results/subjects.csv) · [逐试次预测](results/predictions.csv) · [论文比较数据](results/comparison.csv)

图 a 的圆点表示本次实测，方形和菱形只引用论文。EEG-HL 的误差线是按被试重采样的 95% 区间，REVE 为论文报告的均值 ± 标准差，含义不同。图 b 每行一名测试被试，虚线为合并试次的平衡准确率。两图横轴从四分类机会水平 25% 开始。

**[六轮续研与逐人对比](rounds/README.md)**　同一验证集上，平衡准确率从 57.09% 提高到 60.62%（+3.52 个百分点），19 人中有 15 人提高。上方测试成绩属于原程序。后续[回顾性测试分析](../results/visualization/README.md)复用了测试集，覆盖 51 个清单条目、50 个独立程序，未据此重新选型。

## 1　结果和可比性

| 模型与训练方式 | Balanced Accuracy | 数据性质 | 被试划分 |
|---|---:|---|---|
| **EEG-HL，程序构造与闭式求解** | **64.61%** | 本次实测 | 固定 70 / 19 / 20 |
| REVE-Base，Fine-tuned | 64.80% ± 1.40 pp | 论文值 | 相同被试编号 |
| REVE-Base，Frozen | 53.71% ± 0.52 pp | 论文值 | 相同被试编号 |
| MIND-EEG-Large，Full fine-tuning | 61.40% | 预印本值 | 随机、被试互斥 |
| MIND-EEG-Large，Linear probe | 46.58% | 预印本值 | 随机、被试互斥 |

REVE 数值及误差来自 [El Ouahidi 等，NeurIPS 2025，表 3 与附录 C.5](https://proceedings.neurips.cc/paper_files/paper/2025/file/20a917f77773ac0fa8bea2bdd6606b66-Paper-Conference.pdf#page=9)。MIND 的 FFT、LP 数值及切分说明来自 [Chen 等，arXiv:2612.24072，第 3 节与表 3](https://arxiv.org/pdf/2612.24072#page=9)。MIND 该表没有给出这两个分数的标准差，保留空值。本项目没有下载或运行任何对照模型。

相对 REVE 冻结版的描述性差值为 +10.90 个百分点。相对 MIND 全量微调和线性探测的点估计分别为 +3.21 和 +18.03 个百分点。MIND 的随机划分不能视为相同测试人群。预训练语料、训练预算和预处理也有差异。

| 本次测试指标 | 值 |
|---|---:|
| 平衡准确率，合并全部试次 | 64.6114% |
| 准确率 | 64.6145% |
| Macro-F1 | 0.6461 |
| Weighted F1 | 0.6461 |
| Cohen's κ | 0.5282 |
| 逐被试 BA 均值 ± 被试间标准差 | 64.65% ± 13.81 pp |
| 逐被试 BA 范围 | 36.17%–91.67% |

平衡准确率是四个真实类别召回率的算术均值。主值由 20 人的混淆矩阵相加后计算。按被试等权计算的均值略有差异。区间估计固定解码器，按被试有放回抽 20 人，累加相应混淆矩阵，重复 20,000 次，取 2.5% 和 97.5% 分位数，种子 42。区间只描述测试被试抽样不确定性。

![四分类混淆矩阵，行为真实类别](figures/confusion.png)

左拳、右拳、双拳、双脚召回率依次为 69.40%、67.93%、55.11%、66.00%。双拳最难识别，有 80 次被判成右拳、76 次被判成双脚。[计数 CSV](results/confusion.csv) · [混淆矩阵 PDF](figures/confusion.pdf)

## 2　HL、EEG-HL 和具体实现

| 层次 | 本次实验中的含义 |
|---|---|
| **Heuristic Learning（HL）** | 学习范式。根据任务反馈修改可执行程序，检验新假设，继承有效子程序，记录失败。可改变选择、组合和求解规则。 |
| **EEG-HL** | 该范式在四分类 EEG 上的实例。把运动想象分成三个相互补充的判断，构造信号证据，在训练被试内部识别系统性错误，再调整表达式和决策方式。 |
| **EEG-HL Implementation** | 当前可执行版本。包含 68 种基础信号表示、表达式生成器、残差筛选与组合、33 个候选程序、锁定的程序图和数值参数。换实现或换数据集不改变上层范式。 |

[Learning Beyond Gradients](https://github.com/Trinkle23897/learning-beyond-gradients) 和 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) 启发了这个工作流。原仓库的 [search.py](../shin2017a/search.py) 通过验证错误重叠来组合程序，[学习记录](../shin2017a/study/memory.md) 则记录了观察、改写、保留与淘汰。本次沿用基于反馈修改程序的思想，把生成和编辑过程移到 70 名训练者内部，不继承旧 5 KB 模型或 Shin 的拟合系数。开发中有编程代理主动改写信号算法，也有确定性程序自动生成、筛选和重组表达式。推理时没有 LLM、神经网络、预训练权重或梯度优化。

### 第一次构造　把任务分解为三个判断

单独看左右差可以识别单侧动作，却可能把两种双侧任务混在一起。为此，用三列正交对比编码四种结果。行按左拳、右拳、双拳、双脚排列。

$$
C=\begin{bmatrix}
1/\sqrt{2}&0&1/2\\
-1/\sqrt{2}&0&1/2\\
0&1/\sqrt{2}&-1/2\\
0&-1/\sqrt{2}&-1/2
\end{bmatrix}.
$$

每种信号表示输出三个有方向的响应，分别描述左右拳倾向、双拳与双脚倾向、单侧与双侧倾向。首轮 [34 种表示](signals.py) 包含通道功率相对分布、局部空间差、中央左右和中线对比、早期电位、不同频带的对数协方差等。算法不接收任务轮次、文件名、被试编号或标签顺序。

用训练者编号减一模五形成五个互斥组。每次用 56 人构造基础判别器，在另 14 人上取得响应。组合器用这五批响应和标签学习表达式。另用全体 70 人拟合将来实际调用的基础判别器。每个基础模块仅从对应训练子集估计均值和尺度。令标准化特征为 $Z$，构造 $R=Z-0.5\bar Z_{subject}$，通过线性方程组求解

$$
W=(R^\top R+0.12nI)^{-1}R^\top C_y .
$$

每列用训练集 $ZW$ 的标准差归一化，将尺度和偏置折入权重。被试内中心化只在学习权重时进行，推理无需目标人的其他试次。闭式求解只是证据模块的一部分，程序结构由下面的反馈过程产生。

### 第二次构造　从方向错误中学会使用强度

在训练集内部，早期电位的左右判断 BA 为 80.19%，但单侧与双侧判断只有 55.30%。比较左右和双侧两个响应的绝对值，后一项达到 66.73%。方向的正负能区分动作，响应强度也能提示哪种判断更可靠。于是[新增 20 种表示](revision.py)，包括镜像奇偶分量、忽略极性的响应、早期阶跃、两侧活动强度和相对于窗内较晚波动的对比。还允许组合器生成非线性运算，例如两条证据同号时才保留几何平均，或者让单侧与双侧倾向调制方向分数。首 150 ms 是窗内参照，不等于提示前静息基线。

### 第三次构造　正面处理双拳与双脚混淆

训练阶段深度 16 的组合出现 466 次双拳与双脚之间的直接混淆，左右拳之间为 161 次。为利用手、足相关活动可能存在的外侧与中线差异，[新增 14 种表示](rhythm.py)，比较中央区内外侧频谱、相邻频带曲率、上下半窗变化和相邻电极复相干性。保留一个只使用中央区节律相关算子的分支作验证对照。局部空间投影包含邻近电极信息，不能把它解释为仅采集中央电极。

### 如何生成和选择程序

[组合器](compose.py) 对三个判断分别构造候选表达式。候选包括有符号响应、饱和响应、幅度、方向间强弱比、一致性、同号确认和条件调制。每一步把候选输出标准化后，与当前未解释残差逐点相乘，并按训练被试聚合。保留总体相关强且在多人间方向一致的表达式。每加入一条，用正则化线性方程重新联合求解已选项，再更新残差。最终比较连续对比投影、先分任务再判方向的硬路由、按类中心和尺度判别三种程序结构。不同分支在不同深度保存候选。

| 程序分支 | 候选数 | 构造阶段最高 BA | 验证集最高 BA |
|---|---:|---:|---:|
| 初代，有符号响应组合 | 9 | 64.22% | 55.48% |
| 加入强度与方向交互 | 9 | 65.90% | 56.00% |
| 加入中央节律表示 | 9 | 67.34% | 57.09% |
| 运动区节律对照 | 6 | 43.57% | 35.93% |

这些构造分数使用了学习组合器时的响应，虽然基础模块按人交叉拟合，组合器仍会对这些数据产生乐观偏差。分支的深度和规则也不同，不能把分数增量直接当成某一个算子的因果贡献。[构造反馈](results/construction.json) · [逐分支学习记录](learning.md) · [验证排行](results/validation.csv)

固定验证集选中 **integrated_24_contrast**。三个判断各保留 24 项，合计 72 条表达式，调用 38 种不同的基础表示。令三个组合输出为 $h$，最终取 $\arg\max_k (Ch)_k$。例如左、右任务的第一条表达式要求镜像反对称响应和全窗慢电位同向，双侧判断则引入中央区两段频谱。该实例体现了从错误中发现遗漏的量、改变表达方式、让互补规则组合并择优保留的能力。没有证据表明它能在新设备、新范式或新采集日自动保持本次水平。

## 3　输入、切分与测试隔离

数据来自 [PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/)。109 人各 14 轮，共 1,526 个 EDF、1,526 个对应事件文件和 6 个附属文件。共 3,614,708,069 字节，官方清单中 3,058 个 SHA-256 全部一致。[下载脚本](download.py) 按清单复用已有完整文件，残缺文件用 HTTP Range 续传，不支持 Range 时重取，哈希通过后才替换。原始文件和特征缓存都在仓库忽略的 .local 下。[完整性报告](results/integrity.json)

| 集合 | 被试 | 左拳 | 右拳 | 双拳 | 双脚 | 总数 |
|---|---|---:|---:|---:|---:|---:|
| 构造 | 001–070 | 1,593 | 1,557 | 1,581 | 1,569 | 6,300 |
| 选择 | 071–089 | 435 | 432 | 434 | 433 | 1,734 |
| 测试 | 090–109 | 451 | 449 | 450 | 453 | 1,803 |
| 合计 | 109 人 | 2,479 | 2,438 | 2,465 | 2,455 | 9,837 |

1. 仅用 R04/08/12 的 T1、T2 作为左拳和右拳，R06/10/14 的 T1、T2 作为双拳和双脚。排除静息 T0。按 EDF+ 内嵌注释取事件起点后 4 秒，窗口不超出文件，不补零。
2. 654 轮的 9,838 个非静息事件中，仅 S104 R08 最后一个事件在记录内剩余 3.5 秒，故删除一个窗口。18 轮原生 128 Hz，636 轮 160 Hz。保留全部 109 人。[训练审计](results/train_audit.json) · [验证审计](results/validation_audit.json) · [测试审计](results/test_audit.json)
3. MNE 1.9 逐记录读取，保留全部 64 导联，平均参考，0.3 Hz 高通，60 Hz 陷波。采用 FFT 降采样到 128 Hz，对高于新 Nyquist 频率 64 Hz 的部分截频，再以 FFT 重采样到 200 Hz。原生 128 Hz 的文件跳过降采样。每窗 64 × 800，单位 µV。预处理整轮离线执行，过滤器可能使用窗外邻近信号。
4. [REVE 附录 C.5](https://proceedings.neurips.cc/paper_files/paper/2025/file/20a917f77773ac0fa8bea2bdd6606b66-Paper-Conference.pdf#page=24) 写有 128 Hz 中间步骤，[作者公开脚本](https://github.com/elouayas/reve_eeg/blob/main/preprocessing/preprocessing_physio.py) 中则直接重采样到 200 Hz。这里优先保留论文步骤，并沿用脚本的参考和滤波设置。分人、类别、时窗、通道数及样本总数匹配，不能证明逐样本数值与作者完全一致。

**隔离时间线。** [实验约定](protocol.md) → [构造后固定 33 个候选](https://github.com/vexpaer/HeuristicEEG/commit/e13b00f) → 按验证集 BA 选择，同分优先所需表示较少者，再按标识排序 → [正式锁定 8a1730b](https://github.com/vexpaer/HeuristicEEG/tree/physionet-mi-lock/physionet_mi) → 生成测试窗并只给一个程序评分。除完整性、元数据和窗口计数外，不在选择前使用测试信号。本次四分类没有使用验证集重新拟合。锁定清单包含代码、协议、验证排行、程序图和完整参数的哈希。先前仓库曾对同一公开库做左右手二分类零样本迁移，故此库并非项目从未接触过的新数据。未使用当时的预测、模型系数或特征参与本次四分类构造。

**局限。** 任务带有可见方向提示，选中的程序依赖早期电位、前额及外侧通道。验证集的运动区节律对照明显更弱。视觉诱发反应、眼动及任务轮次相关差异都可能贡献可解码信息。没有独立眼动测量，本实验不能将 64.61% 归因于纯运动想象。程序不接收 run、被试号或窗口顺序，但不能排除信号中隐含的采集差异。测试集不用于后续改写。下一项确认实验应另留数据。

## 4　复现与独立推理

从仓库根目录运行。记录环境为 Windows、Python 3.13.2，依赖固定在 [requirements.txt](requirements.txt)。报告重建完全使用已保存预测，不需要 EEG。

~~~powershell
python -m pip install -r physionet_mi/requirements.txt
python -m physionet_mi.replay
~~~

全流程建议在单独的干净克隆中执行，会重写该克隆的实验产物。下载与缓存仅落在该克隆的 .local。重建必须复现已经发布的锁定哈希后才会进入测试，不同数值库或硬件可能导致浮点字节不同。若只想核验和续传原始数据，可单独运行下载命令。

~~~powershell
python -m physionet_mi.download
python -m physionet_mi.replay --full
~~~

下面的接口接受按[固定顺序](preprocess.py)排列、已经预处理好的 64 × 800 单窗 EEG，执行 [程序图](results/program.json) 和 [366,408 B 基础系数](results/weights.bin)。组合器系数在程序图中。输出是四个分类分数，不是概率。通用解释器、图和参数共同构成实现，未参加早先的体积竞赛。

~~~python
from physionet_mi.experiment import predict, restore, verify_lock
from physionet_mi.preprocess import NAMES

verify_lock()
graph, weights = restore()
scores = predict(epoch_uv[None, :, :], graph, weights)[0]
print(NAMES[scores.argmax()])
~~~

数据引用包括 [Schalk 2009，EEGMMIDB](https://doi.org/10.13026/C28G6P)、[Schalk 等，BCI2000](https://doi.org/10.1109/TBME.2004.827072) 与 [PhysioNet](https://doi.org/10.1038/s44360-026-00096-z)。
