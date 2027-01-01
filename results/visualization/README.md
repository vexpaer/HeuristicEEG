# PhysioNet-MI 实验数据

两份冻结清单有 33 + 18 = **51 个条目、50 个不同程序**。第二份的首项 `integrated_24_contrast` 沿用第一份入选程序，图和参数逐字节核验一致。每个清单位置保留一次。按程序做统计时筛选 **`is_carryover == 0`**，按清单复原时保留全部。三表以 `candidate_id` 连接，`program_id` 是跨清单的实际程序名。

**测试结果均属 retrospective test analysis（回顾性测试分析）。** 测试被试已在原实验使用。两次历史选型都依靠验证集，固定为 `integrated_24_contrast` 和 `r7_pulses_24`。本次在 [db4b6af](https://github.com/vexpaer/HeuristicEEG/commit/db4b6af2b4f8cefc629a9452ee3a70ccccb630ac) 冻结全部身份、程序图、系数指纹和评估约定后，沿用 1 份原测试预测，补跑 49 份。没有根据测试分数更改方法、筛选或重新排名。不能把这批数据当作新的独立确认样本。

## 文件与口径

- `candidate_metrics.csv` 共 51 行。按 `nested_`、`validation_`、`test_` 前缀读取各划分的 `balanced_accuracy`、`macro_f1`、`accuracy` 等。每个 `*_prediction_source` 为仓库路径和预测列，`*_ba_source` 指向已有汇总或复算依据。`construction_` 是构造阶段诊断，不能替代嵌套留出。
- `subject_metrics.csv` 共 5,559 行，去重复用项后 5,450 行。每个条目和被试只有一行。`cm_ij` 为真实类别 i、预测类别 j 的试次数。0–3 依次是左拳、右拳、双拳、双脚。
- `candidate_lineage.csv` 记录清单原顺序、阶段、分支、指纹和启发式变化。`parent_id` 只列确实引用的程序，多项用竖线分隔。`feature_library_from` 表示算子库来源。不同深度、并行读出、消融和共用子库不构成串行父子关系。`is_incumbent` 只标记两次历史选型，没有逐轮追加胜者。
- `experiment_metadata.json` 记录划分、预处理、运行环境、指标定义及文件哈希。率值均为 0–1，κ 保留符号，计数为整数。无适用值留空。

S001–070 共 6,300 例，五组外层按 `(subject_id - 1) % 5` 划分，各轮 56 人中再分四组做交叉拟合。S071–089 为验证集 1,734 例，S090–109 为回顾性测试集 1,803 例。每个四秒窗口含 64 × 800 个采样值。总体 BA 先合并混淆矩阵再平均四类召回率。被试均值另列。95% 区间在每个划分内按被试重采样 20,000 次，种子 42，未计入选型偏差。

## 复算

在仓库根目录安装 `physionet_mi/requirements.txt` 中的依赖。无需 EEG 即可重建表格并校验。

```powershell
python -m physionet_mi.retrospective.export
python -m pytest -q tests/test_retrospective.py
```

[归档与补算代码](../../physionet_mi/retrospective/)只追加缺失的预测列。前期 32 份嵌套预测按原构造规则逐折重新拟合，按实际人数调整原先写死的 70 人维度。用全训练集重建后，33 张程序图均精确匹配，复用项的 6,300 个嵌套决定也全部一致。早期缺少的 32 份验证预测使用冻结参数恢复，全部 33 个 BA 与归档相符。后期已存的嵌套及验证预测直接读取。

如需从信号核验，在独立检出目录按下列顺序准备本地缓存。命令不会生成图表。已有完整缓存时可以直接从 `recover` 开始。任何既有输出发生差异均应检查，不能据此改写程序。

```powershell
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = "1"
python -m physionet_mi.download
foreach ($part in "train","validation","test") { python -m physionet_mi.preprocess $part }
python -m physionet_mi.evidence
python -m physionet_mi.revision
python -m physionet_mi.rhythm
python -m physionet_mi.rounds.inner initial revision rhythm
python -m physionet_mi.retrospective.recover
python -m physionet_mi.retrospective.evaluate verify
python -m physionet_mi.retrospective.evaluate score
```
