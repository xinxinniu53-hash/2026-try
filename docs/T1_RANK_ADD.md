# T1 KNN Rank_Add 风险过滤

## 三氨基单体与单亚胺片段

`examples/RL/config_T1_rank_add.yaml` 启用 `trainer.triamine_symmetry` 和 `trainer.reward.fixed_aldehyde_smiles`。请把 `trainer.init_smiles` 填为实验所用的三氨基单体。占位值 `CC` 会在载入 checkpoint 前触发配置错误。初始分子必须连通，能由配置的 RJT 词表完整重建，且三个伯胺氮能被同一个三阶图自动同构循环置换。为保证最终片段总共保留三个 CHO，三氨基单体本身不能带 CHO。

RJT 动作先在副本中解析为实际共享的一个原子或一条键。构建器用已解码结构的全分子自动同构映射投影该连接位点，在每个等价位点放入同一词表片段，并给解码器传入确切的共享原子索引。完成整批编辑后，只有通过价态、旧分子图、NH₂ 身份和三阶对称性检查的状态会提交给环境。任何失败都按原有无效动作流程处理。自动同构超过 4096 个、同一融合键出现无法相容的方向或超过 RJT 节点与邻居上限时，会整体回滚。

固定醛基的四个 CHO 属于同一图自动同构轨道，因此当前配置的 `aldehyde_carbon_atom_map` 可以设为 `null`。换用具有不等价 CHO 的醛基时，在目标醛碳上添加唯一正整数原子映射，例如 `[CH:9](=O)`，并将该配置项设为 `9`。片段构建结果报告两个输入各自的零基原子索引和反应前后的官能团计数。构建器只形成一个 `C=N`，去除一个醛氧与两个胺氢，产物保留三个 CHO 和两个 NH₂。

PPO 的分子状态始终是三氨基单体。奖励使用单亚胺产物的一次 Chemprop 调用，三个 T1 均值、总体 EPI 方差和 300 维隐向量均来自该产物。此模式只使用 EPI 方差，继续按 YAML 中的 `K=20` 和原 Rank_Add 门限进行筛选。参考 CSV 按原配置读取。

## 实现与科学约定

- 三个 T1 奖励 checkpoint 均由独立 Chemprop 2.3.1 Python 进程加载，避免与仓库内置旧版 Chemprop 冲突。该进程同时提取模型 0 的 300 维隐向量，并用三个 Chemprop 2 回归模型输出预测均值；同时兼容 `RegressionFFN` 和 `MveFFN`。MVE 模型提供 aleatoric 方差，普通 `RegressionFFN` 没有方差输出，此时仅将 aleatoric 方差记录为 0（不可用于 ALE 奖励）。隐向量采用与 `chemprop fingerprint --ffn-block-index -1` 一致的 `model.encoding(..., i=-1)`、默认 V2 分子图特征。Chemprop 2 的输出变换已在模型内部应用，预测均值处于原始目标单位，不再额外调用旧版 scaler。若使用 `RegressionFFN`，只能计算三个模型均值的 EPI 方差；启用 ALE 奖励会明确报错。若指纹 checkpoint 与模型 0 路径相同，只加载一次。
- 初始化读取两个 CSV 并建立一次精确 Euclidean KNN 索引。距离校准使用参考隐向量之间的留一法 20-NN 平均距离，只排除查询行自身。其他行即使向量相同，仍以零距离参与。方差校准保留 `Ensemble_Variance` 的全部行和权重。两个校准分布独立构造，无需按 SMILES 或 `Nearest_Reference_Index` 做连接，也不使用文件中的 `Nearest_Latent_Distance`。
- Rank 使用右连续经验 CDF，即参考样本中小于或等于查询值的比例。并列样本全部计入。低于最小值时为 0，达到或超过最大值时为 1。不使用当前生成批次拟合排名。Rank_Add 为两个 Rank 的算术平均。配置的 `rank_add_threshold` 为 0.1，严格大于该值时返回 0，等于该值时保留原奖励。
- T1 方差是反归一化后三个模型预测的总体方差，`ddof=0`，与原奖励的 EPI 方差一致。使用正式训练数据前，可用原 T1 三模型复核 CSV 采用相同物理尺度。现有云工作区没有这些 checkpoint，CSV 数值本身无法验证尺度。
- 通过门限的分子保留现有 ALE/EPI 条件和分数。步进奖励也对拒绝分子返回 0，避免基础奖励或势差使其获得非零奖励。诊断保存在 `state.score_dict`，终止时已被拒绝的状态保持零奖励。此门限作用于奖励，环境仍按原有动作与状态转换规则运行。
- T1 示例默认启用。现有 SA/TPSA YAML 未配置隐向量 checkpoint 时沿用原流程。配置了隐向量 checkpoint 的 `MPNNReward0` 自动启用。将 `trainer.reward.rank_add_enabled` 设为 `false` 时，奖励会使用原有 Chemprop 加载流程，此时需要配套的旧版 checkpoint。每个 RL worker 维持自己的 Chemprop 2 进程。若 reward 被序列化给其他 worker，索引随 reward 传递，进程在各 worker 内独立启动。

## 环境

RL 主进程使用项目原有环境。将 YAML 中的 `trainer.reward.rank_add_chemprop_python` 指向安装 Chemprop 2.3.1 的独立 Python 环境。三个 T1 checkpoint 和 Rank_Add 指纹均在该进程内计算。保持生成参考隐向量时相同的 Chemprop、RDKit 和 PyTorch 版本。

可使用以下命令复现云端 CPU 测试环境。将用于测试的 YAML 中的 `rank_add_chemprop_python` 设为该虚拟环境解释器的绝对路径。真实 GPU 推理时，使用装有兼容 CUDA PyTorch 的原始 Chemprop 2 环境，并令 `trainer.gpu` 指向可见设备。

```bash
uv venv --python 3.12 .venv-chemprop2
uv pip install --python .venv-chemprop2/bin/python \
  --index https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
uv pip install --python .venv-chemprop2/bin/python \
  'chemprop==2.3.1' 'numpy==1.26.4' 'rdkit==2026.9.2'

python -m pytest -q tests/test_t1_rank_add.py

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m pytest -q tests/test_t1_rank_add_integration.py --t1-config path/to/experiment.yaml
```

单元测试自行生成临时 YAML、checkpoint 和参考数据。集成测试通过 `--t1-config` 读取所选配置并检查其奖励字段，再使用配置指定的 Chemprop 2 解释器和合成模型做数值对照。省略 `--t1-config` 时跳过需要该配置的检查。相对配置路径按项目根目录解析。

## 验证与训练

在 `examples/RL/config_T1_rank_add.yaml` 中集中配置路径。`run_config_T1_rank_add.sh` 按脚本的位置确定项目根目录，进入该目录后加载 `$ROOT/examples/RL/config_T1_rank_add.yaml`。所有相对路径以项目根目录为基准，`python` 使用当前 RL 环境中的解释器。

| YAML 字段 | 用途 |
| --- | --- |
| `trainer.outdir`、`trainer.vocab`、`trainer.pretrained_model` | 输出目录、词表和策略预训练 checkpoint。策略 checkpoint 路径按服务器实际位置填写。设置 `pretrained_model: null` 可从随机策略开始。 |
| `trainer.reward.prop_model1`、`prop_model2`、`prop_model3` | 三个 Chemprop 2 T1 奖励 checkpoint。按训练服务器的实际位置填写，只使用可信 checkpoint。 |
| `trainer.reward.rank_add_latent_csv`、`rank_add_variance_csv` | 参考隐向量和方差 CSV。 |
| `trainer.reward.rank_add_chemprop_python`、`rank_add_fingerprint_checkpoint` | Chemprop 2 解释器和生成原参考向量的 checkpoint。 |
| `trainer.reward.knn_k`、`rank_add_threshold` | 近邻数和拒绝门限，配置值为 20 和 0.1。 |

模型 checkpoint、参考 CSV 和 Chemprop 2 解释器在 YAML 中使用绝对路径。训练和验证直接读取 YAML，无需额外设置环境变量。配置文件里的路径必须指向实际文件；路径错误会报告具体文件。从仓库根目录启动训练。

```bash
nohup bash examples/RL/run_config_T1_rank_add.sh > config_T1_rank_add.log 2>&1 &
```

使用其他实验配置时，给启动脚本传入 YAML 路径。绝对路径可直接传入，相对路径从项目根目录解析。

```bash
nohup bash examples/RL/run_config_T1_rank_add.sh path/to/experiment.yaml > experiment.log 2>&1 &
```

CPU 验证或训练时将 YAML 的 `trainer.gpu` 设为 `-1`。如需单独验证分子，从仓库根目录运行以下命令，将 `TRIAMINE_SMILES` 换成要计算的三氨基单体。

```bash
python -m scripts.rl.validate_t1_rank_add \
  --yaml examples/RL/config_T1_rank_add.yaml --smiles 'TRIAMINE_SMILES'
```

可给验证命令追加 `--ordered-reference-smiles /path/to/original_order.csv`，使用原始行顺序的 `SMILES` CSV 抽样比较既有向量，输出最大绝对误差。这个检查只读取参考文件并重算少量锚点，不生成新的参考分布。

## 云端验证结果

- 两份用户提供的 CSV 成功建立校准分布，包含 5,012 条隐向量和 299 条方差记录。两组校准值均为有限数值。
- 测试覆盖 YAML 字段与类型、K 和门限的传递、原 ZIP 奖励回归以及 Chemprop 2 CLI 数值对照。Chemprop 2 集成测试使用 YAML 中的解释器。
- 使用上述 `nohup` 命令和 YAML 中的合成 Chemprop 2.3.1 checkpoint、策略权重及参考 CSV，CPU PPO 完成 16 步并在项目目录下保存优化器状态。另有启动测试验证从项目外调用脚本时使用相同的工作目录和 YAML。
- 云环境缺少服务器的真实 T1 checkpoint 与原始按行排列的 SMILES，真实向量锚点和方差尺度仍待在服务器上复核。

[Chemprop 2.3.1 fingerprint 命令源码](https://github.com/chemprop/chemprop/blob/v2.3.1/chemprop/cli/fingerprint.py)
