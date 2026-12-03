# T1 KNN Rank_Add 风险过滤

## 实现与科学约定

- 三个 T1 奖励 checkpoint 均由独立 Chemprop 2.3.1 Python 进程加载，避免与仓库内置旧版 Chemprop 冲突。该进程同时提取模型 0 的 300 维隐向量，并用三个 Chemprop 2 回归模型输出预测均值；同时兼容 `RegressionFFN` 和 `MveFFN`。MVE 模型提供 aleatoric 方差，普通 `RegressionFFN` 没有方差输出，此时仅将 aleatoric 方差记录为 0（不可用于 ALE 奖励）。隐向量采用与 `chemprop fingerprint --ffn-block-index -1` 一致的 `model.encoding(..., i=-1)`、默认 V2 分子图特征。Chemprop 2 的输出变换已在模型内部应用，预测均值处于原始目标单位，不再额外调用旧版 scaler。若使用 `RegressionFFN`，只能计算三个模型均值的 EPI 方差；启用 ALE 奖励会明确报错。若指纹 checkpoint 与模型 0 路径相同，只加载一次。
- 初始化读取两个 CSV 并建立一次精确 Euclidean KNN 索引。距离校准使用参考隐向量之间的留一法 20-NN 平均距离，只排除查询行自身。其他行即使向量相同，仍以零距离参与。方差校准保留 `Ensemble_Variance` 的全部行和权重。两个校准分布独立构造，无需按 SMILES 或 `Nearest_Reference_Index` 做连接，也不使用文件中的 `Nearest_Latent_Distance`。
- Rank 使用右连续经验 CDF，即参考样本中小于或等于查询值的比例。并列样本全部计入。低于最小值时为 0，达到或超过最大值时为 1。不使用当前生成批次拟合排名。Rank_Add 为两个 Rank 的算术平均，严格大于 0.9 时返回 0。
- T1 方差是反归一化后三个模型预测的总体方差，`ddof=0`，与原奖励的 EPI 方差一致。使用正式训练数据前，可用原 T1 三模型复核 CSV 采用相同物理尺度。现有云工作区没有这些 checkpoint，CSV 数值本身无法验证尺度。
- 通过门限的分子保留现有 ALE/EPI 条件和分数。步进奖励也对拒绝分子返回 0，避免基础奖励或势差使其获得非零奖励。诊断保存在 `state.score_dict`，终止时已被拒绝的状态保持零奖励。此门限作用于奖励，环境仍按原有动作与状态转换规则运行。
- T1 示例默认启用。现有 SA/TPSA YAML 未配置隐向量 checkpoint 时沿用原流程。配置了隐向量 checkpoint 的 `MPNNReward0` 自动启用，可用 `trainer.reward.rank_add_enabled=false` 关闭。每个 RL worker 维持自己的隐向量进程。若 reward 被序列化给其他 worker，索引随 reward 传递，隐向量进程在各 worker 内独立启动。

## 环境

RL 主进程使用项目原有环境。`T1_CHEMPROP_PYTHON` 指向安装 Chemprop 2.3.1 的独立 Python 环境；三个 T1 checkpoint 和 Rank_Add 指纹均在该进程内计算，项目旧版 Chemprop 不会加载这些 checkpoint。建议保持生成参考隐向量时相同的 Chemprop 2.3.1、RDKit 和 PyTorch 版本。

可使用以下命令复现云端 CPU 测试环境。真实 GPU 推理时，使用装有兼容 CUDA PyTorch 的原始 Chemprop 2 环境，并令 `trainer.gpu` 指向可见设备。

```bash
uv venv --python 3.12 .venv-chemprop2
uv pip install --python .venv-chemprop2/bin/python \
  --index https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
uv pip install --python .venv-chemprop2/bin/python \
  'chemprop==2.3.1' 'numpy==1.26.4' 'rdkit==2024.3.2'

T1_TEST_CHEMPROP_PYTHON="$PWD/.venv-chemprop2/bin/python" \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m pytest -q tests/test_t1_rank_add.py
```

## 验证与训练

从仓库根目录运行。三个 `T1_REWARD_MODEL_*` 指向现有奖励加载器兼容的真实 T1 checkpoint，`T1_FINGERPRINT_CHECKPOINT` 指向生成参考向量的 Chemprop 2 checkpoint。只使用可信 checkpoint。示例从 `MODEL_DIR/FORMAT_best_model.pt` 加载策略预训练权重。使用本地真实策略文件或显式从随机初始化开始。

```bash
export DATASET_DIR="$PWD/data"
export MODEL_DIR=/path/to/GNN_finetune_model
export OUTDIR="$PWD/results/t1-rank-add"
export T1_REWARD_MODEL_0=/path/to/t1_reward/model_0/model.pt
export T1_REWARD_MODEL_1=/path/to/t1_reward/model_1/model.pt
export T1_REWARD_MODEL_2=/path/to/t1_reward/model_2/model.pt
export T1_CHEMPROP_PYTHON=/path/to/original_chemprop2/bin/python
export T1_FINGERPRINT_CHECKPOINT='/data/Niuxinxin/chemprop-train/Ensemble-Model/reduction_potential_T1 (eV)_default_GPU0_ep100_20261120_115730/model/model_0/best.pt'

python -m scripts.rl.validate_t1_rank_add \
  --yaml examples/RL/config_T1_rank_add.yaml --smiles CCO --smiles 'O=Cc1ccccc1'

python scripts/rl/train_ppo.py yaml=examples/RL/config_T1_rank_add.yaml
```

CPU 验证或训练时追加 `trainer.gpu=-1`。如从随机策略开始，训练时追加 `trainer.pretrained_model=null`。默认 CSV 路径见 YAML。如果服务器上的 CSV 位于不同位置，可显式传入 `trainer.reward.rank_add_latent_csv=/path/to/latent.csv` 和 `trainer.reward.rank_add_variance_csv=/path/to/variance.csv`。文件不存在时会搜索项目目录中的同名输入，并检查匹配是否唯一。

可给验证命令追加 `--ordered-reference-smiles /path/to/original_order.csv`，使用原始行顺序的 `SMILES` CSV 抽样比较既有向量，输出最大绝对误差。这个检查只读取参考文件并重算少量锚点，不生成新的参考分布。

## 云端验证结果

- 两份用户提供的 CSV 成功建立校准分布，包含 5,012 条隐向量和 299 条方差记录。两组校准值均为有限数值。
- 原有云端测试曾验证旧版指纹子进程与 Rank_Add 计算；新增 Chemprop 2.3.1 MVE worker 集成测试需在设置 `T1_TEST_CHEMPROP_PYTHON` 的环境中运行。真实三模型 checkpoint 与 RTX PRO 5000 的端到端结果仍需在服务器验证。
- 使用合成 checkpoint 的 CPU PPO 训练启用过滤，完成 16 步并保存优化器状态。验证脚本成功输出分子得分及风险诊断。
- 云环境缺少服务器的真实 T1 checkpoint 与原始按行排列的 SMILES，真实向量锚点和方差尺度仍待在服务器上复核。

[Chemprop 2.3.1 fingerprint 命令源码](https://github.com/chemprop/chemprop/blob/v2.3.1/chemprop/cli/fingerprint.py)
