# RL-uncertainty
Implementation of "coming soon" by Xinxin Niu, Yanfeng Dang, Yajing Sun, and Wenping Hu.  
(Paper: coming soon)

# ![](png/TOC.png)

## Environment

See [installation and GPU validation](docs/INSTALL.md) for the Python 3.12 CPU and
CUDA 12.8 profiles. Use a dedicated environment so that the vendored Chemprop
models resolve to this project's uncertainty-aware implementation.

## Prerequisites for Running RL-uncertainty
1.data/FORMAT_vocab.csv: This is a non-redundant fragment set obtained by applying the Mol Tree principle to decompose all samples in the FORMAD dataset. To generate this file:
```
bash examples/run_prep_dataset.sh
```

2.examples/*.yaml: These files contain configuration settings for model training. You can modify or create them as needed.

3.examples/*.sh: These scripts are used to launch PPO-based reinforcement learning training. You may edit or create them as needed.

4.GNN_finetune_model/: This directory contains the pre-trained Union-GCN model. If you wish to train the models yourself, you need to run:
```
cd chemprop-uncertainty
python train.py --data_path data/SA_score.csv --split_sizes 0.8 0.1 0.1 --epochs 100 --depth 5 --dropout 0.35 --ffn_num_layers 3 --hidden_size 1400 --dataset_type regression --save_dir results/SA_score --ensemble_size 3 --aleatoric 
```

5.results/: This directory contains the RL results obtained from this study.

6.rjt_rl/, scripts/: These directories contain the core code. In particular, rjt_rl/rjt implements the Mol Tree representation, and rjt_rl/rl includes the code for the agent, environment, and reward functions.

## Usage

Run a small uncertainty-aware PPO job and checkpoint resume without the research checkpoints:

```sh
python examples/smoke_training.py --gpu -1
```

See the [project audit](docs/AUDIT.md), [migration report](docs/MIGRATION.md), and
[scientific validation report](docs/SCIENTIFIC_VALIDATION.md) for implementation
details and verification results.

## COF fragment pretraining data

The finite ReDD-COFFEE fragment dataset and its provenance are documented in the
[dataset report](docs/COF_FRAGMENT_DATASET_REPORT.md). The
[build guide](scripts/cof_fragment_dataset/README.md) describes source retrieval,
offline replay and compatibility checks with the current RJT vocabulary.

## Citation
If you find our work relevant to your research, please cite:
```
@article{title={coming soon},
    author={Xinxin Niu, Yanfeng Dang, Yajing Sun, and Wenping Hu},
    year={2025},
    journal={coming soon}
}
```
