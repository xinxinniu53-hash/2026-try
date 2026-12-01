# RL-uncertainty pre-migration audit

The uploaded ZIP is the project baseline. `build/lib` is a generated copy. Shared Python files match the canonical files, and the generated copy additionally includes an older SA implementation. The root package metadata is authoritative for packaging intent, while the bundled `*.egg-info` reflects older installations. No Git objects shipped inside the archive. The selected GitHub checkout is an empty unborn `work` branch. See [archive inventory](archive-inventory.txt) and [upstream comparison](upstream-comparison.txt).

## Source and execution map

| Area | Entry points and responsibilities |
| --- | --- |
| Fragment preparation | `scripts/prep_dataset.py`, `rjt_rl/utils/make_dataset{,3}.py`; SMILES decomposition, fragment vocabulary, joblib chunk processing |
| Expert data and imitation | `scripts/rl/create_expert_dataset.py`, `scripts/rl/pretrain_policy.py`; expert action trajectories, per-worker data loading, supervised policy-head losses and PPE snapshots |
| Molecular representation | `rjt_rl/rjt/`; atom and bond copying, RDKit standardization, clique decomposition, site assignment, vocabulary and recursive assembly |
| PPO | `scripts/rl/train_ppo.py` merges OmegaConf YAML and CLI overrides; `rjt_ppo_trainer.py` wires reward, environment and policy; `rjt_ppo.py` retains PFRL PPO and expert loss support |
| Policy | `rjt_rl/nn/`, `rjt_policy_net.py`, `mol_action_distr.py`; tree and site encoders, masked categorical decisions, termination and value heads |
| Environment | `rjt_mol_env.py`, `mol_env_base.py`, `states.py`, `moltree_builder.py`; generation, validation, deletion under size pressure, duplicate handling, history and reward deltas |
| Learned rewards | `MPNN_reward.py`, `pre_model/` and `TADFVAE/`; Chemprop ensembles, property GNNs and autoencoder-based TADF checks |
| Prediction and fitting | Bundled `chemprop-uncertainty/train.py` fits the ensemble; package `train/` implements prediction, calibration-space conversions, evaluation and ensemble aggregation |
| Experimental utilities | Alternate environment, reverse reward network, IRL trainer, TADF dataset/training helpers and statistical analysis scripts remain present. The active PPO path leaves IRL updates disabled. |

Static parsing covered 210 Python files including generated copies. Compared with upstream RJT-RL at `6b7fb61ac651219340f31a8a7c289442d03a291d`, the upload retains the PFRL/junction-tree framework, policy heads and PPO loss. It adds the vendored Chemprop implementation, uncertainty and TADF rewards, deletion/state handling, reward/duplicate behavior, experiment configurations, data and predictor assets. The upstream comparison establishes shared implementation and differences at that reference. The original fork point is unknown.

## Scientific contracts

- The heteroscedastic head returns mean and log variance. Its loss is `exp(-log_var) * (target - mean)^2 + log_var`. Inference exponentiates log variance, inverse-transforms means using the fitted scaler and multiplies variances by the squared scale.
- PPO property rewards use three members per property. Aleatoric variance is the average of member variances. Epistemic variance is the population variance of member means. Chemprop also supports Concrete Dropout, stochastic evaluation with configurable repeat count, and optional ensemble variance in its prediction command. Concrete masks, temperature, regularizer and sampling behavior are model contracts.
- Reward variants include mean-only, `r * exp(-lambda * u)`, `r / (1 + u**k)`, mixed per-component penalties and an average of component scores. The TADF variants include transformed property scores and atom-count, reconstruction-score, and secondary-property gates. T2 variants use four property ensembles and retain asymmetric thresholds and the original reward offsets.
- Retain the scoring dictionaries, step reward deltas and final/duplicate handling. Review the legacy asymmetric thresholds and the environment's hard-coded torch seed as scientific behavior. Changing them would affect trajectories.
- The optimizer sets an inert Adam attribute `alpha` in the LR hook. Wiring configured LR into Adam changes training relative to past runs with nondefault schedules. Keep the legacy behavior available and disclose any opt-in correction.
- Existing PPO snapshots pickle modules, optimizer, RNG and optional history. They have no complete pending rollout or environment restoration. Compatibility work should preserve the restart boundary and make portable state restoration explicit.

## Compatibility and assets

The archive asks for Python 3.8, PyTorch 2.4.1/CUDA 12.1, Gym 0.18, two mutually overlapping RDKit distributions and an unpinned public Chemprop that conflicts with the vendored model. Old Gym/PFRL assumes the four-value step API. A Gymnasium boundary must retain the PPO done/reset contract and avoid changing timeout bootstrapping. Device issues include a hard-coded `cuda:1`, the truthy string `"cpu"` passed as a boolean CUDA preference, placement of graph tensors and regularization accumulators on the default GPU, and GPU-tagged checkpoint storages. Additional findings include removed NumPy aliases, old scheduler APIs to exercise, hard-coded descriptor weights and worker subprocess creation in single-item rewards.

The ZIP contains vocabulary, two expert shards, the SA training CSV and two TADF assets. It omits `GNN_finetune_model/`, the published policy warm start, and the research ensemble checkpoints referenced by experiment YAMLs. Synthetic predictors can verify plumbing and formulas, while reproduction requires those exact assets.

For Linux x86-64 Blackwell, target Python 3.12 and a PyTorch CUDA 12.8 wheel series with an explicit diagnostic for `sm_120`. NVIDIA's 575.57.08 module support table lists RTX PRO 5000 Blackwell PCI device 2BB3. Confirm the server's actual PCI model, driver and compute capability, and run an allocation plus CUDA forward/backward test before claiming readiness. The cloud has no NVIDIA device node or nvidia-smi.

## Migration plan

1. Put the canonical uploaded source and assets on an isolated migration branch. Retain the untouched extraction for comparisons.
2. Resolve and install a tested Python/PyTorch/RDKit/NumPy/NetworkX/PFRL stack. Explicitly include the vendored uncertainty package. Keep the legacy API only at the PFRL boundary.
3. Fix placement, checkpoint portability, API deprecations and worker initialization at their call sites. Preserve model parameter shapes and reward expressions. Document optimizer and restart semantics.
4. Compare archive and migration behavior with seeded CPU fixtures. Exercise real molecule reconstruction, uncertainty predictions, reward scoring, backpropagation, PPO updates and checkpoints. Provide an automated CUDA equivalent and a local smoke-training entry point.
5. Record actual cloud outcomes and provide server commands. Defer claims about the research curves and physical GPU until the real checkpoints and server are exercised.

Sources

- [RJT-RL reference commit](https://github.com/pfnet-research/RJT-RL/tree/6b7fb61ac651219340f31a8a7c289442d03a291d)
- [NVIDIA supported hardware](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/575.57.08/README.md)
- [PyTorch CUDA 12.8 wheel index](https://download.pytorch.org/whl/cu128/torch/)
