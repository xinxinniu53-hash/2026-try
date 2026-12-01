# Migration report

The migration branch is `migration/rtx-pro-5000`. Its first commit, `df124d15fc9bb2d03a6aa91a425e86e8396a25cd`, contains the canonical source and data from the upload. The archive's generated `build/` and `*.egg-info` copies were excluded from the import. The untouched extraction was used to cross-check the migration. The original GitHub branch was left alone.

## Compatibility changes

| Surface | Change and implications |
| --- | --- |
| Runtime and package | Python 3.12 and PyTorch 2.8.0. The GPU profile specifies the official Linux CUDA 12.8 x86-64 wheel by URL and SHA-256. The package explicitly installs the bundled Chemprop code and the bundled TADF weights. |
| RDKit vocabulary | RDKit 2024.3.2 accepted all 907 entries. In an upgrade trial, RDKit 2024.9.6 rejected eight sulfur species, including `[SH5+3]`. Using the archive's RDKit version preserves atom counts, fragment order and policy dimensions. Invalid vocabularies now report the precise token. |
| RDKit APIs | The optional standardization and uncharging modes use `rdMolStandardize`. Default training leaves these switches off. RDKit's C++ and former Python standardization rules can differ for some charged or metal-containing inputs. Confirm behavior on the molecules of interest when enabling those modes. Morgan bit, count and feature fingerprints use the current generator APIs with their existing radii and options. |
| Gym and PFRL | Gym 0.26.2 and PFRL 0.4.0 were exercised together. The project environment is used directly through PFRL's legacy `reset()` and four-value `step()` interface. A node or step limit remains a terminal event for PPO, preserving its bootstrap behavior. No Gym time-limit wrapper is inserted. NumPy 1.26.4 stays on the compatible major version for Gym. |
| Tensors and placement | Trainer GPU IDs refer to visible devices. Chemprop graph messages, feature tensors, target masks, action indices and Concrete Dropout regularization use the device of the model or the corresponding loss. Reward predictors inherit trainer placement. Models and coefficients keep their existing numeric types by default. |
| Property GNNs | PyG sum scatter uses the installed PyTorch backend. Attention sets the node axis explicitly for the node × head × feature tensor. Learned tensors, sum aggregation and attention expressions are preserved. CPU backward passes exercised GIN, GCN, GAT and GraphSAGE. |
| Optimizer | Adam uses its historical default rate by default. Set `trainer.apply_learning_rate_schedule=true` to enable the existing interpolation through Adam parameter groups. The old hook assigned an inert `alpha` attribute. Opting in where the rate differs can change parameter updates and training trajectories. |
| PPO checkpoints | Snapshots store versioned state dictionaries for model and optimizer, RNG state, episode index and built-in history. State is loaded into the live objects so Adam still references the trained parameters. Writes replace the checkpoint atomically in the requested output directory. The old pickle format remains available for trusted files. |
| Chemprop checkpoints | Current files serialize tensor state dictionaries, training arguments and scaler arrays as lists. Prediction rejects missing or mismatched parameters. Training warm starts still accept matching subsets when the caller supplies a replacement configuration. Explicit trusted loading supports older pickled argument or scaler objects. |
| Multiprocessing | Expert pretraining uses spawn for worker processes. Single-molecule TADF reward inference runs locally with zero loader subprocesses. The trainer still supports one PPO environment. The descriptor model path resolves from the installed package or the configuration override. |

## Preserved research behavior

All seven MPNN reward variants remain, including `MPNNReward_T2_noopt`. The Torch heteroscedastic objective, Concrete Dropout mask and regularizer, sampling count, ensemble size, variance estimators, uncertainty weights, reward thresholds and PPO objectives retain their definitions. The original environment seed behavior is retained. See the [paired results and limitations](SCIENTIFIC_VALIDATION.md).

The PPO snapshot restores training and starts a fresh rollout. Pending transitions, duplicate counters and live environment state are outside its checkpoint format. Legacy snapshots similarly started a new rollout. A resumed trajectory can therefore differ from an uninterrupted run. Built-in history records are restored to the configured destination. The experimental IRL code remains present and outside the active training path.

## Validated versions

| Component | Version |
| --- | --- |
| CPython | 3.12.14 |
| CPU PyTorch | 2.8.0+cpu |
| CUDA PyTorch | 2.8.0+cu128, compiled CUDA 12.8 and native `sm_120` |
| RDKit | 2024.3.2 |
| NumPy / NetworkX | 1.26.4 / 3.4.2 |
| Gym / PFRL | 0.26.2 / 0.4.0 |
| PyTorch Geometric | 2.6.1 |
| Pandas / scikit-learn | 2.2.3 / 1.6.1 |

See [installation and the server checks](INSTALL.md) for the exact commands and driver references.
