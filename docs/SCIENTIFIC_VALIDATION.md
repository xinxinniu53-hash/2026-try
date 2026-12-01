# Scientific validation

## Paired original-versus-migrated checks

The test harness ran the untouched uploaded code and the migration with the same Python 3.12, PyTorch, RDKit, input fixtures and seeds. The serialized numeric outputs matched exactly on the cloud CPU for:

- Molecular decomposition and reconstruction of anisole, plus the sampled action, value prediction, action log-probability and embedding gradient of the junction-tree policy.
- Chemprop mean predictions, aleatoric variances, Concrete Dropout epistemic variance, heteroscedastic loss with the original regularizer, and log-variance head gradients.
- Seven MPNN reward classes with fixed ensemble member outputs. The fixtures exercised the exponential and power variants, mixed per-component penalties, multiple property heads, and their score dictionaries. The paired TADF-gated cases supply a fixed autoencoder score.
- Chemprop Morgan bit and count features for aliphatic, aromatic and chiral inputs.

The baseline test uses import-only adapters for removed optional imports. It does not call the legacy standardization APIs or use a PyG scatter extension. This comparison controls for software versions and helps isolate the migration's changes in the measured outputs. It does not reproduce the original Python 3.8 environment or its GPU random stream.

The aleatoric regression loss remains `exp(-logvar) * (target - mean)**2 + logvar`. Inverse scaling multiplies variance by the squared fitted scale. The PPO ensemble uses the three model means and population variance across members. Its mean aleatoric variance uses the same three member variances. Chemprop's MC prediction path uses the mean across configured stochastic passes and the original sample-variance correction of one. Selecting the ensemble-variance export mode retains its original replacement behavior. The tests preserve the variants' distinct uncertainty penalties and aggregation rules.

## Cloud execution

| Check | Result |
| --- | --- |
| Full automated suite using the CPU wheel and the original ZIP extraction | 12 passed. Five CUDA cases skipped because the cloud has no NVIDIA device. |
| CPU cases using the CUDA wheel | 11 passed. Five CUDA cases skipped and the paired archive comparison was deselected for that run. |
| Molecule and graph checks | Four SMILES round trips, NetworkX/PyG graph round trip, bundled TADF autoencoder score, and all four property GNN forward/backward checks passed. The bundled 907-fragment vocabulary loaded under RDKit 2024.3.2. |
| Chemprop fitting | Three models trained for two epochs on a 64-row slice of the bundled SA CSV with aleatoric prediction and Concrete Dropout. All members checkpointed and evaluated on the held-out slice. This was an execution check. |
| PPO | The mixed-uncertainty example updated real model parameters and resumed from step 16 through 32. Tests checked restored weights, Adam state and parameter identity, CPU RNG state and post-resume optimizer progress. The archived RDKit SA configuration also ran 16 steps from fresh weights using the full vocabulary. |
| Dataset preparation and imitation | Two preprocessing processes created fragment and expert data for eight small molecules. Two spawned DataLoader workers ran one pretraining epoch and resumed to iteration eight under RDKit 2024.3.2. |
| CUDA wheel | The installed, hash-verified PyTorch 2.8.0+cu128 wheel reported CUDA 12.8 and native `sm_120` in its compiled architecture list. The full diagnostic returned a failure because CUDA device 0 was unavailable. |

## Validation still required on the server

The cloud observations establish that the selected wheel contains Blackwell kernels. The actual RTX PRO 5000 server was unavailable. Driver initialization, GPU kernels, CUDA tests and CUDA PPO checkpoint resume require that server. The [installation guide](INSTALL.md) supplies the full diagnostic, tests that fail if CUDA is missing, and the GPU smoke command.

The archive omits the study's trained Chemprop ensembles and pretrained policy. Long-run reproduction, calibration, TADF gate behavior with the exact trained property models and scientific quality of generated molecules remain unverified. The small synthetic and fixed-output checks quantify implementation agreement at their tested inputs. Optional RDKit standardization and uncharging can affect structures when enabled. Compare those operations on the study's inputs before using them for reproducibility claims.
