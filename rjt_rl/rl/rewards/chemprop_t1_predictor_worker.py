"""Chemprop 2.3.1 inference worker for three T1 regression checkpoints.

Supports RegressionFFN and MveFFN. Plain regression models do not estimate
aleatoric uncertainty; their variance is reported as zero and must not be used
with an ALE-based reward. This process is isolated from legacy Chemprop.
"""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys


def build_predictor(checkpoint_paths, fingerprint_checkpoint, device_name):
    import torch
    from chemprop import data
    from chemprop.cli.utils import make_dataset
    from chemprop.models import MPNN, load_model
    from chemprop.nn import MveFFN, RegressionFFN

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Chemprop 2 worker requested {device}, but CUDA is unavailable "
            f"(visible devices: {torch.cuda.device_count()})"
        )

    models = []
    for checkpoint in checkpoint_paths:
        model = load_model(Path(checkpoint), multicomponent=False, mol_atom_bond=False)
        if not isinstance(model, MPNN):
            raise TypeError(f"Expected a single-component Chemprop 2 MPNN: {checkpoint}")
        if not isinstance(model.predictor, (MveFFN, RegressionFFN)):
            raise TypeError(
                f"Expected a Chemprop 2 regression or regression-mve checkpoint: {checkpoint}; "
                f"got {type(model.predictor).__name__}"
            )
        model.to(device).eval()
        models.append(model)

    # Reuse model 0 when it is the exact fingerprint checkpoint. Otherwise
    # load the explicitly configured fingerprint checkpoint independently.
    if Path(fingerprint_checkpoint).resolve() == Path(checkpoint_paths[0]).resolve():
        fingerprint_model = models[0]
    else:
        fingerprint_model = load_model(
            Path(fingerprint_checkpoint), multicomponent=False, mol_atom_bond=False
        )
        if not isinstance(fingerprint_model, MPNN):
            raise TypeError("Expected a single-component Chemprop 2 fingerprint MPNN")
        fingerprint_model.to(device).eval()

    @torch.inference_mode()
    def predict(smiles):
        point = data.MoleculeDatapoint.from_smi(smiles)
        dataset = make_dataset([point], multi_hot_atom_featurizer_mode="V2")
        loader = data.build_dataloader(
            dataset, batch_size=1, num_workers=0, shuffle=False, drop_last=False
        )
        batch = next(iter(loader))
        batch.bmg.to(device)
        vd = batch.V_d.to(device) if batch.V_d is not None else None
        xd = batch.X_d.to(device) if batch.X_d is not None else None

        predictions = []
        aleatoric_variances = []
        fingerprint = fingerprint_model.encoding(batch.bmg, vd, xd, i=-1)
        if fingerprint.shape != (1, 300) or not torch.isfinite(fingerprint).all().item():
            raise ValueError(
                "Expected the Chemprop --ffn-block-index -1 representation "
                f"to have shape (1, 300), got {tuple(fingerprint.shape)}"
            )
        for model in models:
            output = model(batch.bmg, vd, xd)
            if isinstance(model.predictor, MveFFN):
                if output.shape != (1, 1, 2):
                    raise ValueError(
                        "T1 MVE checkpoint must return one task with [mean, variance]; "
                        f"got output shape {tuple(output.shape)}"
                    )
                # MveFFN applies its checkpoint output transform internally.
                predictions.append(float(output[0, 0, 0].item()))
                aleatoric_variances.append(float(output[0, 0, 1].item()))
            else:
                if output.shape != (1, 1):
                    raise ValueError(
                        "T1 regression checkpoint must return one task; "
                        f"got output shape {tuple(output.shape)}"
                    )
                # A plain RegressionFFN has no aleatoric-variance head.
                # The T1 Rank_Add example uses ALE=0 and EPI=0; ensemble
                # variance is still computed from the three model means.
                predictions.append(float(output[0, 0].item()))
                aleatoric_variances.append(0.0)

        if not all(torch.isfinite(torch.tensor(x)).item() for x in predictions + aleatoric_variances):
            raise ValueError("Chemprop 2 returned a non-finite T1 prediction or variance")
        if any(x < 0 for x in aleatoric_variances):
            raise ValueError("Chemprop 2 returned a negative aleatoric variance")

        return {
            "predictions": predictions,
            "aleatoric_variances": aleatoric_variances,
            "aleatoric_available": all(isinstance(model.predictor, MveFFN) for model in models),
            "fingerprint": fingerprint[0].cpu().tolist(),
        }

    return predict


def main():
    output = sys.stdout
    if len(sys.argv) != 6:
        print(json.dumps({"error": "Expected three T1 checkpoints, one fingerprint checkpoint, and a device"}), file=output, flush=True)
        return 2

    checkpoint_paths = sys.argv[1:4]
    fingerprint_checkpoint = sys.argv[4]
    device_name = sys.argv[5]
    with redirect_stdout(sys.stderr):
        try:
            predict = build_predictor(checkpoint_paths, fingerprint_checkpoint, device_name)
            predict("CC")
            print(json.dumps({"ready": True}), file=output, flush=True)
        except Exception as exc:
            print(
                json.dumps({"error": f"{type(exc).__name__}: {exc}"}),
                file=output,
                flush=True,
            )
            return 1

        for line in sys.stdin:
            try:
                smiles = json.loads(line)
                if not isinstance(smiles, str) or not smiles:
                    raise ValueError("Expected a nonempty SMILES string")
                response = predict(smiles)
            except Exception as exc:
                response = {"error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(response), file=output, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
