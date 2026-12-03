"""Chemprop 2 process entry point. Run with the environment used by fingerprint."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys


def build_encoder(checkpoint, device_name):
    import torch
    from chemprop import data
    from chemprop.cli.utils import make_dataset
    from chemprop.models import MPNN, load_model

    device = torch.device(device_name)
    model = load_model(Path(checkpoint), multicomponent=False, mol_atom_bond=False)
    if type(model) is not MPNN:
        raise TypeError("Expected a single-component Chemprop 2 molecular MPNN checkpoint")
    model.to(device).eval()

    # Same single-SMILES inputs and defaults as the supplied fingerprint CLI.
    @torch.inference_mode()
    def encode(smiles):
        point = data.MoleculeDatapoint.from_smi(smiles)
        dataset = make_dataset([point], multi_hot_atom_featurizer_mode="V2")
        loader = data.build_dataloader(dataset, batch_size=1, num_workers=0,
                                       shuffle=False, drop_last=False)
        batch = next(iter(loader))
        batch.bmg.to(device)
        vd = batch.V_d.to(device) if batch.V_d is not None else None
        xd = batch.X_d.to(device) if batch.X_d is not None else None
        vector = model.encoding(batch.bmg, vd, xd, i=-1).cpu()
        if vector.shape != (1, 300) or not torch.isfinite(vector).all().item():
            raise ValueError(
                f"fingerprint --ffn-block-index -1 must return one finite 300-dimensional vector, "
                f"got shape {tuple(vector.shape)}"
            )
        return vector[0].tolist()

    return encode


def main():
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        try:
            encode = build_encoder(*sys.argv[1:])
            encode("CC")
            print(json.dumps({"ready": True}), file=output, flush=True)
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=output, flush=True)
            return 1

        for line in sys.stdin:
            try:
                response = {"vector": encode(json.loads(line))}
            except Exception as exc:
                response = {"error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(response), file=output, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
