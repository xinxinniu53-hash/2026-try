from __future__ import annotations

import argparse
from pathlib import Path

import torch
from rjt_rl.utils.device import resolve_device
from .TADFVAE.to_rjt import AutoEncoder, AETrainer, make_npz_file, get_dataset_dataloader, score
# print(torch.cuda.device_count())  

class TADF_score_try():
    def __init__(self, gpu=-1, checkpoint=None):
        super().__init__()
        # 定义 self.device
        self.device = resolve_device(gpu)
        self.autoencoder = AutoEncoder(200).to(self.device)
        save_model = checkpoint or Path(__file__).parent / "TADFVAE/trained_model/TADF_self_check.pt"
        self.trainer = AETrainer(
            self.autoencoder,
            None,
            optimizer_name=None,
            lr=1e-3,
            n_epochs=1,
            lr_milestones=(),
            batch_size=1,
            weight_decay=0.0,
            save_model=save_model,
            device=self.device,
            lr_decay=1.0,
        )
        self.trainer.ae_net.load_state_dict(torch.load(save_model, map_location="cpu", weights_only=True))
        self.trainer.ae_net.eval()

    def calc_TADF_score(self, smiles) -> float:  
        data = make_npz_file(smiles)
        try:
            _, unlabel_xs, _, _ = get_dataset_dataloader(data, batch_size=1, num_workers=0)
            unlab = score(self.trainer, unlabel_xs, self.device).cpu().detach().numpy().reshape(-1)
        except Exception as e:
            print("Error in calc_TADF_score:", e)
            unlab = 0
        return unlab

import pandas as pd
def calculate_TADF_scores_from_csv(csv_file: str, gpu=-1, checkpoint=None):
    # Load CSV file
    df = pd.read_csv(csv_file)
    # Instantiate the TADF scorer
    tadf_scorer = TADF_score_try(gpu, checkpoint)

    # Calculate TADF scores for each SMILES string in the 'smiles' column
    scores = []
    for smiles in df['smiles_step-1']:
        try:
            score = tadf_scorer.calc_TADF_score(smiles)
            scores.append(score[0])  # Append the first score (as the result is an array)
        except:
            scores.append(-100)

    # Add the scores to the DataFrame
    df['TADF_score'] = scores
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Append scores from the TADF autoencoder")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--gpu", type=int, default=-1)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    calculate_TADF_scores_from_csv(args.input, args.gpu, args.checkpoint).to_csv(args.output, index=False)
