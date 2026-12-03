"""Fixed calibration populations for T1 Rank_Add."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

LATENT_DIM = 300


def locate_file(value, *, reference=False):
    """Resolve an explicit path, or find a uniquely named input in the project."""
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()

    project = Path(__file__).resolve().parents[3]
    candidates = {p.resolve() for p in project.rglob(path.name) if p.is_file()}
    if reference:
        attachments = project.parent / "attachments"
        candidates.update(p.resolve() for p in attachments.glob(f"*/{path.name}") if p.is_file())
    elif path.is_absolute():
        # Many Chemprop runs contain best.pt. Match the run folder as well.
        tail = path.parts[-4:]
        candidates = {p for p in candidates if p.parts[-len(tail):] == tail}
    else:
        candidates = {p for p in candidates if p.parts[-len(path.parts):] == path.parts}

    if len(candidates) == 1:
        return candidates.pop()
    detail = f"; matches: {sorted(str(p) for p in candidates)}" if candidates else ""
    raise FileNotFoundError(f"Cannot resolve {path} in project {project}{detail}")


def _read_numeric(path, columns):
    data = pd.read_csv(path, usecols=columns, encoding="utf-8-sig")
    try:
        values = data[columns].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} contains nonnumeric values in the calibration columns") from exc
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError(f"{path} must contain nonempty, finite numeric calibration values")
    return values


class RankAddCalibration:
    def __init__(self, latent_path, variance_path, *, k: int, threshold: float):
        if not 0 <= threshold <= 1:
            raise ValueError(f"Expected rank_add_threshold in [0, 1], got {threshold}")
        self.k = k
        self.threshold = threshold
        vectors = _read_numeric(latent_path, [f"fp_{i}" for i in range(LATENT_DIM)])
        variances = _read_numeric(variance_path, ["Ensemble_Variance"]).ravel()
        if not 1 <= k < len(vectors):
            raise ValueError(f"Expected at least knn_k + 1 reference rows, got k={k}, n={len(vectors)}")
        if (variances < 0).any():
            raise ValueError(f"{variance_path} contains a negative Ensemble_Variance")

        self.index = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="brute", n_jobs=1)
        self.index.fit(vectors)
        # sklearn excludes the queried row itself only when X is omitted.
        # A different row with the same vector is still a zero-distance neighbor.
        distances, _ = self.index.kneighbors()
        self.distance_reference = np.sort(distances.mean(axis=1))
        self.variance_reference = np.sort(variances)

    @staticmethod
    def percentile(reference, value):
        """Right-inclusive empirical CDF, including all ties."""
        return float(np.searchsorted(reference, value, side="right") / len(reference))

    def score(self, vector, variance):
        vector = np.asarray(vector, dtype=np.float64)
        if vector.shape != (LATENT_DIM,) or not np.isfinite(vector).all():
            raise ValueError(f"Expected a finite {LATENT_DIM}-dimensional Chemprop encoding")
        if not np.isfinite(variance) or variance < 0:
            raise ValueError("Expected a finite nonnegative T1 ensemble variance")
        neighbors = self.index.kneighbors(vector.reshape(1, -1), return_distance=True)[0]
        distance = float(neighbors.mean())
        distance_rank = self.percentile(self.distance_reference, distance)
        variance_rank = self.percentile(self.variance_reference, variance)
        rank_add = (distance_rank + variance_rank) / 2

        return {
            f"KNN_Distance_K{self.k}": distance,
            "Distance_Rank": distance_rank,
            "Variance_Rank": variance_rank,
            "Rank_Add": rank_add,
            "Rank_Add_Rejected": rank_add > self.threshold,
        }
