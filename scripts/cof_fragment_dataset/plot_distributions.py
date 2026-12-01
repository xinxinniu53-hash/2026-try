"""Render the saved COF selection distributions with Matplotlib."""
import argparse
from pathlib import Path

from common import DATA, read_csv, read_json


def plot(root, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats = read_json(root / "reports/dataset_statistics.json")
    values = stats["distributions"]
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    figure.suptitle(f"ReDD-COFFEE finite fragments · {stats['selected']:,} selected structures")

    def histogram(axis, key, xlabel, width, color, align="edge"):
        pairs = sorted((float(k), v) for k, v in values[key].items())
        x, y = zip(*pairs)
        axis.bar(x, y, width=width, align=align, color=color)
        axis.set(xlabel=xlabel, ylabel="Fragments")

    histogram(axes[0, 0], "mw_bin_100_da", "Molecular weight (Da)", 92, "#28737a")
    histogram(axes[0, 1], "heavy_atom_bin_10", "Heavy atoms", 9.2, "#28737a")
    histogram(axes[1, 0], "aromatic_rings", "Aromatic rings", 0.88, "#28737a", align="center")
    histogram(axes[1, 1], "building_blocks", "Original cores per fragment", 0.88, "#28737a", align="center")
    axes[1, 1].set_xticks(sorted(map(int, values["building_blocks"])))
    names = {"BoronateEster": "Boronate ester", "Hydrazone": "Acylhydrazone"}
    families = sorted((names.get(k.removeprefix("redd:"), k.removeprefix("redd:")), v)
                      for k, v in values["linkage_families"].items())
    axes[0, 2].barh([k for k, _ in families], [n for _, n in families], color="#3c5582")
    axes[0, 2].set(xlabel="Fragments", ylabel="Linkage family")

    sim = list(read_csv(root / "reports/tanimoto_distribution.csv"))
    axes[1, 2].bar([float(row["bin_lower"]) for row in sim], [int(row["count"]) for row in sim],
                   width=0.047, color="#3c5582", align="edge")
    axes[1, 2].set(xlabel="Morgan Tanimoto similarity", ylabel="Sampled pairs", xlim=(0, 1.05))
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", linewidth=0.4, alpha=0.35)
        axis.set_axisbelow(True)
    figure.savefig(output, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot(args.root, args.output or args.root / "reports/cof_distributions.png")
