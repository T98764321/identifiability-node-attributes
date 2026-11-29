"""相图绘制：以 (n_coord, branching) 为平面，d_R 为分面，着色 gap；并画 gap-eta 散点。

用法：
    python -m uavrec.experiments.phase_gap.plot_phase \
        --in data/phase_gap/sweep.parquet --out data/phase_gap/figs
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def heatmap_slice(df, backup, term_conc, outdir):
    sub = df[(df.backup == backup) & (df.term_conc == term_conc)]
    depths = sorted(sub.depth.unique())
    fig, axes = plt.subplots(1, len(depths), figsize=(3.5 * len(depths), 3.2),
                             squeeze=False)
    vmax = float(np.nanmax(sub.gap_mean.values)) if len(sub) else 1.0
    for ax, d in zip(axes[0], depths):
        s = sub[sub.depth == d]
        pivot = s.pivot_table(index="n_coord", columns="branching",
                              values="gap_mean", aggfunc="mean")
        im = ax.imshow(pivot.values, origin="lower", aspect="auto",
                       vmin=0, vmax=max(vmax, 1e-6), cmap="viridis")
        ax.set_xticks(range(pivot.shape[1]))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(pivot.shape[0]))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel("branching b")
        ax.set_ylabel("n_coord")
        ax.set_title(f"d_R={d}")
    fig.suptitle(f"gap heatmap  backup={backup}  kappa={term_conc}")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="mean gap")
    path = os.path.join(outdir, f"gap_heatmap_backup{int(backup)}_k{term_conc}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def scatter_gap_eta(df, outdir):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sc = ax.scatter(df.eta_mean, df.gap_mean, c=df.depth, cmap="plasma", s=18)
    ax.set_xlabel("eta (无向边端点出度≥2 比例)")
    ax.set_ylabel("gap (角色分区不一致率)")
    ax.set_title("gap vs eta")
    fig.colorbar(sc, label="d_R")
    path = os.path.join(outdir, "gap_vs_eta.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = pd.read_parquet(args.inp)
    for backup in sorted(df.backup.unique()):
        for k in sorted(df.term_conc.unique()):
            heatmap_slice(df, backup, k, args.out)
    scatter_gap_eta(df, args.out)


if __name__ == "__main__":
    main()