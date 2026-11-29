"""替代 plot_phase.py：从 parquet 导出可直接写进论文的表格数据（不画图，零额外依赖）。

用法：
    python -m uavrec.experiments.phase_gap.export_tables \
        --in data/phase_gap/sweep.parquet --out data/phase_gap/tables
"""
import argparse
import os
import pandas as pd

def df_to_markdown(df):
    """手动生成 Markdown 表格，不依赖 tabulate"""
    cols = df.columns
    lines = []
    # 表头
    lines.append("| index | " + " | ".join(str(c) for c in cols) + " |")
    lines.append("|---|" + "|".join(["---"] * len(cols)) + "|")
    # 数据行
    for idx, row in df.iterrows():
        lines.append(f"| {idx} | " + " | ".join(str(val) for val in row.values) + " |")
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = pd.read_parquet(args.inp)

    # 1. 导出全局明细 CSV
    csv_path = os.path.join(args.out, "sweep_detail.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Saved] Raw detail data -> {csv_path}")

    # 2. 生成用于论文的主表
    md_path = os.path.join(args.out, "gap_summary_tables.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Gap 参数空间相图数据表\n\n")
        f.write("以下表格为 `mean_gap`。\n\n")

        for backup in sorted(df.backup.unique()):
            for kappa in sorted(df.term_conc.unique()):
                sub = df[(df.backup == backup) & (df.term_conc == kappa)]

                f.write(f"## backup={backup}, kappa={kappa}\n\n")

                for d in sorted(sub.depth.unique()):
                    s_d = sub[sub.depth == d]
                    # 透视成矩阵
                    pivot = s_d.pivot_table(
                        index="n_coord", columns="branching",
                        values="gap_mean", aggfunc="mean"
                    ).round(3)

                    # 重命名列名
                    pivot.columns = [f"b={c}" for c in pivot.columns]
                    pivot.index = [f"n_C={r}" for r in pivot.index]

                    f.write(f"### d_R = {d}\n")
                    f.write(df_to_markdown(pivot))
                    f.write("\n\n")

    print(f"[Saved] Markdown tables -> {md_path}")

if __name__ == "__main__":
    main()