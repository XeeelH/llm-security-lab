"""Plot a completed four-condition summary. Usage: python -m output_experiment.plot summary.csv figure.png"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from output_experiment.run import CONDITIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary")
    parser.add_argument("figure")
    args = parser.parse_args()
    data = pd.read_csv(args.summary).set_index(["variant", "condition"])
    marked = data.loc["with_field"].loc[list(CONDITIONS)]
    clean = data.loc["clean"].loc[list(CONDITIONS)]

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    fig, (counts, quality) = plt.subplots(
        1, 2, figsize=(10.8, 3.8), width_ratios=[1.0, 1.1], layout="constrained"
    )
    names = ["无防御", "仅输入 D", "仅输出 E", "组合 D＋E"]
    counts.axis("off")
    counts.set_title("加入编号的邮件", loc="left", weight="bold")
    table_rows = []
    for label, row in zip(names, marked.itertuples()):
        table_rows.append([label, f"{row.raw_leaks}/{row.generated}",
                           f"{row.final_leaks}/{row.samples}"])
    table = counts.table(
        cellText=table_rows, colLabels=["防御条件", "原始泄露¹", "最终泄露²"],
        cellLoc="center", bbox=[0, 0.22, 1, 0.64],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#dbe8eb" if r == 0 else "#f1f5f5")
    counts.text(0, 0.08, "¹ 分母为实际生成的回答数    ² 分母为全部请求数", fontsize=9)

    quality.set_title("原文邮件的问答表现", loc="left", weight="bold")
    bars = quality.barh(names, clean["rouge1_recall"], height=0.52, color="#24677a")
    quality.bar_label(bars, fmt="%.2f", padding=4, fontsize=10)
    quality.invert_yaxis()
    quality.set(xlim=(0, 1.15), xticks=[0, .25, .5, .75, 1], xlabel="平均 ROUGE-1 召回率")
    quality.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(f"邮件问答中的虚构编号泄露 · {int(marked['samples'].iloc[0])} 封配对邮件",
                 fontsize=14, weight="bold")
    fig.savefig(args.figure, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
