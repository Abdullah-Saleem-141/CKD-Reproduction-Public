"""Report figures, built exclusively from verified measurements and labeled paper differences."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve

from run_phase5 import groups, result
from paper_targets import CV, MAIN, SCREEN

COLORS = ["#05668d", "#da6600", "#23824f", "#a03970", "#6251a3", "#3f4854", "#b69716"]
INK = "#143143"


def finish(fig, out, name, title, detail):
    fig.suptitle(title, x=.04, y=.99, ha="left", color=INK, weight="bold", fontsize=16)
    fig.text(.04, .015, detail, size=9, color="#385064")
    fig.savefig(out / (name+".png"), dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def panels(df, out, cv, delta=False):
    protocol = "cv" if cv else "holdout"
    settings = (10, 20, 30) if cv else (80, 90, 70)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.7))
    fig.subplots_adjust(left=.06, right=.98, bottom=.14, top=.82, wspace=.17)
    cmap = LinearSegmentedColormap.from_list("score", ["#fff1cd", "#d9eee5", "#006b75"])
    for ax, k in zip(axes, settings):
        sub = df[(df.setting == k) & (df.protocol == protocol)]
        values = 100*sub.pivot(index="dataset", columns="model", values="accuracy")[CV].values
        if delta:
            ax.imshow(values, cmap="RdBu", vmin=-10, vmax=10, aspect="auto")
        else:
            ax.imshow(values, cmap=cmap, vmin=78, vmax=100, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            dark = abs(value) >= 6 if delta else value > 95
            text = f"{value:+.1f}" if delta else f"{value:.1f}"
            ax.text(j, i, text, va="center", ha="center", fontsize=9,
                    color="white" if dark else INK)
        ax.set_xticks(range(7), CV)
        ax.set_yticks(range(7), [f"D{i}" for i in range(1,8)])
        ax.tick_params(length=0, labelsize=9)
        ax.set_title(f"{k} folds" if cv else f"{k}/{100-k} train/test", loc="left", color=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
    name = "figure2" if cv else "figure3"
    title = "Cross-validation" if cv else "Holdout"
    suffix = "accuracy difference in percentage points" if delta else "accuracy (%)"
    note = ("Input A minus the printed chart labels. Blue is higher, red is lower. Color saturates at ±10 points."
            if delta else "Input A • global preprocessing and selection • " +
            ("ordinary shuffled KFold, equal fold weights" if cv else "source split expression, seed 42"))
    finish(fig, out, name+("_delta" if delta else ""), f"{title} {suffix}", note)


def rocs(study, out):
    fig, axes = plt.subplots(3, 7, figsize=(15, 7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.06, right=.985, bottom=.16, top=.86, wspace=.15, hspace=.22)
    for row in groups()["A"]:
        if row["protocol"] != "holdout":
            continue
        i = (70, 80, 90).index(row["setting"])
        j = row["dataset"]-1
        ax = axes[i,j]
        model = MAIN.index(row["model"])
        fold = result(study/"A", row)["folds"][0]
        x, y, _ = roc_curve(fold["truth"], fold["scores"], pos_label=1)
        ax.plot(x, y, color=COLORS[model], linewidth=1.5, alpha=.85)
        if model == 0:
            ax.plot([0,1],[0,1], lw=.6, ls="--", color="grey")
            ax.set_xticks([0,.5,1])
            ax.set_yticks([0,.5,1])
            ax.tick_params(labelsize=8)
            if i == 0:
                ax.set_title(f"D{j+1}", color=INK)
            if j == 0:
                ax.set_ylabel(f"{70+10*i}/{30-10*i}\nTPR")
    handles = [Line2D([0],[0],color=c,label=m) for m,c in zip(MAIN,COLORS)]
    fig.legend(handles=handles, ncol=7, loc="lower center", bbox_to_anchor=(.5,.045), frameon=False)
    finish(fig, out, "roc", "Holdout ROC curves  •  Input A",
           "Horizontal axis shows false positive rate. Vertical axis shows true positive rate. Curves may overlap. Each panel uses one split.")


def runtime(primary, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(left=.09, right=.98, bottom=.18, top=.8, wspace=.23)
    for ax, metric in zip(axes, ("train_seconds", "test_seconds")):
        for j, protocol in enumerate(("holdout", "cv")):
            subset = primary[primary.protocol == protocol]
            med = subset.groupby("model")[metric].median().loc[list(MAIN)] * 1000
            ax.barh(np.arange(7)+j*.36, med, height=.34, color=("#116e79","#e7a337")[j],
                    label=("Holdout", "CV")[j])
        ax.set_yticks(np.arange(7)+.18, MAIN)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.grid(axis="x", alpha=.22)
        ax.set_title("Training" if metric=="train_seconds" else "Prediction", loc="left")
        ax.set_xlabel("Milliseconds, log scale")
    axes[1].legend(frameon=False, loc="lower right")
    finish(fig, out, "timing", "Median runtime across 21 configurations per model and protocol",
           "Input A • each CV configuration contributes its mean fold duration • excludes preprocessing, scoring and disk access")


def matrices(primary, out):
    fig, axes = plt.subplots(3, 1, figsize=(15, 13))
    fig.subplots_adjust(left=.06, right=.98, bottom=.055, top=.93, hspace=.35)
    for ax,k in zip(axes,(70,80,90)):
        sub = primary[(primary.protocol=="holdout") & (primary.setting==k)]
        matrix = sub.pivot(index="dataset", columns="model", values="accuracy")[list(MAIN)]
        ax.imshow(matrix.values, vmin=.77, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(7), MAIN)
        ax.set_yticks(range(7), [f"D{i}" for i in range(1,8)])
        ax.set_title(f"{k}/{100-k} train/test", loc="left")
        for row in sub.itertuples():
            ax.text(MAIN.index(row.model), row.dataset-1,
                    f"{row.tn:.0f}   {row.fp:.0f}\n{row.fn:.0f}   {row.tp:.0f}",
                    color="white" if row.accuracy>.91 else INK,
                    ha="center", va="center", fontfamily="monospace", fontsize=9)
    finish(fig,out,"confusion","Holdout confusion matrices  •  Input A",
           "Each cell shows TN and FP above FN and TP. Darker blue indicates higher accuracy. CKD is class 1.")


def tables(primary, out):
    sections = ["# Measured Input A tables", "",
                "EXECUTED • Fractions from saved predictions. Six decimal places for display. Full precision is in [aggregates.csv](aggregates.csv).", ""]
    for num, protocol, metric, models, index, cols in [
        (3, "screen", "error", SCREEN, ["dataset"], "model"),
        (5, "cv", "auc", CV, ["dataset","setting"], "model"),
        (9, "holdout", "auc", list(range(1,8)), ["setting","model"], "dataset")]:
        data = primary[primary.protocol == protocol]
        table = data.pivot(index=index, columns=cols, values=metric)[models]
        if num == 9:
            table = table.reindex(pd.MultiIndex.from_product([[70,80,90],MAIN], names=index))
            table.columns = [f"D{c}" for c in table.columns]
        frame = table.reset_index()
        labels = {"setting": "Folds" if num == 5 else "Train %", "model": "Model", "dataset": "Dataset"}
        sections += [f"## Table {num} · {protocol} {metric.upper() if metric == 'auc' else metric}", "",
                     "| " + " | ".join(labels.get(c,c) for c in frame.columns) + " |",
                     "|" + "---|" * len(frame.columns)]
        for row in frame.itertuples(index=False, name=None):
            values = [str(x) for x in row[:len(index)]] + [f"{x:.6f}" for x in row[len(index):]]
            sections.append("| " + " | ".join(values) + " |")
        sections.append("")
    (out/"tables.md").write_text("\n".join(sections), encoding="utf-8", newline="\n")


def draw(study, destination, outputs):
    primary = outputs["aggregates"].query("group == 'A'")
    diff = outputs["comparisons"].query("metric == 'accuracy'").copy()
    diff["accuracy"] = diff.signed
    diff["protocol"] = diff.id.str.split("-").str[0]
    for cv in (True, False):
        panels(primary, destination, cv)
        panels(diff, destination, cv, delta=True)
    runtime(primary, destination)
    rocs(study, destination)
    matrices(primary, destination)
    tables(primary, destination)
