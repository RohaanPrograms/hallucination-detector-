"""Report figure: test AUROC of every detector on each task.

    python make_figures.py      ->  figures/auroc_by_task.png and .pdf

Reads results/<method>/metrics.csv for the five detectors and draws a grouped
bar chart (one group per test set, one bar per detector). Trained detectors are
solid, training-free ones hatched, so the two families stay distinct in
grayscale print. Bars grow from chance (AUROC 0.5), so a bar's height is how
far the detector is above (or below) guessing. A black tick in each group
marks the length rule (raw word count as the score), the shortcut every method
should beat. The exact numbers are in the report's results table.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score

from data_utils import TEST_SPLITS, load_split

ROOT = Path(__file__).parent
OUT = ROOT / "figures"

# (results folder, legend name, trained?) in legend order; colours are the
# validated categorical slots 1-5, assigned in fixed order.
METHODS = [
    ("tfidf", "TF-IDF + LR", True),
    ("finetune", "Fine-tuned DistilBERT (Q+A)", True),
    ("finetune_src", "Fine-tuned DistilBERT (+ evidence)", True),
    ("nli", "NLI checker", False),
    ("selfcheckgpt", "SelfCheckGPT", False),
]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TASKS = {"test_qa": "QA\n(seen in training)", "test_dialogue": "Dialogue\n(unseen type)",
         "test_summarization": "Summarization\n(unseen type)"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def auroc_table():
    rows = []
    for folder, name, _ in METHODS:
        m = pd.read_csv(ROOT / "results" / folder / "metrics.csv")
        m = m[~m["method"].str.startswith("length")].set_index("split")  # nli/metrics.csv also has the length rule
        rows += [{"method": name, "split": s, "auroc": m.loc[s, "auroc"]} for s in TEST_SPLITS]
    for s in TEST_SPLITS:  # length rule: rank rows by word count
        df = load_split(s)
        rows.append({"method": "length rule", "split": s,
                     "auroc": roc_auc_score(df["label"], df["response"].str.split().str.len())})
    return pd.DataFrame(rows).pivot(index="split", columns="method", values="auroc").loc[TEST_SPLITS]


def main():
    table = auroc_table()
    OUT.mkdir(exist_ok=True)
    table.round(3).to_csv(OUT / "auroc_by_task.csv")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TEXT2,
                         "hatch.linewidth": 0.8, "hatch.color": "white"})
    fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=300)
    n, group_w = len(METHODS), 0.8
    bar_w, gap = group_w / n, 0.012
    for g, split in enumerate(TEST_SPLITS):
        for i, ((_, name, trained), color) in enumerate(zip(METHODS, COLORS)):
            x = g - group_w / 2 + bar_w * (i + 0.5)
            ax.bar(x, table.loc[split, name] - 0.5, bottom=0.5, width=bar_w - 2 * gap, color=color,
                   hatch=None if trained else "////", linewidth=0, zorder=3)
        ln = table.loc[split, "length rule"]
        ax.plot([g - group_w / 2 - 0.03, g + group_w / 2 + 0.03], [ln, ln], color=TEXT, lw=1.6, zorder=4)
        ax.text(g + group_w / 2 + 0.05, ln, f"length\n{ln:.2f}", va="center", ha="left",
                fontsize=7, color=TEXT2, linespacing=0.9)

    ax.axhline(0.5, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(-0.5, 0.495, "chance", fontsize=7, color=TEXT2, va="top")
    ax.set_xticks(range(len(TEST_SPLITS)), [TASKS[s] for s in TEST_SPLITS], color=TEXT)
    ax.set_xlim(-0.5, len(TEST_SPLITS) - 0.35)
    ax.set_ylim(0.47, 1.0)
    ax.set_ylabel("Test AUROC", color=TEXT)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.tick_params(colors=TEXT2, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

    handles = [Patch(facecolor=c, hatch=None if t else "////", edgecolor="white", linewidth=0, label=name)
               for (_, name, t), c in zip(METHODS, COLORS)]
    handles.append(Line2D([], [], color=TEXT, lw=1.6, label="Length rule (word count)"))
    # column-major fill: row 1 = trained, row 2 = training-free + length rule
    handles = [handles[i] for i in (0, 3, 1, 4, 2, 5)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
              frameon=False, fontsize=7.5, handlelength=2.2, handleheight=1.3, columnspacing=1.2)
    ax.set_title("Solid = trained on QA    Hatched = training-free", loc="left", fontsize=7.5,
                 color=TEXT2, pad=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"auroc_by_task.{ext}", bbox_inches="tight", facecolor="white")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
