"""Rebuild every figure of the LRE submission from the repository result files.

Usage:  python make_figures.py --repo <path to arabic-social-media-finetuning> --out .
Outputs Fig1..Fig7 (.eps/.pdf/.tif) for the article and ESM_Fig1..ESM_Fig3 for Online Resource 1.

Values that are not stored in the repository's result files (script-subset scores of the
fine-tuned encoders, tokenizer fertility, few-shot LLM per-script scores) are copied from the
outputs of analysis/paired_tests_finetuned.py and analysis/tokenizer_coverage.py as reported
in the manuscript; they are marked SRC=analysis below and listed in numbers_audit.csv.
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import f1_score, confusion_matrix
import figstyle as fs

fs.apply()
ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--out", default=".")
a = ap.parse_args()
R = a.repo.rstrip("/") + "/"
O = a.out.rstrip("/") + "/"

# ---------------------------------------------------------------- data
main = pd.read_csv(R + "results/main/oof_metrics_summary.csv").set_index("model")
abl = pd.read_csv(R + "results/ablation/oof_metrics_summary.csv").set_index("model")
sub = pd.read_csv(R + "results/main/metadata_subgroup_summary.csv")
trf = pd.read_csv(R + "results/main/source_transfer_summary.csv")
llm = pd.read_csv(R + "results/llm_fewshot/llm_predictions.csv")
ft = pd.read_csv(R + "predictions/finetuned_oof_predictions.csv.gz")
lex = pd.read_csv(R + "predictions/lexical_ablation_oof_predictions.csv.gz")

gold = llm.set_index("row")["gold"].sort_index()          # gold label of every cleaned row
idx = np.sort(lex.source_row_index.unique())                # cleaned row order = sorted source index
lex["row"] = lex.source_row_index.map(dict(zip(idx, range(len(idx)))))
SEEDS = [13, 29, 47]

ftsum = {}
for m, g in ft.groupby("model"):
    s = [f1_score(gold.loc[x.row], x.pred, average="macro") for _, x in g.groupby("seed")]
    ftsum[m] = (np.mean(s), np.std(s, ddof=1))

NAME = {
    "xlmr": "XLM-R", "dziribert": "DziriBERT", "marbert": "MARBERT", "marbertv2": "MARBERTv2",
    "camelbert_da": "CAMeLBERT-DA",
    "wordchar_TFIDF_LinearSVC": "Word+char TF-IDF + SVM", "wordchar_TFIDF_LogisticRegression": "Word+char TF-IDF + LR",
    "char_TFIDF_LinearSVC": "Char TF-IDF + SVM", "char_TFIDF_LogisticRegression": "Char TF-IDF + LR",
    "word_TFIDF_LinearSVC": "Word TF-IDF + SVM", "word_TFIDF_ComplementNB": "Word TF-IDF + CNB",
    "word_TFIDF_LogisticRegression": "Word TF-IDF + LR", "word_TFIDF_MultinomialNB": "Word TF-IDF + MNB",
    "XLMR_frozen_LinearSVC": "XLM-R frozen + SVM", "MARBERT_frozen_LinearSVC": "MARBERT frozen + SVM",
    "BiLSTM_random_embeddings": "BiLSTM", "TextCNN_random_embeddings": "TextCNN",
}


def fam(m):
    if m in ftsum: return "Fine-tuned encoder"
    if "frozen" in m: return "Frozen encoder"
    if m.startswith(("BiLSTM", "TextCNN")): return "Neural (from scratch)"
    if m == "llm": return "Few-shot LLM"
    return "Lexical (TF-IDF)"


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


# ---------------------------------------------------------------- Fig 1: corpus construction
fig = plt.figure(figsize=(fs.FULL, 62 * fs.MM))
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1], wspace=0.45, hspace=0.9)
ax = fig.add_subplot(gs[:, 0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
steps = [("Merged source file", "60,000 posts, 10 source tags"),
         ("Binary label + non-empty text", "11,664 posts"),
         ("Remove conflicting exact-text groups", "\u221274 posts (20 groups)"),
         ("Analysis corpus", "11,590 posts: 6,433 label 0 / 5,157 label 1")]
ys = [0.88, 0.62, 0.36, 0.10]
for i, ((t, s), y) in enumerate(zip(steps, ys)):
    fc = "#FFFFFF" if i < 3 else "#E8F1F8"
    ax.add_patch(FancyBboxPatch((0.04, y - 0.08), 0.92, 0.16, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=fc, ec="black", lw=0.75))
    ax.text(0.5, y + 0.03, t, ha="center", va="center", fontsize=8, fontweight="bold")
    ax.text(0.5, y - 0.035, s, ha="center", va="center", fontsize=7.5)
    if i < 3:
        ax.annotate("", xy=(0.5, ys[i + 1] + 0.085), xytext=(0.5, y - 0.085),
                    arrowprops=dict(arrowstyle="-|>", lw=0.75, color="black"))
ax.text(0.53, 0.75, "not_applicable / ambiguous excluded (48,336)", fontsize=6.5, ha="left", va="center", color="#404040")
panel(ax, "a", x=0.04, y=1.0)

ax2 = fig.add_subplot(gs[0, 1])
src = [("CTAB", 5906), ("TD_Multi", 5421), ("8 other tags", 263)]
ax2.barh([s[0] for s in src][::-1], [s[1] for s in src][::-1], color=fs.OI["blue"], height=0.6,
         hatch=["", "", "////"][::-1] and None, edgecolor="black", lw=0.5)
for i, (n, v) in enumerate(src[::-1]):
    ax2.text(v + 80, i, f"{v:,} ({v/11590:.1%})", va="center", fontsize=7)
ax2.set_xlim(0, 8200); ax2.set_xlabel("Posts in analysis corpus")
panel(ax2, "b")

ax3 = fig.add_subplot(gs[1, 1])
lab = sub[(sub.field == "language") & (sub.model == "wordchar_TFIDF_LinearSVC")].set_index("value")
rowsS = [("Latin", "latin"), ("Arabic", "arabic"), ("Mixed", "mixed")]
for i, (n, k) in enumerate(rowsS[::-1]):
    n0, n1, nn = int(lab.loc[k, "n_label0"]), int(lab.loc[k, "n_label1"]), int(lab.loc[k, "n"])
    ax3.barh(i, 100 * n0 / nn, color=fs.OI["sky"], edgecolor="black", lw=0.5, height=0.6)
    ax3.barh(i, 100 * n1 / nn, left=100 * n0 / nn, color=fs.OI["vermillion"], hatch="////", edgecolor="black", lw=0.5, height=0.6)
    ax3.text(100 * n0 / nn / 2, i, f"{100*n0/nn:.1f}", ha="center", va="center", fontsize=6.5)
    ax3.text(100 * n0 / nn + 100 * n1 / nn / 2, i, f"{100*n1/nn:.1f}", ha="center", va="center", fontsize=6.5,
             bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
ax3.set_yticks(range(3)); ax3.set_yticklabels([f"{n} (n = {int(lab.loc[k,'n']):,})" for n, k in rowsS[::-1]])
ax3.set_xlim(0, 100); ax3.set_xlabel("Label share within recorded language tag (%)")
ax3.legend(handles=[plt.Rectangle((0,0),1,1,fc=fs.OI["sky"],ec="black",lw=0.5,label="Label 0"),
                    plt.Rectangle((0,0),1,1,fc=fs.OI["vermillion"],hatch="////",ec="black",lw=0.5,label="Label 1 (negative claim)")],
           loc="upper center", bbox_to_anchor=(0.45, -0.62), ncol=2, fontsize=6.5)
panel(ax3, "c")
fs.save(fig, O + "Fig2"); plt.close(fig)

# ---------------------------------------------------------------- Fig 1: graphical overview
fig, ax = plt.subplots(figsize=(fs.FULL, 80 * fs.MM)); ax.set_xlim(-1.5, 101.5); ax.set_ylim(-0.5, 51.5); ax.axis("off")


def card(x, w, head, lines, hc="#E8F1F8"):
    ax.add_patch(FancyBboxPatch((x, 1), w, 49, boxstyle="round,pad=0.2,rounding_size=1.0", fc="white", ec="black", lw=0.75, clip_on=False))
    ax.add_patch(FancyBboxPatch((x, 44), w, 6, boxstyle="round,pad=0.2,rounding_size=1.0", fc=hc, ec="black", lw=0.75, clip_on=False))
    ax.text(x + w / 2, 47, head, ha="center", va="center", fontsize=7.5, fontweight="bold")
    y = 41
    for t, kw in lines:
        ax.text(x + w / 2, y, t, ha="center", va="top", fontsize=6.3, style=kw.get("style", "normal"),
                fontweight=kw.get("fw", "normal"), color=kw.get("c", "black"), linespacing=1.2)
        y -= kw.get("dy", 4.0)


xs, w = [0, 20.5, 41, 61.5, 82], 18
card(xs[0], w, "Tunisian posts", [
    ("11,590 posts", {"fw": "bold", "dy": 5}), ("Latin script 62.5%", {}), ("Arabic script 35.8%", {}),
    ("Mixed 1.7%", {"dy": 6}), ("\u201ckhallast el commande\nw ma wsel chay\u201d", {"style": "italic", "dy": 7.5}),
    ("invented Arabizi\nexample, label 1", {"c": "#404040"})])
card(xs[1], w, "Labelling", [
    ("Qwen 2.5 7B", {}), ("pre-labels", {"dy": 3.6}), ("\u2193", {"dy": 3.6}),
    ("two annotators", {}), ("review every post", {"dy": 3.6}), ("\u2193", {"dy": 3.6}),
    ("joint adjudication", {"dy": 6}), ("0: reliable / satisfied", {}), ("1: negative claim", {})])
card(xs[2], w, "Grouped CV", [
    ("5 outer folds", {}), ("\u00d7 3 seeds", {"dy": 6}), ("identical texts never", {}), ("cross partitions", {"dy": 6}),
    ("selection on inner", {}), ("validation only", {"dy": 6}), ("one out-of-fold", {}), ("prediction per post", {})])
card(xs[3], w, "18 systems", [("", {"dy": 0})])
fams = [("TF-IDF (8)", "Lexical (TF-IDF)"), ("From scratch (2)", "Neural (from scratch)"),
        ("Frozen (2)", "Frozen encoder"), ("Fine-tuned (5)", "Fine-tuned encoder"), ("Few-shot LLM (1)", "Few-shot LLM")]
for i, (t, f) in enumerate(fams):
    c, mk = fs.FAMILY[f]
    ax.plot(xs[3] + 2.6, 38.5 - i * 5.4, mk, color=c, mec="black", mew=0.4, ms=6 if mk == "*" else 4.5)
    ax.text(xs[3] + 4.6, 38.5 - i * 5.4, t, va="center", fontsize=6.3)
ax.text(xs[3] + w / 2, 6.5, "paired cluster-aware\ntests, Holm-corrected", ha="center", fontsize=6.0, color="#404040", linespacing=1.15)
card(xs[4], w, "Findings", [
    ("XLM-R fine-tuned", {"fw": "bold"}), ("0.903 > TF-IDF 0.883", {}), ("in all 3 seeds", {"dy": 6}),
    ("Arabic-script", {"fw": "bold"}), ("encoders lead on", {}), ("Arabic, trail on", {}), ("Arabizi", {"dy": 6}),
    ("8-shot LLM", {"fw": "bold"}), ("0.731", {})], hc="#FCE9D6")
for x in xs[:-1]:
    ax.annotate("", xy=(x + w + 2.3, 25.5), xytext=(x + w + 0.3, 25.5), arrowprops=dict(arrowstyle="-|>", lw=1.0))
fs.save(fig, O + "Fig1"); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: nested grouped CV as fold blocks
fig, ax = plt.subplots(figsize=(fs.FULL, 58 * fs.MM)); ax.set_xlim(0, 100); ax.set_ylim(-1, 33); ax.axis("off")
cols = [fs.OI["sky"], fs.OI["orange"], fs.OI["green"], fs.OI["purple"], fs.OI["yellow"]]
x0, W = 14, 60
for r in range(5):
    y = 26 - r * 5.6
    ax.text(x0 - 1.5, y + 1.6, f"Outer fold {r+1}", ha="right", va="center", fontsize=7)
    for k in range(5):
        xx = x0 + k * W / 5
        if k == r:
            ax.add_patch(plt.Rectangle((xx, y), W / 5, 3.2, fc="#303030", ec="black", lw=0.6))
            ax.text(xx + W / 10, y + 1.6, "test", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
        else:
            ax.add_patch(plt.Rectangle((xx, y), W / 5, 3.2, fc=cols[k], ec="black", lw=0.6, alpha=0.55))
    # inner validation slice (1/10 of training) drawn inside the first training block
    kk = 0 if r != 0 else 1
    xx = x0 + kk * W / 5
    ax.add_patch(plt.Rectangle((xx, y), W / 5 * 0.4, 3.2, fc="white", ec="black", lw=0.6, hatch="////"))
ax.text(x0 + W / 2, 32.6, "11,590 posts partitioned by exact-text group (StratifiedGroupKFold, k = 5)", ha="center", fontsize=7)
for k in range(5):
    ax.text(x0 + (k + 0.5) * W / 5, 29.6, f"G{k+1}", ha="center", fontsize=6.5, color="#404040")
lx = x0 + W + 3
ax.add_patch(plt.Rectangle((lx, 24), 3, 2.4, fc=fs.OI["sky"], ec="black", lw=0.6, alpha=0.55))
ax.text(lx + 4, 25.2, "inner training (8,344 posts)", va="center", fontsize=6.8)
ax.add_patch(plt.Rectangle((lx, 19.5), 3, 2.4, fc="white", ec="black", lw=0.6, hatch="////"))
ax.text(lx + 4, 20.7, "inner validation (928): selection only", va="center", fontsize=6.8)
ax.add_patch(plt.Rectangle((lx, 15), 3, 2.4, fc="#303030", ec="black", lw=0.6))
ax.text(lx + 4, 16.2, "outer test (2,318): predicted once", va="center", fontsize=6.8)
ax.text(lx, 9.5, "Repeated for seeds 13, 29, 47:\none out-of-fold prediction per\npost, system and seed", fontsize=6.8, va="center")
ax.text(x0 + W / 2, -0.5, "No exact-text group is shared between training, validation and test (Eq. 1)", ha="center", fontsize=6.8, style="italic")
fs.save(fig, O + "Fig3"); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: all systems
rows = []
for m in main.index:
    if m == "majority": continue
    rows.append((NAME[m], main.loc[m, "macro_f1_mean"], main.loc[m, "macro_f1_std"], fam(m)))
for m, (mu, sd) in ftsum.items():
    rows.append((NAME[m] + " fine-tuned", mu, sd, "Fine-tuned encoder"))
rows.append(("Llama 3.2 3B, 8-shot\u2020", f1_score(llm.gold, llm.pred, average="macro"), np.nan, "Few-shot LLM"))
rows.append(("Char 3\u20135 TF-IDF + SVM (fixed)", abl.loc["char_3_5", "macro_f1_mean"], abl.loc["char_3_5", "macro_f1_sd"], "Lexical (TF-IDF)"))
df = pd.DataFrame(rows, columns=["name", "mu", "sd", "fam"]).sort_values("mu")
fig = plt.figure(figsize=(fs.FULL, 112 * fs.MM))
gsx = fig.add_gridspec(1, 2, width_ratios=[2.3, 1], wspace=0.08)
ax = fig.add_subplot(gsx[0, 0])
hyb = main.loc["wordchar_TFIDF_LinearSVC", "macro_f1_mean"]
ax.axvline(hyb, ls="--", lw=0.75, color="black", zorder=0)
ax.text(hyb, len(df) - 0.1, " best lexical", fontsize=6.5, va="bottom")
for i, r in enumerate(df.itertuples()):
    c, mk = fs.FAMILY[r.fam]
    ax.errorbar(r.mu, i, xerr=None if np.isnan(r.sd) else r.sd, fmt=mk, color=c, mec="black", mew=0.4,
                ms=7 if mk == "*" else 5, capsize=2, elinewidth=0.8)
    ax.text(r.mu + 0.006, i, f"{r.mu:.4f}", va="center", fontsize=6.5)
ax.set_yticks(range(len(df))); ax.set_yticklabels(df.name)
ax.set_xlim(0.72, 0.93); ax.grid(axis="x"); ax.set_axisbelow(True)
ax.set_xlabel("Out-of-fold macro-F1 (mean \u00b1 SD over three seeds)")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker=fs.FAMILY[k][1], color=fs.FAMILY[k][0], mec="black", mew=0.4, ls="", ms=6, label=k)
     for k in ["Fine-tuned encoder", "Lexical (TF-IDF)", "Neural (from scratch)", "Frozen encoder", "Few-shot LLM"]]
ax.legend(handles=h, loc="upper left")
panel(ax, "a", x=-0.02)
# panel b: paired contrasts of fine-tuned encoders vs word+char (SRC=analysis, Table 6 of the manuscript)
axb = fig.add_subplot(gsx[0, 1])
D = [("XLM-R", 0.0197, 0.0119, 0.0284, 3), ("DziriBERT", 0.0044, -0.0022, 0.0110, 0),
     ("MARBERT", 0.0021, -0.0054, 0.0088, 0), ("MARBERTv2", 0.0021, -0.0039, 0.0088, 0),
     ("CAMeLBERT-DA", -0.0137, -0.0234, -0.0057, 3)]
axb.axvline(0, color="black", lw=0.75, ls="--")
for i, (n, d, lo, hi, k) in enumerate(D[::-1]):
    axb.plot([lo, hi], [i, i], color=fs.OI["blue"], lw=1.6, solid_capstyle="butt")
    axb.plot(d, i, "D", color=fs.OI["blue"], mec="black", mew=0.4, ms=5)
    axb.text(0.033, i, f"{k}/3" + (" *" if k == 3 else ""), va="center", fontsize=6.8)
axb.set_yticks(range(5)); axb.set_yticklabels([d[0] for d in D[::-1]]); axb.yaxis.tick_right()
axb.spines["right"].set_visible(True); axb.spines["left"].set_visible(False)
axb.set_xlim(-0.03, 0.045); axb.set_ylim(-0.6, 4.6)
axb.set_xlabel("\u0394 macro-F1 vs word+char\n(95% CI envelope; seeds significant)")
axb.grid(axis="x"); axb.set_axisbelow(True)
panel(axb, "b", x=0.0)
fs.save(fig, O + "Fig4"); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: script-level heatmap
def subv(model, lang):
    r = sub[(sub.field == "language") & (sub.value == lang) & (sub.model == model)]
    return float(r.macro_f1_mean.iloc[0])
# SRC=analysis (paired_tests_finetuned.py, manuscript Table 10) for fine-tuned and fixed lexical rows
H = [("XLM-R fine-tuned", 0.9102, 0.8883), ("DziriBERT fine-tuned", 0.8879, 0.8846),
     ("MARBERT fine-tuned", 0.8771, 0.8957), ("MARBERTv2 fine-tuned", 0.8800, 0.8912),
     ("CAMeLBERT-DA fine-tuned", 0.8559, 0.8889),
     ("Word+char TF-IDF + SVM", subv("wordchar_TFIDF_LinearSVC", "latin"), subv("wordchar_TFIDF_LinearSVC", "arabic")),
     ("Char 3\u20135 TF-IDF + SVM (fixed)", 0.8876, 0.8593),
     ("XLM-R frozen + SVM", subv("XLMR_frozen_LinearSVC", "latin"), subv("XLMR_frozen_LinearSVC", "arabic")),
     ("MARBERT frozen + SVM", subv("MARBERT_frozen_LinearSVC", "latin"), subv("MARBERT_frozen_LinearSVC", "arabic")),
     ("Llama 3.2 3B, 8-shot\u2020", 0.7303, 0.7280)]
M = np.array([[h[1], h[2]] for h in H]); ref = M[5]
D = M - ref
fig, ax = plt.subplots(figsize=(fs.HALF * 1.25, 92 * fs.MM))
im = ax.imshow(np.clip(D, -0.04, 0.04), cmap="PuOr_r", vmin=-0.04, vmax=0.04, aspect="auto")
for i in range(len(H)):
    for j in range(2):
        t = f"{M[i, j]:.3f}" + ("" if i == 5 else f"\n({D[i, j]:+.3f})")
        ax.text(j, i, t, ha="center", va="center", fontsize=6.5,
                color="white" if abs(D[i, j]) > 0.03 else "black", fontweight="bold" if i == 5 else None)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Latin script\n(n = 7,243)", "Arabic script\n(n = 4,148)"])
ax.xaxis.tick_top(); ax.set_yticks(range(len(H))); ax.set_yticklabels([h[0] for h in H])
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[-0.04, -0.02, 0, 0.02, 0.04])
cb.set_label("Difference from word+char TF-IDF\n(clipped at \u00b10.04)", fontsize=7); cb.ax.tick_params(labelsize=6.5)
cb.outline.set_linewidth(0.5)
fs.save(fig, O + "Fig5"); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: fertility vs score
# SRC=analysis (tokenizer_coverage.py, manuscript Table 11) and Table 10
FT = {"XLM-R": (1.44, 0.9102, 1.82, 0.8883), "DziriBERT": (1.53, 0.8879, 1.34, 0.8846),
      "MARBERT": (2.46, 0.8771, 1.19, 0.8957), "MARBERTv2": (2.46, 0.8800, 1.19, 0.8912),
      "CAMeLBERT-DA": (3.28, 0.8559, 1.40, 0.8889)}
fig, axs = plt.subplots(1, 2, figsize=(fs.FULL, 62 * fs.MM), sharey=True)
off = {"MARBERT": (6, -9), "MARBERTv2": (6, 4), "XLM-R": (6, 2), "DziriBERT": (6, -8), "CAMeLBERT-DA": (-6, 5)}
offb = {"MARBERT": (6, 3), "MARBERTv2": (-6, -3), "XLM-R": (-4, -11), "DziriBERT": (6, -8), "CAMeLBERT-DA": (6, 5)}
for k, (ax, lab, hy, oo) in enumerate(zip(axs, ["Latin-script posts", "Arabic-script posts"], [0.8941, 0.8624], [off, offb])):
    ax.axhline(hy, ls="--", lw=0.75, color=fs.OI["orange"])
    ax.text(ax.get_xlim()[0] if False else (1.15 if k == 0 else 1.15), hy + 0.0012, "word+char TF-IDF", fontsize=6.5, color="black")
    for n, v in FT.items():
        x, y = (v[0], v[1]) if k == 0 else (v[2], v[3])
        ax.plot(x, y, "D", color=fs.OI["blue"], mec="black", mew=0.4, ms=5)
        dx, dy = oo[n]
        ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                    ha="left" if dx > 0 else "right")
    ax.set_xlabel("Tokenizer fertility (subwords per word)")
    ax.set_title(lab, fontsize=8); ax.grid(axis="y"); ax.set_axisbelow(True)
    panel(ax, "ab"[k])
axs[0].set_xlim(1.1, 3.6); axs[1].set_xlim(0.9, 2.0)
axs[0].set_ylim(0.85, 0.915)
axs[0].set_ylabel("Fine-tuned macro-F1 on subset")
from scipy.stats import spearmanr
r_l = spearmanr([1.44, 1.53, 2.46, 3.28], [0.9102, 0.8879, (0.8771 + 0.8800) / 2, 0.8559]).statistic
r_a = spearmanr([1.82, 1.34, 1.19, 1.40], [0.8883, 0.8846, (0.8957 + 0.8912) / 2, 0.8889]).statistic
axs[0].text(0.97, 0.93, f"Spearman \u03c1 = {r_l:.2f} (4 tokenizers)", transform=axs[0].transAxes, ha="right", fontsize=6.8)
axs[1].text(0.97, 0.04, f"Spearman \u03c1 = {r_a:.2f} (4 tokenizers)", transform=axs[1].transAxes, ha="right", fontsize=6.8)
fs.save(fig, O + "Fig6"); plt.close(fig)

# ---------------------------------------------------------------- Fig 6: source-tag transfer
models = ["wordchar_TFIDF_LinearSVC", "wordchar_TFIDF_LogisticRegression", "char_TFIDF_LogisticRegression",
          "char_TFIDF_LinearSVC", "word_TFIDF_LogisticRegression", "word_TFIDF_MultinomialNB",
          "word_TFIDF_LinearSVC", "word_TFIDF_ComplementNB", "XLMR_frozen_LinearSVC", "MARBERT_frozen_LinearSVC"]
fig, axs = plt.subplots(1, 2, figsize=(fs.FULL, 70 * fs.MM), sharey=True)
for k, (src_, tgt) in enumerate([("CTAB", "TD_Multi"), ("TD_Multi", "CTAB")]):
    ax = axs[k]
    for i, m in enumerate(models[::-1]):
        inm = float(sub[(sub.field == "source_dataset") & (sub.value == tgt) & (sub.model == m)].macro_f1_mean.iloc[0])
        tr = float(trf[(trf.source_train == src_) & (trf.source_test == tgt) & (trf.model == m)].macro_f1_mean.iloc[0])
        c, mk = fs.FAMILY[fam(m)]
        ax.plot([tr, inm], [i, i], color="#A0A0A0", lw=1.2, zorder=0)
        ax.plot(inm, i, "o", mfc="white", mec="black", mew=0.7, ms=5)
        ax.plot(tr, i, mk, color=c, mec="black", mew=0.4, ms=5)
    ax.set_yticks(range(len(models))); ax.set_yticklabels([NAME[m] for m in models[::-1]])
    ax.set_xlim(0.82, 0.895); ax.grid(axis="x"); ax.set_axisbelow(True)
    ax.set_xlabel(f"Macro-F1 on {tgt} posts"); ax.set_title(f"Train {src_} \u2192 test {tgt}", fontsize=8)
    panel(ax, "ab"[k])
h = [Line2D([], [], marker="o", mfc="white", mec="black", ls="", label="Pooled grouped CV, scored on target tag"),
     Line2D([], [], marker="o", color=fs.OI["orange"], mec="black", ls="", label="Cross-tag transfer (lexical)"),
     Line2D([], [], marker="^", color=fs.OI["purple"], mec="black", ls="", label="Cross-tag transfer (frozen encoder)")]
fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.13))
fs.save(fig, O + "Fig7"); plt.close(fig)

# ---------------------------------------------------------------- Fig 7: errors
def cm(y, p):
    c = confusion_matrix(y, p, labels=[0, 1]).astype(float); return c / c.sum(1, keepdims=True)
hybp = {s: lex[(lex.model == "word_char_3_5") & (lex.seed == s)].set_index("row").sort_index().y_pred for s in SEEDS}
xp = {s: ft[(ft.model == "xlmr") & (ft.seed == s)].set_index("row").sort_index().pred for s in SEEDS}
CMS = [("Word+char TF-IDF", np.mean([cm(gold, hybp[s]) for s in SEEDS], 0)),
       ("XLM-R fine-tuned", np.mean([cm(gold, xp[s]) for s in SEEDS], 0)),
       ("Llama 3.2 3B, 8-shot\u2020", cm(llm.gold, llm.pred))]
fig = plt.figure(figsize=(fs.FULL, 60 * fs.MM))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.5], wspace=0.55)
for k, (n, c) in enumerate(CMS):
    ax = fig.add_subplot(gs[0, k])
    ax.imshow(c, cmap="Greys", vmin=0, vmax=1.25)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{c[i, j]:.1%}", ha="center", va="center", fontsize=7.5,
                    color="white" if c[i, j] > 0.6 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["0", "1"]); ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "1"] if k == 0 else ["", ""])
    ax.set_xlabel("Predicted"); ax.set_title(n, fontsize=7.5)
    if k == 0: ax.set_ylabel("Gold label")
    for s in ax.spines.values(): s.set_visible(True)
    if k == 0: panel(ax, "a", x=-0.25)
ax = fig.add_subplot(gs[0, 3])
bw, oh, ox = [], [], []
for s in SEEDS:
    eh = hybp[s] != gold; ex = xp[s] != gold
    bw.append((eh & ex).sum()); oh.append((eh & ~ex).sum()); ox.append((~eh & ex).sum())
x = np.arange(3)
ax.bar(x, bw, color="#404040", edgecolor="black", lw=0.5, label="Both wrong")
ax.bar(x, oh, bottom=bw, color=fs.OI["orange"], hatch="////", edgecolor="black", lw=0.5, label="Only TF-IDF wrong")
ax.bar(x, ox, bottom=np.array(bw) + np.array(oh), color=fs.OI["blue"], edgecolor="black", lw=0.5, label="Only XLM-R wrong")
ax.set_xticks(x); ax.set_xticklabels([f"Seed {s}" for s in SEEDS]); ax.set_ylabel("Misclassified posts")
ax.set_ylim(0, 2400); ax.legend(loc="upper center", ncol=1, fontsize=6.5, bbox_to_anchor=(0.5, 1.02))
panel(ax, "b", x=-0.2)
fs.save(fig, O + "Fig8"); plt.close(fig)

# ================================================================ ESM figures
# ESM Fig 1: fixed-range ablation
order = ["word_char_3_5", "char_3_5", "char_3_6", "char_2_4", "word_only"]
lab = {"word_char_3_5": "Word 1\u20132 + char 3\u20135", "char_3_5": "Char 3\u20135", "char_3_6": "Char 3\u20136",
       "char_2_4": "Char 2\u20134", "word_only": "Word 1\u20132"}
fig, axs = plt.subplots(1, 2, figsize=(fs.FULL, 55 * fs.MM), sharey=True)
for i, m in enumerate(order[::-1]):
    axs[0].errorbar(abl.loc[m, "macro_f1_mean"], i, xerr=abl.loc[m, "macro_f1_sd"], fmt="o", color=fs.OI["orange"],
                    mec="black", mew=0.4, capsize=2)
    axs[0].text(abl.loc[m, "macro_f1_mean"] + 0.0012, i + 0.2, f"{abl.loc[m, 'macro_f1_mean']:.4f}", fontsize=6.5)
    axs[1].plot(abl.loc[m, "label0_f1_mean"], i, "o", color=fs.OI["sky"], mec="black", mew=0.4)
    axs[1].plot(abl.loc[m, "label1_f1_mean"], i, "s", color=fs.OI["vermillion"], mec="black", mew=0.4)
axs[0].set_yticks(range(5)); axs[0].set_yticklabels([lab[m] for m in order[::-1]])
axs[0].set_xlabel("Macro-F1 (mean \u00b1 SD, 3 seeds)"); axs[1].set_xlabel("Class F1 (mean, 3 seeds)")
axs[1].legend(handles=[Line2D([], [], marker="o", color=fs.OI["sky"], mec="black", ls="", label="Label 0"),
                       Line2D([], [], marker="s", color=fs.OI["vermillion"], mec="black", ls="", label="Label 1")])
for k, ax in enumerate(axs): ax.grid(axis="x"); ax.set_axisbelow(True); panel(ax, "ab"[k])
fs.save(fig, O + "ESM_Fig1"); plt.close(fig)

# ESM Fig 2: class-specific F1 for all systems
rows = []
for m in main.index:
    if m == "majority": continue
    rows.append((NAME[m], main.loc[m, "label0_f1_mean"], main.loc[m, "label1_f1_mean"]))
for m in ftsum:
    g = ft[ft.model == m]
    f0 = np.mean([f1_score(gold.loc[x.row], x.pred, pos_label=0) for _, x in g.groupby("seed")])
    f1_ = np.mean([f1_score(gold.loc[x.row], x.pred, pos_label=1) for _, x in g.groupby("seed")])
    rows.append((NAME[m] + " fine-tuned", f0, f1_))
d = pd.DataFrame(rows, columns=["n", "f0", "f1"]).sort_values("f1")
fig, ax = plt.subplots(figsize=(fs.FULL, 95 * fs.MM))
for i, r in enumerate(d.itertuples()):
    ax.plot([r.f1, r.f0], [i, i], color="#A0A0A0", lw=1, zorder=0)
    ax.plot(r.f0, i, "o", color=fs.OI["sky"], mec="black", mew=0.4)
    ax.plot(r.f1, i, "s", color=fs.OI["vermillion"], mec="black", mew=0.4)
ax.set_yticks(range(len(d))); ax.set_yticklabels(d.n); ax.set_xlabel("Class F1 (mean over three seeds)")
ax.grid(axis="x"); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], marker="o", color=fs.OI["sky"], mec="black", ls="", label="Label 0 (reliable / non-complaint)"),
                   Line2D([], [], marker="s", color=fs.OI["vermillion"], mec="black", ls="", label="Label 1 (negative claim)")],
          loc="lower right")
fs.save(fig, O + "ESM_Fig2"); plt.close(fig)

# ESM Fig 3: topic subgroups (strata with >= 100 posts per class)
topics = ["technology", "service", "commerce", "transport", "other"]
mods = ["wordchar_TFIDF_LinearSVC", "char_TFIDF_LinearSVC", "BiLSTM_random_embeddings", "TextCNN_random_embeddings",
        "XLMR_frozen_LinearSVC", "MARBERT_frozen_LinearSVC"]
T = np.array([[float(sub[(sub.field == "topic") & (sub.value == t) & (sub.model == m)].macro_f1_mean.iloc[0]) for m in mods] for t in topics])
N = [int(sub[(sub.field == "topic") & (sub.value == t)].n.iloc[0]) for t in topics]
fig, ax = plt.subplots(figsize=(fs.FULL, 55 * fs.MM))
im = ax.imshow(T, cmap="Greys", vmin=0.7, vmax=0.95, aspect="auto")
for i in range(T.shape[0]):
    for j in range(T.shape[1]):
        ax.text(j, i, f"{T[i, j]:.3f}", ha="center", va="center", fontsize=7, color="white" if T[i, j] > 0.86 else "black")
ax.set_xticks(range(len(mods))); ax.set_xticklabels([NAME[m] for m in mods], rotation=20, ha="right")
ax.set_yticks(range(len(topics))); ax.set_yticklabels([f"{t} (n = {n:,})" for t, n in zip(topics, N)])
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Macro-F1", fontsize=7)
fs.save(fig, O + "ESM_Fig3"); plt.close(fig)
print("figures written to", O)
