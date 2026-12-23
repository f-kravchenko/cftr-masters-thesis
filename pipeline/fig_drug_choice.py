# Рисунок к отчёту по НИР: выбор лучшего препарата — модель против простых правил
# (две панели друг под другом — для узкой колонки отчёта).
# Читает results/final_assessment_topdrug.csv (pipeline/final_assessment.py).
# Выход: results/pres/fig_drug_choice.png
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = pd.read_csv("results/final_assessment_topdrug.csv").set_index("level")
BLUE, GREY, INK = "#2f6fd0", "#a3abb4", "#222222"
GROUPS = [("Новые гены\n(5 359 вариантов)", "genegroup5"), ("Ген CFTR целиком\n(76 вариантов)", "cftr_holdout_hgb")]
PANELS = [  # столбец модели, границы ДИ, столбец правила, столбец p, заголовок, подпись правила
    ("top1", "top1_lo", "top1_hi", "always_dap_top1", "fisher_p",
     "а) Лучший препарат на первом месте", "правило «всегда DAP»"),
    ("top2", "top2_lo", "top2_hi", "best_pair_top2", "best_pair_p",
     "б) Лучший препарат среди двух первых", "правило «два самых частых»")]
f = lambda v: f"{v:.1f}".replace(".", ",")                       # доля, %
fp = lambda v: "p < 0,001" if v < 0.001 else f"p = {v:.2f}".replace(".", ",")   # уровень значимости

fig, axes = plt.subplots(2, 1, figsize=(4.9, 4.7), dpi=300)
for ax, (k, lo, hi, rule, pcol, title, rule_label) in zip(axes, PANELS):
    x = [-0.19, 0.81]
    m = [t.loc[g, k] * 100 for _, g in GROUPS]
    err = [[(t.loc[g, k] - t.loc[g, lo]) * 100 for _, g in GROUPS],
           [(t.loc[g, hi] - t.loc[g, k]) * 100 for _, g in GROUPS]]
    r = [t.loc[g, rule] * 100 for _, g in GROUPS]
    ax.bar(x, m, 0.36, color=BLUE, label="модель (95 % доверительный интервал)")
    ax.errorbar(x, m, yerr=err, fmt="none", ecolor=INK, capsize=2.5, lw=1)
    ax.bar([v + 0.4 for v in x], r, 0.36, color=GREY, label=rule_label)
    for xi, v, hi_ in zip(x, m, err[1]):                         # подпись над верхней границей интервала
        ax.text(xi, v + hi_ + 1.5, f(v), ha="center", va="bottom", fontsize=7, color=BLUE)
    for xi, v in zip(x, r):
        ax.text(xi + 0.4, v + 1.2, f(v), ha="center", va="bottom", fontsize=7, color="#555555")
    for xi, g in zip(x, [g for _, g in GROUPS]):
        p = t.loc[g, pcol]
        ax.text(xi + 0.2, 100, fp(p), ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks([v + 0.1 for v in x], [name.replace("\n", " ") for name, _ in GROUPS], fontsize=7)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=7.5, length=2)
    ax.set_title(title, fontsize=8, pad=4)
    ax.set_ylabel("доля вариантов, %", fontsize=7.5)
    ax.grid(axis="y", color="#e3e3e3", lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6.4, frameon=False, loc="upper left", handlelength=1.2, borderaxespad=0.2, labelspacing=0.3)
plt.tight_layout(h_pad=1.2)
plt.savefig("results/pres/fig_drug_choice.png")
print("-> results/pres/fig_drug_choice.png")
