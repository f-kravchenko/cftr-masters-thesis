# Рисунок «лестница переноса» к итоговой оценке качества модели: Spearman с экспериментом
# по уровням переноса с 95% доверительными интервалами. Читает готовые результаты
# (results/final_assessment.csv, metrics_lodo_chem.csv, real_data_checks.csv).
# Выход: results/pres/fig_transfer_ladder.png (для документов),
#        results/pres/fig_transfer_ladder_slide.png (для слайда, тот же масштаб, что на слайде),
#        results/pres/fig_transfer_ladder_report.png (для отчёта по НИР)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

g = pd.read_csv("results/final_assessment.csv").set_index("level")
zc = pd.read_csv("results/metrics_lodo_chem.csv").spearman          # новый препарат без измерений
pat = pd.read_csv("results/real_data_checks.csv")
pat = pat[pat.comparison.str.contains("лучший из 8")].spearman.iloc[0]
BLUE, TEAL, RED, ORANGE = "#2f6fd0", "#1f9e8a", "#c0392b", "#e67e22"
L = [("Случайное деление\n(вариант мог быть в обучении)", "random5", BLUE),
     ("Новые гены", "genegroup5", BLUE),
     ("Ген CFTR целиком\nвне обучения (76)", "cftr_holdout_hgb", BLUE),
     ("Другой эксперимент\n(13 вариантов)", "external_mangkalaphiban", TEAL),
     ("Новый препарат:\n300 измерений", "lodo_fewshot", TEAL),
     ("Новый препарат:\nбез измерений", None, RED),
     ("Ответ органоидов\nи пациентов", "organoids_destoop", RED)]

def draw(fs_labels, fs_ticks, fs_leg, name, figsize, dpi, dec=",", legend_top=False):
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ys = np.arange(len(L))[::-1]
    for y, (label, key, col) in zip(ys, L):
        if key is None:
            v, lo, hi = zc.mean(), zc.min(), zc.max()
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="o", color=col, ms=5.5, capsize=3, lw=1.5)
        else:
            r = g.loc[key]
            if np.isfinite(r.lo):
                ax.errorbar(r.spearman, y, xerr=[[r.spearman - r.lo], [r.hi - r.spearman]], fmt="o",
                            color=col, ms=5.5, capsize=3, lw=1.5)
            else:
                ax.plot(r.spearman, y, "o", color=col, ms=5.5)
        if key == "organoids_destoop":
            ax.plot(pat, y, "s", color=col, ms=5)
    # предел режима — тонкой чёрной линией чуть выше строки, чтобы не сливаться с цветным интервалом
    for key, y in [("external_ceiling", ys[3]), ("lodo_ceiling", ys[4])]:
        r = g.loc[key]
        ax.errorbar(r.spearman, y + 0.19, xerr=[[r.spearman - r.lo], [r.hi - r.spearman]], fmt="D", color="black",
                    mfc="white", mec="black", ms=5, capsize=2, lw=0.9, zorder=5)
    ax.axvline(0.881, color=ORANGE, ls="--", lw=1.2)
    ax.axvline(0.55, color="#888888", ls=":", lw=1)
    ax.text(0.881 + 0.015, len(L) - 0.62, f"предел\nточности 0{dec}88", color=ORANGE, fontsize=fs_ticks,
            ha="left", va="top", linespacing=1.05)
    ax.text(0.55 - 0.015, len(L) - 2.45, f"порог\n0{dec}55", color="#666666", fontsize=fs_ticks, ha="right",   # слева от линии:
            va="top", linespacing=1.05)                                                                   # там нет точек
    ax.set_yticks(ys, [l[0] for l in L], fontsize=fs_labels)
    ax.set_xlim(-0.5, 1.08)
    ax.set_ylim(-0.75, len(L) - 0.35)
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="x", labelsize=fs_ticks, length=2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", dec)))
    ax.set_xlabel("Spearman ρ с экспериментом (95% доверительный интервал)", fontsize=fs_ticks)
    ax.grid(axis="x", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label="репортёрная система Toledano"),
               Line2D([], [], marker="o", ls="", color=TEAL, ms=5, label="новый препарат / другой эксперимент"),
               Line2D([], [], marker="D", mfc="none", mec="black", ms=5, ls="", label="достижимый предел точности"),
               Line2D([], [], marker="o", ls="", color=RED, ms=5, label="органоиды (7 вариантов)"),
               Line2D([], [], marker="s", ls="", color=RED, ms=5, label="пациенты (10 вариантов)")]
    if legend_top:      # легенда над графиком: в узком рисунке для отчёта она не помещается внутри
        ax.set_xlim(-0.5, 1.34)          # справа больше места: подпись «предел точности» не обрезается
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.995), bbox_transform=fig.transFigure, ncol=2,
                  fontsize=fs_leg, frameon=False, handletextpad=0.3, borderaxespad=0.0, columnspacing=1.2, labelspacing=0.3)
        plt.tight_layout(rect=(0, 0, 1, 0.925))
    else:
        ax.legend(handles=handles, loc="upper left", fontsize=fs_leg, frameon=False, handletextpad=0.3, borderaxespad=0.2)
        plt.tight_layout()
    plt.savefig(name)
    plt.close()

draw(9.5, 9, 8.5, "results/pres/fig_transfer_ladder.png", (7.6, 5.0), 200)
draw(6.6, 6.3, 6.2, "results/pres/fig_transfer_ladder_slide.png", (4.97, 3.49), 300, dec=".")  # точка — как на слайдах
draw(7.4, 7.0, 6.6, "results/pres/fig_transfer_ladder_report.png", (5.0, 3.9), 300, legend_top=True)   # для отчёта по НИР
print("-> results/pres/fig_transfer_ladder.png, results/pres/fig_transfer_ladder_slide.png")
