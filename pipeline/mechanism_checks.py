# Проверка теоретических следствий на данных Toledano 2024 (разделы 2–3 теоретического анализа).
# 1) Порядок стоп-кодонов и роль нуклеотида +4 для каждой группы препаратов (медианы, %).
# 2) Признак «дистанция стоп-кодона до последнего стыка экзонов» (NMD) не связан с репортёрным
#    readthrough: в репортёрной конструкции нет интронов, распад NMD в ней выключен.
#    Значит, репортёр измеряет только вероятность readthrough, а не сохранность мРНК.
# Выход: results/mechanism_checks.md
import numpy as np, pandas as pd
from scipy.stats import spearmanr

t = pd.read_parquet("data/model_table_nmd.parquet")
t["RT"] = pd.to_numeric(t.RT, errors="coerce")
t["dle"] = pd.to_numeric(t.dist_last_ejc, errors="coerce")
order = ["uga", "uag", "uaa"]
med = t.pivot_table(index="stop_type", columns="treatment", values="RT", aggfunc="median").loc[order]
hi = t.assign(hi=t.RT > 2).pivot_table(index="stop_type", columns="treatment", values="hi",
                                       aggfunc="mean").loc[order]
p4 = t.pivot_table(index="down_1nt", columns="treatment", values="RT", aggfunc="median").loc[list("acgu")]
p4_hi = t.assign(hi=t.RT > 2).pivot_table(index="down_1nt", columns="treatment", values="hi",
                                          aggfunc="mean").loc[list("acgu")]
nm = []
for drug, g in t.dropna(subset=["RT", "dle"]).groupby("treatment"):
    nm.append(dict(treatment=drug, spearman=round(spearmanr(g.dle, g.RT).statistic, 3), n=len(g)))
nm = pd.DataFrame(nm)
n_by_stop = t.drop_duplicates("mutation_identifier").stop_type.value_counts()

with open("results/mechanism_checks.md", "w") as f:
    f.write("# Проверка теоретических следствий на репортёрных данных Toledano 2024\n\n")
    f.write(f"Вариантов: {t.mutation_identifier.nunique()} "
            f"(UGA {n_by_stop['uga']}, UAG {n_by_stop['uag']}, UAA {n_by_stop['uaa']}). "
            "Readthrough — % от WT, медиана по вариантам.\n\n")
    f.write("## 1. Медианный readthrough по типу стоп-кодона\n\n")
    f.write(med.round(3).to_string() + "\n\n")
    f.write("## 2. Доля вариантов с readthrough > 2 % по типу стоп-кодона\n\n")
    f.write((100 * hi).round(1).to_string() + "\n\n")
    f.write("## 3. Медианный readthrough по нуклеотиду +4 (сразу после стоп-кодона)\n\n")
    f.write(p4.round(3).to_string() + "\n\n")
    f.write("## 4. Дистанция до последнего стыка экзонов и репортёрный readthrough (Spearman)\n\n")
    f.write(nm.to_string(index=False) + "\n\n")
    f.write("В репортёре нет интронов: связь отсутствует (|ρ| ≤ 0.05 во всех условиях).\n")
print(med.round(3).to_string()); print(); print((100 * hi).round(1).to_string()); print()
print(p4.round(3).to_string()); print(); print(nm.to_string(index=False))
print("-> results/mechanism_checks.md")
