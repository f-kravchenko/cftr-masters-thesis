# Многокомпонентная модель результата readthrough-терапии, версия 0
# (по замечанию к промежуточной презентации НИР-3).
# Выход функционального белка для варианта v и препарата d разлагается на три сомножителя:
#     Y(v, d)  ~  mu(v) * r(v, d) * phi(v)
#   mu  — сохранность мРНК со стоп-кодоном (распад NMD): правило «стоп-кодон дальше 55 нт
#         от последнего стыка экзонов» по аннотации NM_000492.4 (27 экзонов);
#   r   — продолжение синтеза (readthrough): предсказания каталога по 8 препаратам
#         (results/catalog_cftr_readthrough.csv; модель обучена без CFTR);
#   phi — функциональность белка: сумма pi(a) * F(позиция, a) по около-когнатным аминокислотам;
#         pi — измеренные доли вставок (масс-спектрометрия), F — измеренная функция продукта
#         readthrough (доля проводимости WT). Там, где pi или F не измерены, phi не считается.
# Числовое значение mu для NMD-чувствительных вариантов — середина литературного диапазона
# (остаток мРНК 20–50 %, Sanderlin 2022), не подгонялось.
# Проверка на реальных данных: Pranke 2018 (15 PTC CFTR: readthrough, мРНК, функция
# перекодированного канала, ответ пациентов), данные data/external_pranke2018.tsv.
# Выход: results/composite_cftr_v0.csv, results/composite_cftr_v0.md
import re
import numpy as np, pandas as pd
from scipy.stats import spearmanr

GB = "data/cftr_NM_000492.4.gb"
CAT = "results/catalog_cftr_readthrough.csv"
PRANKE = "data/external_pranke2018.tsv"
DRUGS = ["G418", "Gentamicin", "CC90009", "Clitocine", "DAP", "SJ6986", "SRI", "FUr"]
NMD_DIST, MU_ESCAPE, MU_SENSITIVE = 55, 1.0, 0.35

# ---------- аннотация транскрипта ----------
gb = open(GB).read()
exons = [(int(a), int(b)) for a, b in re.findall(r"^\s+exon\s+(\d+)\.\.(\d+)", gb, re.M)]   # 1-based, вкл.
cds0, cds1 = map(int, re.search(r"^\s+CDS\s+(\d+)\.\.(\d+)", gb, re.M).groups())
assert len(exons) == 27 and (cds0, cds1) == (71, 4513)
last_ejc = exons[-1][0] - 1                      # нуклеотидов до последнего стыка (0-based)
exon_of = np.repeat([f"exon {i + 1}" for i in range(27)], [b - a + 1 for a, b in exons])

def nmd(cds_pos):
    """cds_pos — 1-based позиция замены в CDS. Возвращает (экзон, дистанция, чувствителен ли)."""
    phase = (cds_pos - 1) % 3                      # позиция замены внутри кодона: 0, 1 или 2
    last_nt = cds0 - 2 + cds_pos + (2 - phase)     # последний нуклеотид стоп-кодона, 0-based в транскрипте
    dist = last_ejc - last_nt                      # >0: стоп-кодон выше последнего стыка
    return exon_of[last_nt], dist, dist > NMD_DIST

# ---------- компонента функции белка ----------
CODON = {"TGA": "uga", "TAA": "uaa", "TAG": "uag"}
INSERT = {"uga": {"W", "C", "R", "L"}, "uaa": {"Q", "Y", "K"}, "uag": {"Q", "Y", "K"}}
# измеренные спектры вставок (G418, если не указано)
PI = {
    "G542X": {"C": 0.675, "R": 0.225, "W": 0.10},        # Premchandar 2024
    "G550X": {"W": 1.0},                                 # Chen 2023 (ELX-02 и G418)
    "R553X": {"R": 0.42, "C": 0.29, "W": 0.29},          # Thrasher 2026, Table 1
    "R1162X": {"R": 0.01, "C": 0.56, "W": 0.43},         # Thrasher 2026
    "W1282X": {"L": 0.58, "C": 0.38, "W": 0.04},         # Xue 2017
    "E60X": {"Q": 0.32, "Y": 0.53, "S": 0.15},           # Thrasher 2026
    "Q493X": {"Q": 0.99},                                # Thrasher 2026
    "Y122X": {"K": 0.12, "Q": 0.63, "Y": 0.25},          # Thrasher 2026
    "Y1092X": {"K": 0.16, "Q": 0.57, "Y": 0.27},         # Thrasher 2026
}
WT = {"G550X": "W", "R553X": "R", "R1162X": "R", "W1282X": "W", "Q493X": "Q",
      "Y122X": "Y", "Y1092X": "Y"}                      # восстановление исходной аминокислоты = WT
# F — функция продукта readthrough, доля проводимости WT без модуляторов и с модуляторами
# (elexacaftor/tezacaftor/ivacaftor, ETI; WT с ETI = 3.25 от WT без лечения)
F = {  # variant: {аминокислота: (без модуляторов, с ETI или NaN)}
    "G542X": {"C": (1.0, np.nan), "R": (1.0, np.nan), "W": (0.2, np.nan)},      # Premchandar 2024
    "W1282X": {"L": (1.0, np.nan), "C": (0.36, np.nan), "W": (1.0, np.nan)},    # Xue 2017
    "G550X": {"W": (1.0, np.nan)},                                            # Chen 2023: «суперфункциональный»
    "E60X": {"Q": (0.50, 7.00), "S": (0.02, 1.57), "Y": (0.01, 0.42)},         # Thrasher 2026, Table 2
    "Y122X": {"Q": (0.11, 0.54), "K": (0.55, 4.37), "Y": (1.0, 3.25)},
    "R553X": {"C": (0.61, 2.05), "W": (0.08, 0.83), "R": (1.0, 3.25)},
    "Y1092X": {"Q": (0.31, 4.23), "K": (0.02, 1.86), "Y": (1.0, 3.25)},
    "R1162X": {"C": (0.32, 1.77), "W": (0.33, 2.60), "R": (1.0, 3.25)},
    "Q493X": {"Q": (1.0, 3.25)},
}

def phi(protein, stop):
    pi = PI.get(protein)
    if pi is None:
        return np.nan, np.nan, ", ".join(sorted(INSERT[stop])), "спектр вставок не измерен"
    f = F.get(protein, {})
    if not set(pi) <= set(f):
        return np.nan, np.nan, ", ".join(sorted(pi)), "функция продукта не измерена"
    unt = sum(pi[a] * f[a][0] for a in pi)
    mod = (sum(pi[a] * f[a][1] for a in pi) if all(np.isfinite(f[a][1]) for a in pi) else np.nan)
    spec = ", ".join(f"{a} {100 * p:.0f} %" for a, p in sorted(pi.items(), key=lambda kv: -kv[1]))
    return unt, mod, spec, "измерено"

# ---------- сборка по каталогу ----------
cat = pd.read_csv(CAT)
rows = []
for _, r in cat.iterrows():
    cds_pos = int(re.match(r"c\.(\d+)", r.cds_change).group(1))
    exon, dist, sens = nmd(cds_pos)
    stop = CODON[r.context[3:6].upper()]
    ph, phm, spec, status = phi(r.protein, stop)
    mu = MU_SENSITIVE if sens else MU_ESCAPE
    rows.append(dict(protein=r.protein, cds_change=r.cds_change, stop=stop.upper(), exon=exon,
                     dist_to_last_ejc=dist, nmd_rule="чувствителен" if sens else "избегает NMD",
                     mu=mu, insertions=spec, phi_status=status, phi=ph, phi_with_modulators=phm,
                     RT_best=r.RT_best, best_drug=r.best_drug,
                     composite_best=mu * r.RT_best * ph, **{f"RT_{d}": r[f"RT_{d}"] for d in DRUGS}))
out = pd.DataFrame(rows)
one = out.drop_duplicates("protein").set_index("protein")

# самопроверка NMD-признака против model_table_nmd.parquet: там дистанция считается от
# замещённого нуклеотида (его позицию даёт Toledano), здесь — от последнего нуклеотида
# стоп-кодона; расхождение должно быть равно 1, 0 или −1 в зависимости от позиции замены
tab = pd.read_parquet("data/model_table_nmd.parquet")
cf = tab[tab.GENEINFO == "CFTR"].drop_duplicates("mutation_identifier_short").set_index(
    "mutation_identifier_short")
nt = pd.to_numeric(cf.nt_CDS_pos)
theirs = pd.to_numeric(cf.dist_last_ejc)
mine = last_ejc - (cds0 - 2 + nt + (2 - (nt - 1) % 3))
assert ((theirs - mine) == (1 - (nt - 1) % 3)).all()
out.to_csv("results/composite_cftr_v0.csv", index=False)

# ---------- проверка на реальных данных ----------
# 1) NMD-правило против опубликованных уровней мРНК (все четыре варианта — NMD-мишени)
nmd_real = pd.DataFrame([
    ("Y122X", "чувствителен", "снижен на 50–80 %", "Sanderlin 2022"),
    ("G542X", "чувствителен", "снижен на 50–80 %", "Sanderlin 2022"),
    ("R1162X", "чувствителен", "снижен на 50–80 %", "Sanderlin 2022"),
    ("W1282X", "чувствителен", "62–68 % от аллеля F508del; 14–24 % у двух пациентов", "Linde 2007"),
], columns=["variant", "rule", "measured_mrna", "source"])
nmd_real["rule"] = nmd_real.variant.map(one.nmd_rule)
nmd_ok = int(nmd_real.rule.eq("чувствителен").sum())

# 2) компонента readthrough против независимой оценки Pranke 2018 (порядковая, n = 15)
L = {"Low": 1, "Moderate": 2, "High": 3}
pk = pd.read_csv(PRANKE, sep="\t")
for c in ["rt_gentamicin", "target_mrna", "recoded_function", "overall_response"]:
    pk[c] = pk[c].map(L)
pk["pred_G418"] = pk.variant.map(one["RT_G418"])
pk["pred_Gentamicin"] = pk.variant.map(one["RT_Gentamicin"])
pk["pred_best"] = pk.variant.map(one.RT_best)
pk["phi"] = pk.variant.map(one.phi)
pk["composite"] = pk.pred_best * pk.phi
pk["resp_rate"] = pk.responders / pk.patients
chk = []
for c in ["pred_G418", "pred_Gentamicin", "pred_best"]:
    r = spearmanr(pk.rt_gentamicin, pk[c])
    chk.append(dict(comparison=f"readthrough: Pranke (уровень) — наша модель {c}", n=len(pk),
                    spearman=round(r.statistic, 3), p=round(r.pvalue, 3)))
pk.to_csv("results/external_pranke2018_check.csv", index=False)

# 3) ответ пациентов (10 вариантов, 122 пациента): три сомножителя против одного readthrough
resp = pk.dropna(subset=["resp_rate"])
for name, col in [("Pranke: три сомножителя (общая оценка)", "overall_response"),
                  ("Pranke: только readthrough", "rt_gentamicin"),
                  ("Pranke: только мРНК", "target_mrna"),
                  ("Pranke: только функция канала", "recoded_function"),
                  ("наша модель: лучший из 8 препаратов", "pred_best"),
                  ("наша модель: гентамицин", "pred_Gentamicin"),
                  ("наша модель: readthrough × функция (где φ измерена)", "composite")]:
    m = resp.dropna(subset=[col])
    r = spearmanr(m.resp_rate, m[col])
    chk.append(dict(comparison=f"ответ пациентов — {name}", n=len(m),
                    spearman=round(r.statistic, 3), p=round(r.pvalue, 3)))
chk = pd.DataFrame(chk)
chk.to_csv("results/real_data_checks.csv", index=False)

# ---------- отчёт ----------
known = one[one.phi_status == "измерено"].sort_values("phi")
with open("results/composite_cftr_v0.md", "w") as f:
    f.write("# Многокомпонентная модель (версия 0): сохранность мРНК × readthrough × функция белка\n\n")
    f.write("Y ~ mu × r × phi. mu — правило 55 нт по NM_000492.4 (1.0 или 0.35); r — каталог "
            "(репортёрный readthrough, модель без CFTR); phi — измеренные доли вставок × измеренная "
            "функция продукта. Где спектр вставок или функция не измерены, phi не считается.\n\n")
    f.write(f"- Вариантов: {len(one)}. По правилу NMD чувствительны "
            f"{int(one.dist_to_last_ejc.gt(NMD_DIST).sum())}, избегают распада "
            f"{int(one.dist_to_last_ejc.le(NMD_DIST).sum())}.\n")
    f.write(f"- Спектр вставок измерен для {int(one.index.isin(PI).sum())} вариантов, функция продукта — "
            f"для {len(known)} (phi от {known.phi.min():.2f} до {known.phi.max():.2f}).\n\n")
    f.write("## Компонента функции белка: phi = сумма(доля вставки × функция продукта)\n\n")
    f.write(known[["stop", "insertions", "phi", "phi_with_modulators"]].to_string() + "\n\n")
    f.write("## Проверка на реальных данных\n\n")
    f.write(f"### NMD-правило против опубликованных уровней мРНК: совпало {nmd_ok} из {len(nmd_real)}\n\n")
    f.write(nmd_real.to_string(index=False) + "\n\n")
    f.write("### Независимые измерения и ответ пациентов (Pranke 2018, 15 PTC CFTR)\n\n")
    f.write(chk.to_string(index=False) + "\n\n")
    f.write("Ответ пациентов — доля ответивших на гентамицин или аталурен (по публикациям, собранным "
            "Pranke 2018); «наша модель» — предсказание без CFTR в обучении. Порога у проверки нет: "
            "n = 10–15, вывод качественный.\n")
print(f"вариантов {len(one)}; NMD-чувствительны {int(one.dist_to_last_ejc.gt(NMD_DIST).sum())}; "
      f"phi измерено для {len(known)}: от {known.phi.min():.2f} до {known.phi.max():.2f}")
print(known[["stop", "insertions", "phi", "phi_with_modulators"]].round(2).to_string())
print(chk.to_string(index=False))
print("-> results/composite_cftr_v0.{csv,md}, results/real_data_checks.csv, results/external_pranke2018_check.csv")
