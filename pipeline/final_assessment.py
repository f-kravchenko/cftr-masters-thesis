# Итоговая оценка качества модели (по замечанию к промежуточной презентации НИР-3).
# Переносимость по уровням — случайный сплит → невидимые гены → ген CFTR целиком →
# другая система измерения → новый препарат → эндогенный ответ органоидов, —
# для каждого уровня Spearman с 95% доверительным интервалом (бутстрэп по вариантам),
# выбор лучшего препарата против правила «всегда DAP», шумовой потолок.
# Модели и сплиты те же, что в run_experiments.py, run_stage2.py,
# audit_fixes.py (блоки D–E) и external_mangkalaphiban.py.
# Выход: results/final_assessment.csv, results/final_assessment.md,
#        results/final_assessment_topdrug.csv (рисунок — pipeline/fig_transfer_ladder.py)
# Запуск с --recompute пересчитывает все предсказания (около 30 минут); без флага
# берётся кэш results/cache/preds_final_assessment.parquet.
import sys, os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr, fisher_exact, binomtest
from sklearn.model_selection import KFold, GroupKFold, GridSearchCV
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor

SEED, B = 0, 2000
rng = np.random.default_rng(SEED)
CACHE = "results/cache/preds_final_assessment.parquet"
TAB = pd.read_parquet("data/model_table.parquet").dropna(subset=["RT"]).copy()
TAB["GENEINFO"] = TAB.GENEINFO.astype(str).replace("None", "NO_GENE")
TAB["y"] = np.log10(TAB["RT"])
DRUGS = sorted([t for t in TAB.treatment.unique() if t != "Untreated"])

CATS = ["stop_type", "up_123nt", "down_123nt", "up_codon_2", "up_aa"]
NUMS = ["aa_gene_position", "nt_CDS_pos", "GC%", "deltaG_OA", "deltaG_mFold",
        "tAI_up_1aa", "CAI_up_1aa", "dist_to_downstreamstop"]
ENET_FEATS = ["stop_type", "up_123nt", "down_123nt"]

def prep(s):
    X = s[CATS + NUMS].copy()
    for c in NUMS:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in CATS:
        X[c] = X[c].astype(str).fillna("NA").astype("category")
    return X

def hgb(tr, te):
    """Бустинг по одному препарату (как в run_experiments.py)."""
    Xtr, Xte = prep(tr), prep(te)
    for c in CATS:
        Xte[c] = pd.Categorical(Xte[c], categories=Xtr[c].cat.categories)
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                      categorical_features="from_dtype", random_state=SEED)
    m.fit(Xtr, tr.y)
    return m.predict(Xte)

def enet_tuned(tr, te):
    pipe = make_pipeline(
        ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), ENET_FEATS)]),
        ElasticNet(max_iter=20000, random_state=SEED))
    gs = GridSearchCV(pipe,
        {"elasticnet__alpha": np.logspace(-4, 1, 12), "elasticnet__l1_ratio": [0.1, 0.5, 0.9]},
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(tr[ENET_FEATS], tr.y)
    return gs.best_estimator_.predict(te[ENET_FEATS])

# ---------- предсказания на всех уровнях ----------
if "--recompute" in sys.argv or not os.path.exists(CACHE):
    PRED = []
    def store(level, drug, te, pred):
        PRED.append(pd.DataFrame(dict(level=level, drug=drug, variant=te.mutation_identifier.values,
                                      y=te.y.values, pred=pred)))
    for model in ["hgb", "enet_tuned"]:                   # ген CFTR целиком вне обучения
        for drug in DRUGS:
            tr = TAB[(TAB.treatment == drug) & (TAB.GENEINFO != "CFTR")]
            te = TAB[(TAB.treatment == drug) & (TAB.GENEINFO == "CFTR")]
            store(f"cftr_holdout_{model}", drug, te, (hgb if model == "hgb" else enet_tuned)(tr, te))
    print("CFTR посчитан", flush=True)
    for split in ["random5", "genegroup5"]:               # вне обучения: варианты или целые гены
        for drug in DRUGS:
            d = TAB[TAB.treatment == drug]
            folds = (GroupKFold(5).split(d, groups=d.GENEINFO) if split == "genegroup5"
                     else KFold(5, shuffle=True, random_state=SEED).split(d))
            for tr_idx, te_idx in folds:
                store(split, drug, d.iloc[te_idx], hgb(d.iloc[tr_idx], d.iloc[te_idx]))
        print(split, "посчитан", flush=True)
    piv = TAB.pivot_table(index="mutation_identifier", columns="treatment", values="y")
    for held in DRUGS:                                    # новый препарат: 300 калибровочных измерений
        others = [c for c in DRUGS if c != held]
        cand = piv.dropna(subset=[held])
        calib_ids = cand.sample(min(300, len(cand)), random_state=0).index
        C = piv.loc[calib_ids].corr(method="spearman")
        te = TAB[(TAB.treatment == held) & ~TAB.mutation_identifier.isin(calib_ids)]
        tr = TAB[TAB.treatment.isin(others) & ~TAB.mutation_identifier.isin(te.mutation_identifier)]
        Xtr, Xte = prep(tr), prep(te)
        for h in others:
            Xtr[f"prof_{h}"] = tr.treatment.map(C[h]).values
            Xte[f"prof_{h}"] = C.loc[held, h]
        for c in CATS:
            Xte[c] = pd.Categorical(Xte[c], categories=Xtr[c].cat.categories)
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                          categorical_features="from_dtype", random_state=SEED)
        m.fit(Xtr, tr.y)
        store("lodo_fewshot", held, te, m.predict(Xte))
        vm = piv.loc[te.mutation_identifier, others].mean(axis=1).values   # потолок режима
        ok = ~np.isnan(vm)
        store("lodo_ceiling", held, te[ok], vm[ok])
    print("LODO посчитан", flush=True)
    PRED = pd.concat(PRED, ignore_index=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    PRED.to_parquet(CACHE)
else:
    PRED = pd.read_parquet(CACHE)
print("предсказания:", PRED.level.value_counts().to_dict(), flush=True)

# ---------- статистика ----------
def per_drug_rho(df):
    return np.array([spearmanr(g.y, g.pred).statistic
                     for _, g in df.groupby("drug") if len(g) >= 3 and g.pred.nunique() > 1])

def boot(df, B=B):
    """95% ДИ среднего по препаратам Spearman: бутстрэп по вариантам (одна и та же
    выборка вариантов для всех препаратов)."""
    df = df.reset_index(drop=True)
    n = df.variant.nunique()
    vids, uniq = pd.factorize(df.variant)
    parts = [(pos, vids[pos]) for _, pos in df.groupby("drug").indices.items()]
    out = np.empty(B)
    for b in range(B):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n)
        rs = []
        for pos, v in parts:
            rep = cnt[v]
            if rep.sum() >= 3:
                ii = np.repeat(pos, rep)
                y, p = df.y.values[ii], df.pred.values[ii]
                if np.unique(p).size > 1:
                    rs.append(spearmanr(y, p).statistic)
        out[b] = np.mean(rs) if rs else np.nan
    return np.nanpercentile(out, [2.5, 97.5])

rows = []
def add(level, df, note="", n=None):
    rhos = per_drug_rho(df)
    lo, hi = boot(df)
    rows.append(dict(level=level, n_variants=int(df.variant.nunique()) if n is None else n,
                     spearman=round(float(rhos.mean()), 3), lo=round(float(lo), 3),
                     hi=round(float(hi), 3), n_drugs=len(rhos),
                     per_drug_min=round(float(rhos.min()), 3),
                     per_drug_max=round(float(rhos.max()), 3), note=note))
    print(f"{level:28s} rho={rows[-1]['spearman']:.3f} [{lo:.3f}, {hi:.3f}]  n={rows[-1]['n_variants']}", flush=True)

for level in ["random5", "genegroup5", "cftr_holdout_hgb", "cftr_holdout_enet_tuned",
              "lodo_fewshot", "lodo_ceiling"]:
    add(level, PRED[PRED.level == level], "среднее по 7 другим препаратам того же варианта" if level == "lodo_ceiling" else "")
mk = pd.read_csv("results/external_mangkalaphiban.csv", index_col=0)   # другая система измерения
mkd = pd.DataFrame(dict(drug="G418", variant=mk.index, y=mk["fold"], pred=mk["mt_fold"]))
add("external_mangkalaphiban", mkd, "fold-change G418/Untreated, модель без CFTR")
add("external_ceiling", mkd.assign(pred=mk["our_fold"]),
    "согласие двух экспериментов (sort-seq и dual-luciferase)", n=len(mkd))

# ---------- выбор лучшего препарата: против правила «всегда DAP» ----------
def topdrug(df, model, B=B):
    W = df.pivot(index="variant", columns="drug", values="pred")[DRUGS]
    Y = df.pivot(index="variant", columns="drug", values="y").loc[W.index, DRUGS]
    ok = W.notna().all(1) & Y.notna().all(1)
    p, t = W[ok].values, Y[ok].values
    n = len(p)
    best, dap = t.argmax(1), DRUGS.index("DAP")
    sj = DRUGS.index("SJ6986")
    top2 = lambda P, T, ii: (np.argsort(-P[ii], axis=1)[:, :2] == T[ii][:, None]).any(1).mean()
    ba, bb, bt = [], [], []
    for b in range(B):
        ii = rng.integers(0, n, n)
        ba.append((p[ii].argmax(1) == best[ii]).mean())
        bb.append((best[ii] == dap).mean())
        bt.append(top2(p, best, ii))
    ba, bb, bt = map(np.array, (ba, bb, bt))
    hit = p.argmax(1) == best
    pair = np.argsort(-np.bincount(best, minlength=p.shape[1]))[:2]
    hm = (np.argsort(-p, axis=1)[:, :2] == best[:, None]).any(1)   # лучший препарат в двух первых предсказаниях
    hr = np.isin(best, pair)                                        # правило «два самых частых лучших препарата»
    tab = [[int(hit.sum()), int(n - hit.sum())], [int((best == dap).sum()), int(n - (best == dap).sum())]]
    return dict(level=df.level.iloc[0], model=model, n_variants=n,
                top1=round(float(hit.mean()), 3), top1_lo=round(float(np.percentile(ba, 2.5)), 3),
                top1_hi=round(float(np.percentile(ba, 97.5)), 3),
                top2=round(float(top2(p, best, np.arange(n))), 3),
                top2_lo=round(float(np.percentile(bt, 2.5)), 3),
                top2_hi=round(float(np.percentile(bt, 97.5)), 3),
                always_dap_top1=round(float((best == dap).mean()), 3),
                rule_dap_sj_top2=round(float(np.isin(best, [dap, sj]).mean()), 3),   # «DAP или SJ6986»
                # правило «назначать два самых частых лучших препарата»; пара подобрана на тех же данных —
                # сравнение сознательно в пользу правила
                best_pair_top2=round(float(hr.mean()), 3),
                # точный парный тест (Мак-Немар): варианты, где права только модель, против вариантов, где право только правило
                best_pair_p=(lambda k, l: round(float(binomtest(k, k + l, 0.5).pvalue) if k + l else 1.0, 4))(
                    int((hm & ~hr).sum()), int((~hm & hr).sum())),
                diff_lo=round(float(np.percentile(ba - bb, 2.5)), 3),
                diff_hi=round(float(np.percentile(ba - bb, 97.5)), 3),
                fisher_p=round(float(fisher_exact(tab)[1]), 4))

top = pd.DataFrame([topdrug(PRED[PRED.level == lv], m) for lv, m in
                    [("cftr_holdout_hgb", "hgb"), ("cftr_holdout_enet_tuned", "enet_tuned"),
                     ("genegroup5", "hgb"), ("random5", "hgb")]])
print(top.to_string(index=False), flush=True)

# ---------- шумовой потолок: погрешность измерения sd_RT ----------
# «одно измерение»: Spearman(RT, RT + шум) — предел для идеальной модели, которую сравнивают
# с одним измерением; «два измерения»: Spearman(RT + шум, RT + шум) — воспроизводимость.
ceil = {}
for scale in ["raw", "log"]:
    one, two = [], []
    for drug in DRUGS:
        d = TAB[TAB.treatment == drug].dropna(subset=["sd_RT"])
        if scale == "raw":
            a, s = d.RT.values, d.sd_RT.values
        else:
            a, s = d.y.values, d.sd_RT.values / (d.RT.values * np.log(10))
        n1 = rng.normal(0, s, (200, len(d))); n2 = rng.normal(0, s, (200, len(d)))
        one.append(np.mean([spearmanr(a, a + n1[i]).statistic for i in range(200)]))
        two.append(np.mean([spearmanr(a + n1[i], a + n2[i]).statistic for i in range(200)]))
    ceil[scale] = dict(one_measure=float(np.mean(one)), two_measures=float(np.mean(two)),
                       per_drug_one_min=float(min(one)), per_drug_one_max=float(max(one)))
print("шумовой потолок", ceil, flush=True)

# ---------- эндогенный ответ ----------
OR = {"G542X": 4.54, "S466X": 1.11, "Q525X": 1.17, "W1282X": 0.14,
      "G550X": 1.0, "R553X": 1.0, "E585X": 1.0}   # три последних — «без обогащения», OR не опубликован
cf = pd.read_csv("data/cftr_measured.csv", index_col=0)
org = pd.DataFrame({"OR": pd.Series(OR)}).join(cf[DRUGS])
org_rho = spearmanr(org.OR, org[DRUGS].max(1)).statistic
rows.append(dict(level="organoids_destoop", n_variants=len(org), spearman=round(float(org_rho), 3),
                 lo=np.nan, hi=np.nan, n_drugs=1, per_drug_min=np.nan, per_drug_max=np.nan,
                 note="репортёрный RT лучшего из 8 препаратов против OR топ-10% отвечающих; n=7"))
real = pd.read_csv("results/real_data_checks.csv")   # из composite_model.py (Pranke 2018)
pat = real[real.comparison.str.contains("лучший из 8")].spearman.iloc[0]
rows.append(dict(level="patients_pranke2018", n_variants=10, spearman=round(float(pat), 3),
                 lo=np.nan, hi=np.nan, n_drugs=1, per_drug_min=np.nan, per_drug_max=np.nan,
                 note="предсказанный лучший из 8 препаратов против доли ответивших пациентов"))
print("органоиды rho =", round(org_rho, 3), "| пациенты rho =", pat, flush=True)

res = pd.DataFrame(rows)
res.to_csv("results/final_assessment.csv", index=False)
top.to_csv("results/final_assessment_topdrug.csv", index=False)
with open("results/final_assessment.md", "w") as f:
    f.write("# Итоговая оценка качества: переносимость по уровням\n\n")
    f.write("Spearman (среднее по 8 препаратам), 95% ДИ — бутстрэп по вариантам, 2000 повторов. "
            "random5 и genegroup5 — вне-фолденные предсказания, объединённые по фолдам.\n\n")
    f.write(res.to_string(index=False))
    f.write("\n\n## Выбор лучшего препарата (модель hgb, если не указано иное)\n\n")
    f.write("top1 / top2 — доля вариантов, у которых лучший по измерениям препарат стоит в предсказании "
            "на первом месте / в первых двух; always_dap_top1 и rule_dap_sj_top2 — те же доли у простых правил "
            "«всегда DAP», «DAP или SJ6986» и best_pair_top2 — у правила «назначать два самых частых лучших препарата» (пара подобрана на тех же данных, то есть сравнение в пользу правила), best_pair_p — точный парный тест разности top-2 модели с этим правилом; diff_lo, diff_hi — 95% ДИ разности top-1 с правилом «всегда DAP».\n")
    f.write(top.to_string(index=False))
    f.write("\n\nШумовой потолок (погрешность измерения sd_RT): " + str(ceil) + "\n")
    f.write("\nОрганоиды Destoop 2026:\n\n" + org.round(3).to_string() + "\n")
print("\n-> results/final_assessment.{csv,md}")

print("\n-> results/final_assessment.{csv,md}; рисунок — pipeline/fig_transfer_ladder.py")
