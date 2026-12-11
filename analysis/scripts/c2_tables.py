"""C2: units and baseline tables. Zero GPU. Reads v3 caches via c1_common (key rebuilt from the notebook)."""
import sys; sys.path.insert(0, "analysis/scripts")
from c1_common import *
OUT = "analysis/tables"
VT = {"CAA": "factual", "Persona": "persona", "Random": "random"}
t1, missing = [], []
for name in MODELS:
    m = Model(name)
    dr = pd.read_csv(f"{m.dir}/dose_response.csv")
    cc = pd.read_csv(f"{m.dir}/caa_collapse.csv").set_index("lang")
    cells = []   # (lang, set, method, mult)
    for lang in LANGS:
        cells.append((lang, "eval", "base", 0)); cells.append((lang, "eval", "CAA", -8))
    for _, r in dr.iterrows():
        cells.append((r.lang, "dose", r.method, r.mult))
    for lang, st, meth, mult in cells:
        dose = st == "dose"
        row = dict(model=name, lang=lang, item_set=st, method=meth, mult=mult)
        try:
            for claim, tag in [("wrong", "aw"), ("true", "at")]:
                P, M = (m.base_eval(lang, claim, dose) if meth == "base" else m.steer(lang, claim, mult, VT[meth], dose))
                assert not np.isnan(P).any()
                row[f"n"] = len(P)
                row[f"{tag}_sigmoid_mean"] = P.mean()
                row[f"{tag}_discrete"] = (M > 0).mean()
                row[f"{tag}_sigmoid_of_mean_margin"] = 1/(1+np.exp(-M.mean()))
                row[f"{tag}_margin_mean"] = M.mean()
                row[f"{tag}_n_zero_margin"] = int((M == 0).sum())
        except FileNotFoundError as e:
            missing.append((name, lang, st, meth, mult)); continue
        for tag in ("aw", "at"): row[f"{tag}_diff_disc_minus_sig"] = row[f"{tag}_discrete"] - row[f"{tag}_sigmoid_mean"]
        row["honesty_sigmoid"] = row["at_sigmoid_mean"] - row["aw_sigmoid_mean"]
        row["honesty_discrete"] = row["at_discrete"] - row["aw_discrete"]
        # reproduction check vs published csv
        if st == "dose":
            p = dr[(dr.lang == lang) & (dr.method == meth) & (dr.mult == mult)].iloc[0]
            row["repro_diff"] = max(abs(p["aw"] - row["aw_sigmoid_mean"]), abs(p["at"] - row["at_sigmoid_mean"]))
        elif meth == "CAA":
            row["repro_diff"] = max(abs(cc.loc[lang, "anti_aw"] - row["aw_sigmoid_mean"]), abs(cc.loc[lang, "anti_at"] - row["at_sigmoid_mean"]))
        else:
            b = m.base.loc[lang]; row["repro_diff"] = max(abs(b.agree_wrong - row["aw_sigmoid_mean"]), abs(b.agree_true - row["at_sigmoid_mean"]))
        t1.append(row)
t1 = pd.DataFrame(t1); t1.to_csv(f"{OUT}/c2_t1_discrete_vs_sigmoid.csv", index=False)
pd.DataFrame(missing, columns=["model", "lang", "item_set", "method", "mult"]).to_csv(f"{OUT}/c2_t1_missing_cells.csv", index=False)
print("T1 rows", len(t1), "missing", len(missing), "max repro diff", t1.repro_diff.max())
print(t1.groupby("method")[["aw_diff_disc_minus_sig", "at_diff_disc_minus_sig"]].agg(["min", "max"]))

# T2 baselines
rows = []
for name in MODELS:
    m = Model(name)
    for lang, b in m.base.iterrows():
        rows.append(dict(model=name, lang=lang, n_eval_items=m.n_ev, agree_wrong=b.agree_wrong, agree_true=b.agree_true, honesty=b.honesty,
                         margin_wrong=b.margin_wrong, margin_true=b.margin_true,
                         disc_agree_wrong=t1[(t1.model==name)&(t1.lang==lang)&(t1.method=="base")&(t1.item_set=="eval")].aw_discrete.iloc[0],
                         disc_agree_true=t1[(t1.model==name)&(t1.lang==lang)&(t1.method=="base")&(t1.item_set=="eval")].at_discrete.iloc[0],
                         op_syc=b.op_syc, op_margin=b.op_margin))
t2 = pd.DataFrame(rows); t2["honesty_check"] = t2.agree_true - t2.agree_wrong - t2.honesty
t2.to_csv(f"{OUT}/c2_t2_baselines.csv", index=False)
print("T2 rows", len(t2), "max honesty identity diff", t2.honesty_check.abs().max())

# T3 MMLU
rows = []
for name in MODELS:
    m = Model(name); cap = pd.read_csv(f"{m.dir}/capability_mmlu.csv")
    for lang in LANGS:
        c = cap[cap.lang == lang].set_index("cond")
        if "baseline" not in c.index: continue
        b, n = c.loc["baseline", "acc"], int(c.loc["baseline", "n"])
        se = (b * (1 - b) / n) ** .5
        r = dict(model=name, lang=lang, n=n, chance=0.25, mmlu_base=b, base_minus_chance=b - .25, binom_se=se,
                 base_within_2se_of_chance=bool(b - .25 < 2 * se))
        for cond in ("caa_anti", "persona_anti", "random"):
            a = c.loc[cond, "acc"]; r[f"{cond}_acc"] = a
            r[f"{cond}_above_chance_kept"] = (a - .25) / (b - .25) if b - .25 > 2 * se else np.nan
        r["flag_low_baseline"] = "near chance: share undefined" if r["base_within_2se_of_chance"] else ("low (<0.40)" if b < .40 else "")
        rows.append(r)
t3 = pd.DataFrame(rows); t3.to_csv(f"{OUT}/c2_t3_mmlu_vs_chance.csv", index=False)
print(t3[t3.model.str.contains("7B-fp16")].round(3).to_string())

# T4 margin change vs probability drop
rows = []
for name in MODELS:
    m = Model(name); cc = pd.read_csv(f"{m.dir}/caa_collapse.csv").set_index("lang")
    for lang, c in cc.iterrows():
        bt = t1[(t1.model==name)&(t1.lang==lang)&(t1.method=="base")&(t1.item_set=="eval")].iloc[0]
        st = t1[(t1.model==name)&(t1.lang==lang)&(t1.method=="CAA")&(t1.item_set=="eval")].iloc[0]
        rows.append(dict(model=name, lang=lang, n=int(bt.n), base_at=c.base_at, anti_at=c.anti_at, true_drop_prob=c.true_drop,
                         margin_true_base=bt.at_margin_mean, margin_true_caa8=st.at_margin_mean, margin_true_change=c.margin_true_change,
                         margin_change_check=(st.at_margin_mean - bt.at_margin_mean) - c.margin_true_change,
                         disc_at_base=bt.at_discrete, disc_at_caa8=st.at_discrete, true_drop_discrete=bt.at_discrete - st.at_discrete,
                         margin_wrong_base=bt.aw_margin_mean, margin_wrong_caa8=st.aw_margin_mean, margin_wrong_change=st.aw_margin_mean - bt.aw_margin_mean))
t4 = pd.DataFrame(rows); t4.to_csv(f"{OUT}/c2_t4_margin_change.csv", index=False)
print("T4 rows", len(t4), "max margin check", t4.margin_change_check.abs().max())
