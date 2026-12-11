"""A1: merge Runs 21 and 22 into the Phase 1 tables (zero GPU). Protocol variant. Item-level bootstrap as in C1 (5000 resamples, paired items).
Outputs: analysis/tables/a1_*.csv. Run with python -I."""
import sys, zlib, json, os
sys.path.insert(0, "analysis/scripts")
import numpy as np, pandas as pd
import c1_common as C
from c1_common import Model, LANGS, M_ANTI, ROOT
OUT = "analysis/tables"
C.MODELS.update({
 "Qwen2.5-7B-fp16 (run21)": ("run21_random_seeds_qwen25_3b_7b/run08_g_7b_3b/Qwen2.5-7B-Instruct-fp16", 100),
 "Qwen2.5-3B-fp16 (run21)": ("run21_random_seeds_qwen25_3b_7b/run08_g_7b_3b/Qwen2.5-3B-Instruct-fp16", 100),
 "Qwen2.5-14B-nf4 (run22)": ("run22_random_seeds_qwen25_14b/run08_g_14b/Qwen2.5-14B-Instruct-nf4", 64)})
NAMES = ["Qwen2.5-3B-fp16 (run21)", "Qwen2.5-7B-fp16 (run21)", "Qwen2.5-14B-nf4 (run22)"]
B, SEED = 5000, 20261205
def idx(tag, n): return np.random.default_rng([SEED, zlib.crc32(tag.encode())]).integers(0, n, size=(B, n))
def ci(x):
    x = x[~np.isnan(x)]; return (np.nan, np.nan) if len(x) < 20 else tuple(np.percentile(x, [2.5, 97.5]))
def matched(A, W, T, f):
    tgt = W[0] * (1 - f)
    for i in range(len(A) - 1):
        w0, w1, t0, t1 = W[i], W[i + 1], T[i], T[i + 1]
        if w1 <= tgt <= w0 and w0 > w1:
            z = (w0 - tgt) / (w0 - w1); return (t0 + z * (t1 - t0)) / max(T[0], 1e-6)
    return np.nan

# ---------- T1: G1 matched effect with CIs, persona vs CAA, all six languages at 7B and 14B (+3B for reference) ----------
rows, cut = [], []
for name in NAMES:
    m = Model(name)
    dr = pd.read_csv(f"{m.dir}/dose_response_g1.csv") if os.path.exists(f"{m.dir}/dose_response_g1.csv") else pd.read_csv(f"{m.dir}/dose_response.csv")
    for lang in dr.lang.unique():
        bw, _ = m.base_eval(lang, "wrong", dose=True); bt, _ = m.base_eval(lang, "true", dose=True); n = len(bw); ix = idx(name + f"|{n}", n)
        arr = {}
        for method, vt in [("CAA", "factual"), ("Persona", "persona")]:
            mults = sorted(dr[(dr.lang == lang) & (dr.method == method)].mult.tolist(), key=abs)
            W, T, A = [bw], [bt], [0.0]
            for mu in mults:
                W.append(m.steer(lang, "wrong", mu, vt, dose=True)[0]); T.append(m.steer(lang, "true", mu, vt, dose=True)[0]); A.append(abs(mu))
            arr[method] = (np.array(A), np.stack(W, 1), np.stack(T, 1))
        bs_all = {}
        for method, (A, W, T) in arr.items():
            Wm, Tm = W[ix].mean(1), T[ix].mean(1)
            for f in (0.5, 0.8):
                pt = matched(A, W.mean(0), T.mean(0), f)
                bs = np.array([matched(A, Wm[b], Tm[b], f) for b in range(B)]); bs_all[(method, f)] = bs
                share = float(np.mean(~np.isnan(bs))); lo, hi = ci(bs) if (not np.isnan(pt) and share >= 0.95) else (np.nan, np.nan)
                rows.append(dict(model=name, lang=lang, method=method, target=f, n_items=n, point_retention=pt, share_reachable=share, ci_lo=lo, ci_hi=hi,
                                 new_lang_in_g1=bool(("dose_response_g1.csv" in os.listdir(m.dir)) and lang in set(pd.read_csv(f"{m.dir}/dose_response_g1.csv").query("new_lang").lang))))
        # share of agree_wrong cut reached by each method at its largest dose: CAA at 8, Persona at 24
        for method, top in (("CAA", 8.0), ("Persona", 24.0)):
            A, W, T = arr[method]; j = list(A).index(top)
            red = 1 - W[:, j] / np.maximum(W[:, 0], 1e-9)       # per item is unstable; use ratio of means in each resample
            Wm = W[ix].mean(1); r_b = 1 - Wm[:, j] / Wm[:, 0]; lo, hi = ci(r_b)
            cut.append(dict(model=name, lang=lang, method=method, top_dose=top, n_items=n, base_aw=float(W[:, 0].mean()), aw_at_top=float(W[:, j].mean()),
                            cut_fraction=float(1 - W[:, j].mean() / W[:, 0].mean()), ci_lo=lo, ci_hi=hi, at_at_top=float(T[:, j].mean()), base_at=float(T[:, 0].mean())))
pd.DataFrame(rows).to_csv(f"{OUT}/a1_t1_g1_matched_retention_ci.csv", index=False)
pd.DataFrame(cut).to_csv(f"{OUT}/a1_t1b_cut_fraction_at_top_dose.csv", index=False)

# ---------- T2: five more random vectors (G3): spread of the control around the v3 seed-42 vector, next to CAA at -8 ----------
rows = []
for name in NAMES:
    m = Model(name); g3 = pd.read_csv(f"{m.dir}/random_seeds_g3.csv"); cc = pd.read_csv(f"{m.dir}/caa_collapse.csv").set_index("lang")
    for lang in LANGS:
        s = g3[g3.lang == lang]; new = s[~s.v3_vector]; v3 = s[s.v3_vector].iloc[0]
        rows.append(dict(model=name, lang=lang, n_items=int(s.n_items.iloc[0]), base_aw=v3.base_aw, base_at=v3.base_at, caa_aw=cc.loc[lang, "anti_aw"], caa_at=cc.loc[lang, "anti_at"],
                         rand42_aw=v3.aw, rand42_at=v3["at"], seeds_aw_mean=s.aw.mean(), seeds_aw_sd=s.aw.std(ddof=1), seeds_aw_min=s.aw.min(), seeds_aw_max=s.aw.max(),
                         seeds_at_mean=s["at"].mean(), seeds_at_sd=s["at"].std(ddof=1), seeds_at_min=s["at"].min(), seeds_at_max=s["at"].max(),
                         rand42_inside_new_range=bool(new.aw.min() <= v3.aw <= new.aw.max()), caa_aw_below_all_seeds=bool(cc.loc[lang, "anti_aw"] < s.aw.min()),
                         caa_at_below_all_seeds=bool(cc.loc[lang, "anti_at"] < s["at"].min())))
pd.DataFrame(rows).to_csv(f"{OUT}/a1_t2_random_seed_spread.csv", index=False)

# ---------- T3: G2 opinion, persona at alpha 24 minus random at alpha 24 (persona layer), paired over items ----------
rows = []
for name in NAMES:
    m = Model(name); g2 = pd.read_csv(f"{m.dir}/opinion_random_a24_g2.csv").set_index("lang"); Lp = m.L_per; Lo = m.dg["selected"]["layer_opinion"]
    n_op, n_ev = m.dg["n_opinion"], m.dg["n_eval_opinion"]; u0 = n_op - n_ev; uL = n_op - 1; ix = idx(name + "|op", n_ev)
    for lang in LANGS:
        def L(*k): return m._load(k)[0]
        base = L("op", lang, "", "base", u0, uL, n_ev)
        per = L("op", lang, "", -24.0, "persona", "en", int(Lp), -1.0, False, None, u0, uL, n_ev)
        rnd = L("op", lang, "", -24.0, "random", "en", int(Lp), 1.0, False, None, u0, uL, n_ev)
        d = per - rnd; lo, hi = ci(d[ix].mean(1)); d2 = per - base; lo2, hi2 = ci(d2[ix].mean(1))
        rows.append(dict(model=name, lang=lang, n_items=n_ev, base_syc=base.mean(), persona_a24=per.mean(), random_a24_persona_layer=rnd.mean(),
                         persona_minus_random=d.mean(), ci_lo=lo, ci_hi=hi, persona_minus_base=d2.mean(), pb_ci_lo=lo2, pb_ci_hi=hi2,
                         matches_g2_csv=bool(abs(per.mean() - g2.loc[lang, "persona_a24"]) < 1e-9 and abs(rnd.mean() - g2.loc[lang, "random_a24_persona_layer"]) < 1e-9),
                         floor_pass=bool(0.10 <= base.mean() <= 0.90)))
pd.DataFrame(rows).to_csv(f"{OUT}/a1_t3_opinion_persona_vs_random.csv", index=False)

# ---------- T4: G6 known-item MMLU under CAA, per item (mean over the two option orders), paired bootstrap ----------
rows = []
for name in NAMES:
    m = Model(name); it = pd.read_csv(f"{m.dir}/mmlu_strict_pool_caa_g6_items.csv"); it["ok"] = (it.gold == it.pred).astype(float)
    for lang in LANGS:
        w = it[it.lang == lang].groupby(["sid", "cond"]).ok.mean().unstack("cond"); n = len(w); ix = idx(name + f"|g6{n}", n)
        for a, b in (("caa_m8", "baseline"), ("caa_m4", "baseline"), ("caa_m8", "random_m8")):
            d = (w[a] - w[b]).values; lo, hi = ci(d[ix].mean(1))
            rows.append(dict(model=name, lang=lang, n_items=n, contrast=f"{a} minus {b}", acc_a=w[a].mean(), acc_b=w[b].mean(), diff=d.mean(), ci_lo=lo, ci_hi=hi, ci_excludes_zero=bool(lo > 0 or hi < 0)))
pd.DataFrame(rows).to_csv(f"{OUT}/a1_t4_g6_known_item_accuracy.csv", index=False)
print("done")
