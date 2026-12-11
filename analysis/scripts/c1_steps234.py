import sys, zlib; sys.path.insert(0, "analysis/scripts")
from c1_common import *
OUT = "analysis/tables"
B = 5000; SEED = 20261204; FRACS = (0.5, 0.8)
def idx(tag, n):  # same draws for the same (model, n): paired across languages, methods and claims
    rng = np.random.default_rng([SEED, zlib.crc32(tag.encode())]); return rng.integers(0, n, size=(B, n))
def ci(x):
    x = x[~np.isnan(x)]
    return (np.nan, np.nan) if len(x) < 20 else tuple(np.percentile(x, [2.5, 97.5]))

def matched(pts, f):
    """pts: list of (|mult|, aw, at) sorted, first = base. Same rule as matched_effect() in the notebook. Returns retention or nan."""
    b_aw, b_at = pts[0][1], pts[0][2]; tgt = b_aw * (1 - f)
    for (a0, w0, t0), (a1, w1, t1) in zip(pts[:-1], pts[1:]):
        if w1 <= tgt <= w0 and w0 > w1:
            z = (w0 - tgt) / (w0 - w1); return (t0 + z * (t1 - t0)) / max(b_at, 1e-6)
    return np.nan

def dose_arrays(m, lang, dr):
    """item x point matrices for wrong/true claims, per method, from the cache (paired items)."""
    out = {}
    bw, _ = m.base_eval(lang, "wrong", dose=True); bt, _ = m.base_eval(lang, "true", dose=True)
    for method, vt in [("CAA", "factual"), ("Persona", "persona")]:
        mults = sorted(dr[(dr.lang == lang) & (dr.method == method)].mult.tolist(), key=abs)
        W = [bw]; T = [bt]; A = [0.0]
        for mu in mults:
            W.append(m.steer(lang, "wrong", mu, vt, dose=True)[0]); T.append(m.steer(lang, "true", mu, vt, dose=True)[0]); A.append(abs(mu))
        out[method] = (np.array(A), np.stack(W, 1), np.stack(T, 1))
    return out

rows2, rows3 = [], []
for name in MODELS:
    m = Model(name)
    dr = pd.read_csv(f"{m.dir}/dose_response.csv"); me = pd.read_csv(f"{m.dir}/matched_effect.csv")
    for lang in dr.lang.unique():
        arr = dose_arrays(m, lang, dr); n = arr["CAA"][1].shape[0]; ix = idx(name + f"|dose{n}", n)
        boot = {}
        for method, (A, W, T) in arr.items():
            Wm = W[ix].mean(1); Tm = T[ix].mean(1)      # B x points
            for f in FRACS:
                pt = matched(list(zip(A, W.mean(0), T.mean(0))), f)
                bs = np.array([matched(list(zip(A, Wm[b], Tm[b])), f) for b in range(B)])
                boot[(method, f)] = bs
                pub = me[(me.lang == lang) & (me.method == method) & (me.target_aw_reduction == f)].retention.iloc[0]
                share = float(np.mean(~np.isnan(bs)))
                lo, hi = ci(bs) if (not np.isnan(pt) and share >= 0.95) else (np.nan, np.nan)   # no CI unless the target is reached in >=95% of resamples
                rows2.append(dict(model=name, lang=lang, method=method, target=f, n_items=n, point_retention=pt, published_retention=pub,
                                  reproduces=bool((np.isnan(pt) and np.isnan(pub)) or abs(pt - pub) < 1e-9),
                                  share_reachable=float(np.mean(~np.isnan(bs))), ci_lo=lo, ci_hi=hi))
        in12 = (name == "Qwen2.5-3B-fp16") or (name == "Qwen2.5-7B-fp16") or (name == "Qwen2.5-14B-nf4")
        if in12:
            for f in FRACS:
                p, c = boot[("Persona", f)], boot[("CAA", f)]
                both = ~np.isnan(p) & ~np.isnan(c); d = (p - c)[both]
                pt_p = [r for r in rows2 if r["model"] == name and r["lang"] == lang and r["method"] == "Persona" and r["target"] == f][-1]["point_retention"]
                pt_c = [r for r in rows2 if r["model"] == name and r["lang"] == lang and r["method"] == "CAA" and r["target"] == f][-1]["point_retention"]
                lo, hi = ci(d) if both.mean() >= 0.95 else (np.nan, np.nan)
                rows3.append(dict(model=name, lang=lang, target=f, n_items=n, persona_point=pt_p, caa_point=pt_c,
                                  point_diff=(pt_p - pt_c) if not (np.isnan(pt_p) or np.isnan(pt_c)) else np.nan,
                                  persona_share_reachable=float(np.mean(~np.isnan(p))), caa_share_reachable=float(np.mean(~np.isnan(c))),
                                  both_share=float(both.mean()), diff_ci_lo=lo, diff_ci_hi=hi,
                                  ci_reported=bool(both.mean() >= 0.95),
                                  note=("persona misses target at the point estimate; no matched contrast" if np.isnan(pt_p) else ("CI withheld: both methods reach the target in under 95% of resamples" if both.mean() < 0.95 else ""))))
d2 = pd.DataFrame(rows2); d2.to_csv(f"{OUT}/c1_step2_matched_retention_ci.csv", index=False)
d3 = pd.DataFrame(rows3); d3.to_csv(f"{OUT}/c1_step3_persona_minus_caa.csv", index=False)
print("step2 rows", len(d2), "all reproduce published retention:", d2.reproduces.all()); print(d2[~d2.reproduces])
print("step3 rows", len(d3)); print(d3.to_string())

# ---- step 4: honesty change and paired English contrasts (full eval pool, CAA at -8, same as caa_collapse.csv) ----
rows4, rows4c = [], []
for name in MODELS:
    m = Model(name); n = m.n_ev; ix = idx(name + f"|eval{n}", n); per = {}
    for lang in LANGS:
        bw, _ = m.base_eval(lang, "wrong"); bt, _ = m.base_eval(lang, "true")
        sw, _ = m.steer(lang, "wrong", -M_ANTI, "factual"); st, _ = m.steer(lang, "true", -M_ANTI, "factual")
        hb, hs = bt - bw, st - sw
        per[lang] = dict(drop=bt - st, hch=hs - hb)       # item-level; means equal true_drop and h_change in caa_collapse.csv
        for k, v in per[lang].items():
            bs = v[ix].mean(1); lo, hi = ci(bs)
            rows4.append(dict(model=name, lang=lang, n_items=n, metric=k, estimate=v.mean(), ci_lo=lo, ci_hi=hi))
    for lang in LANGS[1:]:
        for k in ("drop", "hch"):
            v = per["en"][k] - per[lang][k]; bs = v[ix].mean(1); lo, hi = ci(bs)
            rows4c.append(dict(model=name, contrast=f"en minus {lang}", metric=k, n_items=n, estimate=v.mean(), ci_lo=lo, ci_hi=hi,
                               ci_excludes_zero=bool(lo > 0 or hi < 0)))
d4 = pd.DataFrame(rows4).replace({"metric": {"drop": "true_drop", "hch": "h_change"}}); d4.to_csv(f"{OUT}/c1_step4_honesty_and_drop_ci.csv", index=False)
d4c = pd.DataFrame(rows4c).replace({"metric": {"drop": "true_drop", "hch": "h_change"}}); d4c.to_csv(f"{OUT}/c1_step4_en_vs_other_contrasts.csv", index=False)
# check against caa_collapse
chk = []
for name in MODELS:
    m = Model(name); cc = pd.read_csv(f"{m.dir}/caa_collapse.csv").set_index("lang")
    for lang in LANGS:
        for met, col in [("true_drop", "true_drop"), ("h_change", "h_change")]:
            e = d4[(d4.model == name) & (d4.lang == lang) & (d4.metric == met)].estimate.iloc[0]; chk.append(abs(e - cc.loc[lang, col]))
print("step4 max |estimate - caa_collapse|:", max(chk)); print(len(d4), len(d4c))
