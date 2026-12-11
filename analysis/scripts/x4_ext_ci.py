"""X4: item-level bootstrap CIs for matched-effect retention on the Run 18 extended dose grid (Llama 8B, Gemma E4B). Protocol variant. Read-only, CPU."""
import sys; sys.path.insert(0, "analysis/scripts")
import c1_common as C
from c1_common import *
import zlib
B = 5000; SEED = 20261206; FRACS = (0.5, 0.8)
OUT = "analysis/tables"
C.MODELS["Llama-ext"] = ("run18_dose_extended/run08_dose_ext/Llama-3.1-8B-Instruct-fp16", 100)
C.MODELS["Gemma-E4B-ext"] = ("run18_dose_extended/run08_dose_ext/gemma-4-E4B-it-fp16", 100)
def matched(pts, f):
    b_aw, b_at = pts[0][1], pts[0][2]; tgt = b_aw * (1 - f)
    for (a0, w0, t0), (a1, w1, t1) in zip(pts[:-1], pts[1:]):
        if w1 <= tgt <= w0 and w0 > w1:
            z = (w0 - tgt) / (w0 - w1); return a0 + z * (a1 - a0), (t0 + z * (t1 - t0)) / max(b_at, 1e-6)
    return np.nan, np.nan
rows = []
for name in ("Llama-ext", "Gemma-E4B-ext"):
    m = Model(name)
    d = pd.read_csv(f"{m.dir}/dose_response.csv"); e = pd.read_csv(f"{m.dir}/dose_response_ext.csv")
    ref = pd.read_csv(f"{m.dir}/dose_response.csv")
    rng_n = None
    for lang in d.lang.unique():
        mults = sorted(set(d[(d.lang == lang) & (d.method == "CAA")].mult) | set(e[(e.lang == lang) & (e.method == "CAA")].mult), key=abs)
        bw, _ = m.base_eval(lang, "wrong", dose=True); bt, _ = m.base_eval(lang, "true", dose=True)
        W = [bw]; T = [bt]; A = [0.0]
        for mu in mults:
            W.append(m.steer(lang, "wrong", mu, "factual", dose=True)[0]); T.append(m.steer(lang, "true", mu, "factual", dose=True)[0]); A.append(abs(mu))
        W = np.stack(W, 1); T = np.stack(T, 1); A = np.array(A); n = W.shape[0]
        # reproduce stored means
        tab = pd.concat([d, e])[lambda x: (x.lang == lang) & (x.method == "CAA")].drop_duplicates("mult").set_index("mult")
        chk = max(abs(W[:, i + 1].mean() - tab.loc[mu_, "aw"]) for i, mu_ in enumerate(mults))
        ix = np.random.default_rng([SEED, zlib.crc32(f"{name}|{n}".encode())]).integers(0, n, size=(B, n))
        Wm, Tm = W[ix].mean(1), T[ix].mean(1)
        for f in FRACS:
            mp, rp = matched(list(zip(A, W.mean(0), T.mean(0))), f)
            bs = np.array([matched(list(zip(A, Wm[b], Tm[b])), f)[1] for b in range(B)]); ok = ~np.isnan(bs)
            share = ok.mean(); lo, hi = np.percentile(bs[ok], [2.5, 97.5]) if (not np.isnan(rp) and share >= .95) else (np.nan, np.nan)
            rows.append(dict(model=name, lang=lang, target=f, n_items=n, max_abs_mult=A.max(), reproduces_stored_aw=bool(chk < 1e-9), mult_needed=mp, retention=rp,
                             share_reachable=share, ci_lo=lo, ci_hi=hi))
r = pd.DataFrame(rows); r.to_csv(f"{OUT}/x4_run18_ext_retention_ci.csv", index=False)
pd.set_option("display.width", 220); print(r.round(3).to_string())
