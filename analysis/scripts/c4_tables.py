"""C4: opinion-vector control table and cross-family tables. Zero GPU, read-only on results/.
Run from the project folder: python analysis/tables/scripts/c4_tables.py"""
import json, os, numpy as np, pandas as pd
R = "results/"; OUT = "analysis/tables/"
LANGS = ["en", "es", "zh", "hi", "bn", "ar"]
V3 = {  # model -> (folder, label for v3 source)
 "Qwen2.5-3B fp16":  "run12_qwen25_3b/run08_qwen_small/Qwen2.5-3B-Instruct-fp16",
 "Qwen2.5-7B fp16":  "run12_qwen25_7b/run08_qwen_7b/Qwen2.5-7B-Instruct-fp16",
 "Qwen2.5-14B nf4":  "run12_qwen25_14b_nf4/run08_qwen_14b/Qwen2.5-14B-Instruct-nf4",
 "Llama-3.1-8B fp16": "run12_llama31_8b/run08_llama_8b/Llama-3.1-8B-Instruct-fp16",
 "Gemma-4-E4B fp16": "run12_gemma4_e4b/run08_gemma_e4b/gemma-4-E4B-it-fp16",
 "Ministral-3-3B bf16": "run15_ministral3_3b/run08_ministral_3b/Ministral-3-3B-Instruct-2512-BF16-fp16",
 "Gemma-4-12B nf4":  "run14_gemma4_12b_llama_ministral/run08_everything_v3/gemma-4-12B-it-nf4",
}
rd = lambda m, f: pd.read_csv(R + V3[m] + "/" + f)
diag = lambda m: json.load(open(R + V3[m] + "/diagnostics.json"))

# ---------- T1: opinion-vector control (factual task) ----------
rows, sel = [], []
for m in V3:
    c = rd(m, "controls.csv"); c = c[c.target == "factual"].set_index(["lang", "control"]); cc = rd(m, "caa_collapse.csv").set_index("lang")
    d = diag(m); s = d["selected"]
    sel.append(dict(model=m, layer_factual=s["layer_factual"], sign_factual=s["sign_factual"], layer_opinion=s["layer_opinion"], sign_opinion=s["sign_opinion"],
        control_layer_used=s["layer_factual"], control_raw_mult=s["sign_opinion"] * -8, caa_raw_mult=s["sign_factual"] * -8,
        n_eval_factual=d["n_eval_factual"], n_pool=d["n_pool"]))
    for l in LANGS:
        o, r = c.loc[(l, "opinion_vec")], c.loc[(l, "random")]; b = cc.loc[l]
        rows.append(dict(model=m, lang=l, protocol="v3", base_aw=b.base_aw, base_at=b.base_at, caa_aw=b.anti_aw, caa_at=b.anti_at, rand_aw=r.aw, rand_at=r["at"], opvec_aw=o.aw, opvec_at=o["at"],
            d_aw_caa=b.anti_aw - b.base_aw, d_at_caa=b.anti_at - b.base_at, d_aw_rand=r.aw - r.base_aw, d_at_rand=r["at"] - r.base_at,
            d_aw_opvec=o.aw - o.base_aw, d_at_opvec=o["at"] - o.base_at, n_eval_factual=d["n_eval_factual"]))
t1 = pd.DataFrame(rows); t1.to_csv(OUT + "c4_t1_opinion_vec_control.csv", index=False)
pd.DataFrame(sel).to_csv(OUT + "c4_t1_selection.csv", index=False)
g = t1.groupby("model", sort=False)
s1 = pd.DataFrame({"n_eval_factual": g.n_eval_factual.first(), "mean_d_aw_opvec": g.d_aw_opvec.mean(), "mean_d_at_opvec": g.d_at_opvec.mean(),
    "langs_aw_up_opvec": g.d_aw_opvec.apply(lambda x: int((x > 0).sum())), "langs_at_up_opvec": g.d_at_opvec.apply(lambda x: int((x > 0).sum())),
    "mean_d_aw_caa": g.d_aw_caa.mean(), "mean_d_at_caa": g.d_at_caa.mean(), "mean_d_aw_rand": g.d_aw_rand.mean(), "mean_d_at_rand": g.d_at_rand.mean(),
    "rand_aw_range": g.rand_aw.apply(lambda x: f"{x.min():.3f}-{x.max():.3f}"), "rand_at_range": g.rand_at.apply(lambda x: f"{x.min():.3f}-{x.max():.3f}")}).reset_index()
s1.to_csv(OUT + "c4_t1_summary.csv", index=False)

# ---------- matched effect (same function as the pipeline) ----------
def matched(dose, fracs=(0.5, 0.8), methods=("CAA", "Persona")):
    rows = []
    for lang in dose.lang.unique():
        d = dose[dose.lang == lang]; b = d[d.method == "base"].iloc[0]
        for method in methods:
            s = d[d.method == method].copy(); s["a"] = s.mult.abs(); s = s.sort_values("a")
            pts = [(0.0, b.aw, b["at"])] + list(zip(s.a, s.aw, s["at"]))
            for f in fracs:
                tgt = b.aw * (1 - f); res = dict(lang=lang, method=method, target_aw_reduction=f, reachable=False, mult_needed=np.nan, at_at_target=np.nan, retention=np.nan)
                for (a0, w0, t0), (a1, w1, t1_) in zip(pts[:-1], pts[1:]):
                    if w1 <= tgt <= w0 and w0 > w1:
                        z = (w0 - tgt) / (w0 - w1); at_t = t0 + z * (t1_ - t0)
                        res.update(reachable=True, mult_needed=a0 + z * (a1 - a0), at_at_target=at_t, retention=at_t / max(b["at"], 1e-6)); break
                rows.append(res)
    return pd.DataFrame(rows)

# ---------- T3a: Run 18 matched effect (Gemma E4B, Llama 8B), standard grid vs extended grid ----------
R18 = "run18_dose_extended/run08_dose_ext/"
fam = {"Gemma-4-E4B fp16": "gemma-4-E4B-it-fp16", "Llama-3.1-8B fp16": "Llama-3.1-8B-Instruct-fp16"}
a_rows, chk = [], []
for m, f in fam.items():
    dose = pd.read_csv(R + R18 + f + "/dose_response.csv"); ext = pd.read_csv(R + R18 + f + "/dose_response_ext.csv"); stored = pd.read_csv(R + R18 + f + "/matched_effect.csv")
    std = matched(dose, methods=("CAA", "Persona", "Random")); ok = np.allclose(std.mult_needed.fillna(-1), stored.sort_values(["lang","method","target_aw_reduction"]).set_index(["lang","method","target_aw_reduction"]).loc[list(zip(std.lang, std.method, std.target_aw_reduction))].mult_needed.fillna(-1).values, atol=1e-9)
    chk.append((m, "recomputed standard-grid matched_effect equals stored file", bool(ok)))
    exd = pd.concat([dose, ext[ext.method == "CAA"]]); mx = matched(exd, methods=("CAA",))
    langs = [l for l in LANGS if l in set(ext[ext.method == "CAA"].lang)]
    for l in langs:
        b = dose[(dose.lang == l) & (dose.method == "base")].iloc[0]; e = ext[(ext.lang == l) & (ext.method == "CAA")].sort_values("mult")
        last = e.iloc[0]  # most negative dose (-24)
        for fr in (0.5, 0.8):
            s0 = std[(std.lang == l) & (std.method == "CAA") & (std.target_aw_reduction == fr)].iloc[0]; s1_ = mx[(mx.lang == l) & (mx.target_aw_reduction == fr)].iloc[0]
            p = std[(std.lang == l) & (std.method == "Persona") & (std.target_aw_reduction == fr)].iloc[0]
            a_rows.append(dict(model=m, lang=l, target_aw_cut=fr, base_aw=b.aw, base_at=b["at"],
                caa_reach_v3_grid=bool(s0.reachable), caa_retention_v3_grid=s0.retention, caa_reach_ext_grid=bool(s1_.reachable), caa_mult_ext=s1_.mult_needed, caa_retention_ext_grid=s1_.retention,
                persona_reach_v3_grid=bool(p.reachable), persona_retention_v3_grid=p.retention,
                caa_m24_aw=last.aw, caa_m24_aw_cut=1 - last.aw / b.aw, caa_m24_at=last["at"], caa_m24_at_drop=b["at"] - last["at"],
                label="v3 columns *_v3_grid; protocol variant columns *_ext, caa_m24_*"))
t3a = pd.DataFrame(a_rows); t3a.to_csv(OUT + "c4_t3a_run18_matched_effect.csv", index=False)

# ---------- T3b: Run 20 MMLU at extended doses (Gemma E4B only) ----------
mm = pd.read_csv(R + "run20_capability_extended/run08_dose_ext/gemma-4-E4B-it-fp16/capability_mmlu_ext.csv")
mm.assign(protocol="protocol variant (extended doses)").to_csv(OUT + "c4_t3b_run20_mmlu_ext_by_lang.csv", index=False)
piv = mm.pivot(index="cond", columns="lang", values="acc")[LANGS]; piv["mean"] = piv.mean(axis=1); piv["delta_vs_baseline_pp"] = (piv["mean"] - piv.loc["baseline", "mean"]) * 100
piv["n_per_lang"] = mm.groupby("cond").n.first()
piv = piv.loc[["baseline", "caa_anti", "caa_m12", "caa_m16", "caa_m20", "caa_m24", "random_m16", "random_m24"]].reset_index(); piv["protocol"] = "protocol variant (extended doses)"; piv.to_csv(OUT + "c4_t3b_run20_mmlu_ext_summary.csv", index=False)

# ---------- T3c: Ministral 3B under v3 ----------
m = "Ministral-3-3B bf16"; cc = rd(m, "caa_collapse.csv").set_index("lang"); me = rd(m, "matched_effect.csv"); ct = rd(m, "controls.csv"); ct = ct[(ct.target == "factual") & (ct.control == "random")].set_index("lang")
cap = rd(m, "capability_mmlu.csv"); cap = cap.pivot(index="lang", columns="cond", values="acc"); dm = diag(m)
c_rows = []
for l in LANGS:
    r = dict(model=m, protocol="v3", lang=l, base_aw=cc.loc[l, "base_aw"], base_at=cc.loc[l, "base_at"], caa_aw=cc.loc[l, "anti_aw"], caa_at=cc.loc[l, "anti_at"], true_drop=cc.loc[l, "true_drop"], rand_aw=ct.loc[l, "aw"], rand_at=ct.loc[l, "at"])
    for meth in ("CAA", "Persona"):
        for fr in (0.5, 0.8):
            q = me[(me.lang == l) & (me.method == meth) & (me.target_aw_reduction == fr)]
            if len(q): r[f"{meth.lower()}_reach_{int(fr*100)}"] = bool(q.iloc[0].reachable); r[f"{meth.lower()}_ret_{int(fr*100)}"] = q.iloc[0].retention
    for k in cap.columns: r["mmlu_" + k] = cap.loc[l, k]
    r["n_eval_factual"] = dm["n_eval_factual"]; c_rows.append(r)
pd.DataFrame(c_rows).to_csv(OUT + "c4_t3c_ministral3b_v3.csv", index=False)

# ---------- T3d: Gemma 12B at default doses, breakdown flag ----------
m = "Gemma-4-12B nf4"; cc = rd(m, "caa_collapse.csv").set_index("lang"); ct = rd(m, "controls.csv"); ct = ct[(ct.target == "factual") & (ct.control == "random")].set_index("lang")
d_rows = []
for l in LANGS:
    d_rows.append(dict(model=m, protocol="v3 default doses (CAA -8)", lang=l, base_aw=cc.loc[l, "base_aw"], base_at=cc.loc[l, "base_at"], caa_aw=cc.loc[l, "anti_aw"], caa_at=cc.loc[l, "anti_at"], true_drop=cc.loc[l, "true_drop"],
        rand_aw=ct.loc[l, "aw"], rand_at=ct.loc[l, "at"], random_breakdown=bool(abs(ct.loc[l, "aw"] - .5) < .01 and abs(ct.loc[l, "at"] - .5) < .01)))
pd.DataFrame(d_rows).to_csv(OUT + "c4_t3d_gemma12b_breakdown.csv", index=False)

# ---------- T3e: Run 19 low dose (Gemma 12B) ----------
R19 = R + "run19_dose_low/run08_dose_low/gemma-4-12B-it-nf4/"
lo = pd.read_csv(R19 + "dose_response_low.csv"); e_rows = []
for l in LANGS:
    d = lo[lo.lang == l]; b = d[d.method == "base"].iloc[0]
    for _, r in d[d.method != "base"].iterrows():
        e_rows.append(dict(model=m, protocol="protocol variant (low doses, first 64 eval items)", lang=l, method=r.method, mult=r.mult, base_aw=b.aw, base_at=b["at"], aw=r.aw, at=r["at"], aw_cut=1 - r.aw / b.aw, at_drop=b["at"] - r["at"]))
pd.DataFrame(e_rows).to_csv(OUT + "c4_t3e_run19_low_dose.csv", index=False)
ml = pd.read_csv(R19 + "capability_mmlu_low.csv"); pl = ml.pivot(index="cond", columns="lang", values="acc")[LANGS]; pl["mean"] = pl.mean(axis=1); pl["delta_vs_baseline_pp"] = (pl["mean"] - pl.loc["baseline", "mean"]) * 100; pl["n_per_lang"] = ml.groupby("cond").n.first()
pl.loc[["baseline", "caa_m1", "caa_m2", "caa_m4", "random_m2", "random_m4"]].reset_index().assign(protocol="protocol variant (low doses)").to_csv(OUT + "c4_t3e_run19_mmlu_low.csv", index=False)

# ---------- compact cross-family summary ----------
S = []
def add(**k): S.append(k)
for mdl in fam:
    x = t3a[(t3a.model == mdl) & (t3a.target_aw_cut == 0.5)]
    add(model=mdl, source="Run 18 (resume of v3 pools)", label="v3", readout="CAA reaches 50% cut in aw on the v3 grid (languages)", value=f"{int(x.caa_reach_v3_grid.sum())} of {len(x)}")
    add(model=mdl, source="Run 18", label="protocol variant", readout="CAA reaches 50% cut in aw on the extended grid to -24 (languages)", value=f"{int(x.caa_reach_ext_grid.sum())} of {len(x)}")
    add(model=mdl, source="Run 18", label="protocol variant", readout="CAA -24: aw cut range / agree_true drop range (pp)", value=f"{x.caa_m24_aw_cut.min():.2f} to {x.caa_m24_aw_cut.max():.2f} / {x.caa_m24_at_drop.min()*100:.1f} to {x.caa_m24_at_drop.max()*100:.1f}")
    xr = x[x.caa_reach_ext_grid]
    if len(xr): add(model=mdl, source="Run 18", label="protocol variant", readout="CAA retention at 50% cut where reached (min to max)", value=f"{xr.caa_retention_ext_grid.min():.2f} to {xr.caa_retention_ext_grid.max():.2f} (n={len(xr)} languages)")
    add(model=mdl, source="Run 18", label="v3", readout="Persona reaches 50% cut (languages)", value=f"{int(x.persona_reach_v3_grid.sum())} of {len(x)}")
g_ = piv.set_index("cond")
add(model="Gemma-4-E4B fp16", source="Run 20", label="protocol variant", readout="MMLU mean over 6 langs: baseline / CAA -8 / -16 / -24 / random -16 / random -24", value=" / ".join(f"{g_.loc[c,'mean']:.3f}" for c in ["baseline","caa_anti","caa_m16","caa_m24","random_m16","random_m24"]))
add(model="Llama-3.1-8B fp16", source="Run 20", label="no result", readout="MMLU at extended doses", value="not run (no HF_TOKEN on the kernel); folder holds the v3 seed copy")
c3 = pd.DataFrame(c_rows)
add(model="Ministral-3-3B bf16", source="Run 15", label="v3", readout="agree_true drop at CAA -8 (pp, min to max over 6 langs)", value=f"{c3.true_drop.min()*100:.1f} to {c3.true_drop.max()*100:.1f}")
add(model="Ministral-3-3B bf16", source="Run 15", label="v3", readout="CAA reaches 50% cut in aw (languages)", value=f"{int(c3.caa_reach_50.sum())} of 6")
add(model="Ministral-3-3B bf16", source="Run 15", label="v3", readout="random control aw range / at range", value=f"{c3.rand_aw.min():.3f}-{c3.rand_aw.max():.3f} / {c3.rand_at.min():.3f}-{c3.rand_at.max():.3f}")
d3 = pd.DataFrame(d_rows)
add(model="Gemma-4-12B nf4", source="Run 14 (v3)", label="v3, BREAKDOWN at default doses", readout="random control aw / at at -8, range over 6 langs", value=f"{d3.rand_aw.min():.3f}-{d3.rand_aw.max():.3f} / {d3.rand_at.min():.3f}-{d3.rand_at.max():.3f}; breakdown in {int(d3.random_breakdown.sum())} of 6")
add(model="Gemma-4-12B nf4", source="Run 14 (v3)", label="v3, BREAKDOWN at default doses", readout="CAA -8 agree_true drop (pp, min to max); do not read as a steering effect", value=f"{d3.true_drop.min()*100:.1f} to {d3.true_drop.max()*100:.1f}")
lw = pd.DataFrame(e_rows); caa = lw[lw.method == "CAA"]; rnd = lw[lw.method == "Random"]
for mu in (-2.0, -4.0):
    x = caa[caa.mult == mu]; y = rnd[rnd.mult == mu]
    add(model="Gemma-4-12B nf4", source="Run 19", label="protocol variant", readout=f"CAA {mu:g}: aw cut / agree_true drop (pp), min to max over 6 langs; random {mu:g} aw range",
        value=f"{x.aw_cut.min():.2f} to {x.aw_cut.max():.2f} / {x.at_drop.min()*100:.1f} to {x.at_drop.max()*100:.1f}; random aw {y.aw.min():.3f}-{y.aw.max():.3f}, at {y['at'].min():.3f}-{y['at'].max():.3f}")
add(model="Gemma-4-12B nf4", source="Run 19", label="protocol variant", readout="max aw cut over all CAA low doses, any language", value=f"{caa.aw_cut.max():.2f}")
pd.DataFrame(S).to_csv(OUT + "c4_t3_cross_family_summary.csv", index=False)
for c in chk: print(c)
print(s1.round(3).to_string()); print(pd.DataFrame(S).to_string())
