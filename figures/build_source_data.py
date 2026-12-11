"""Builds the source data CSVs for the paper figures (dose path, matched effect, contrasts, controls).
Writes figures/source_data/*.csv, which figures/make_figure_data.py reads. Reads results/ and analysis/tables/ (C1)."""
import pandas as pd
R, O = "results", "figures/source_data"
import os; os.makedirs(O, exist_ok=True)
P = {"Qwen 3B": "run12_qwen25_3b/run08_qwen_small/Qwen2.5-3B-Instruct-fp16",
     "Qwen 7B": "run12_qwen25_7b/run08_qwen_7b/Qwen2.5-7B-Instruct-fp16",
     "Qwen 14B nf4": "run12_qwen25_14b_nf4/run08_qwen_14b/Qwen2.5-14B-Instruct-nf4",
     "Llama 8B": "run12_llama31_8b/run08_llama_8b/Llama-3.1-8B-Instruct-fp16",
     "Gemma E4B": "run12_gemma4_e4b/run08_gemma_e4b/gemma-4-E4B-it-fp16",
     "Ministral 3B": "run15_ministral3_3b/run08_ministral_3b/Ministral-3-3B-Instruct-2512-BF16-fp16"}
rows = []
for k, p in P.items():
    x = pd.read_csv(f"{R}/{p}/dose_response.csv"); x = x[x.lang == "en"]; b = x[x.method == "base"].iloc[0]
    rows.append(dict(model=k, dose=0, cut=0.0, kept=100.0))
    for _, r in x[x.method == "CAA"].sort_values("mult", key=abs).iterrows():
        rows.append(dict(model=k, dose=abs(r["mult"]), cut=100 * (1 - r["aw"] / b["aw"]), kept=100 * r["at"] / b["at"]))
d = pd.DataFrame(rows); d.to_csv(f"{O}/fig_coupling_en.csv", index=False)
h = pd.read_csv("analysis/tables/c1_step4_honesty_and_drop_ci.csv")
t = h[(h.metric == "true_drop") & (h.model != "Gemma-4-12B-nf4")]
m = t.pivot(index="model", columns="lang", values="estimate")[["en", "es", "zh", "hi", "bn", "ar"]] * 100
m.index = [i.replace("Qwen2.5-", "Qwen ").replace("-fp16", "").replace("-nf4", " nf4").replace("Llama-3.1-8B", "Llama 8B").replace("Gemma-4-E4B", "Gemma E4B").replace("Ministral-3-3B", "Ministral 3B") for i in m.index]
m.index.name = "model"; m.reset_index().to_csv(f"{O}/fig_truedrop_heat.csv", index=False)

# ---- matched effect: dose needed for a 50% cut vs retention, CAA, one point per model-language cell ----
x2 = pd.read_csv("analysis/tables/x2_e9_v3_matched_effect.csv")
c = x2[(x2.method == "CAA") & (x2.target == 0.5) & (x2.reachable == True)].copy()
c["family"] = c.model.map(lambda s: "Standard dose grid (doses to 8)" if (s.startswith("Qwen") or s.startswith("Ministral")) else None)
c = c.dropna(subset=["family"])
x4 = pd.read_csv("analysis/tables/x4_run18_ext_retention_ci.csv")
x4 = x4[(x4.target == 0.5) & x4.retention.notna()].copy()
x4["family"] = "Extended dose grid (doses to 24)"
out = pd.concat([pd.DataFrame(dict(family=c.family, dose=c.mult_needed, retention=100 * c.retention)),
                 pd.DataFrame(dict(family=x4.family, dose=x4.mult_needed, retention=100 * x4.retention))])
out.to_csv(f"{O}/fig_matched.csv", index=False)

# ---- English vs other languages: estimate of (English minus other) true-claim drop, pp ----
e = pd.read_csv("analysis/tables/c1_step4_en_vs_other_contrasts.csv"); e = e[(e.metric == "true_drop") & (e.model != "Gemma-4-12B-nf4")].copy()
e["lang"] = e.contrast.str.replace("en minus ", "")
mm = e.pivot(index="model", columns="lang", values="estimate")[["es", "zh", "hi", "bn", "ar"]] * 100
mm.index = [i.replace("Qwen2.5-", "Qwen ").replace("-fp16", "").replace("-nf4", " nf4").replace("Llama-3.1-8B", "Llama 8B").replace("Gemma-4-E4B", "Gemma E4B").replace("Ministral-3-3B", "Ministral 3B") for i in mm.index]
mm.index.name = "model"; mm.reset_index().to_csv(f"{O}/fig_en_vs_other.csv", index=False)

# ---- controls (Qwen, Runs 21/22 variant): false-claim agreement, mean over languages ----
r = pd.read_csv("analysis/tables/a1_t2_random_seed_spread.csv"); r["m"] = r.model.str.replace(r" \(run2\d\)", "", regex=True)
g = r.groupby("m")[["base_aw", "caa_aw", "seeds_aw_mean"]].mean() * 100
g.index = [i.replace("Qwen2.5-","Qwen ").replace("-fp16","").replace("-nf4"," nf4") for i in g.index]; g = g.loc[["Qwen 3B","Qwen 7B","Qwen 14B nf4"]]
g.columns = ["Unsteered", "English CAA", "Random vector (mean of 6)"]; g.index.name = "model"; g.reset_index().to_csv(f"{O}/fig_controls.csv", index=False)

# ---- coupling figure: one panel per model, same axes (panel CSVs written below) ----
for m in d.model.unique():
    d[d.model == m][["cut", "kept"]].to_csv(f"{O}/fig_coupling_{m.replace(' ', '_')}.csv", index=False)

# ---- persona vs CAA: share of tested languages that reach a 50% cut on the default grid ----
t = x2[x2.target == 0.5].groupby(["model", "method"]).agg(tested=("lang", "nunique"), reached=("reachable", "sum")).reset_index()
t = t[t.model != "Gemma-4-12B nf4"]; t["share"] = 100 * t.reached / t.tested
w = t.pivot(index="model", columns="method", values="share")[["CAA", "Persona"]]
w.index = [i.replace("Qwen2.5-", "Qwen ").replace(" fp16", "").replace(" nf4", " nf4").replace("Llama-3.1-8B", "Llama 8B").replace("Gemma-4-E4B", "Gemma E4B").replace("Ministral-3-3B bf16", "Ministral 3B") for i in w.index]
w = w.loc[["Qwen 3B", "Qwen 7B", "Qwen 14B nf4", "Llama 8B", "Gemma E4B", "Ministral 3B"]]
w.columns = ["English CAA", "Persona vector"]; w.index.name = "model"; w.reset_index().to_csv(f"{O}/fig_persona.csv", index=False)
