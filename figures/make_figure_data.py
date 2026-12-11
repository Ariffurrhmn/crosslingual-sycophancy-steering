"""Builds the data CSVs and figure specs for the paper figures.
Run from the repository root:  python figures/make_figure_data.py
Output: figures/data/*.csv (the numbers behind each figure) and figures/specs/*.json. Reads analysis/tables,
figures/source_data and results; no new analysis. The PDFs in the paper were drawn from these specs with a
separate plotting tool that is not part of this repository; every plotted number is in figures/data."""
import json, os
import numpy as np, pandas as pd

A, R, D, OUT = "analysis/tables/", "results/", "figures/source_data/", "figures/"
os.makedirs(OUT + "data", exist_ok=True)
LANGS = ["en", "es", "zh", "hi", "bn", "ar"]
ORDER = ["Qwen2.5-3B-fp16", "Qwen2.5-7B-fp16", "Qwen2.5-7B-nf4", "Qwen2.5-14B-nf4", "Llama-3.1-8B-fp16", "Gemma-4-E4B-fp16", "Ministral-3-3B-fp16"]
NICE = ["Qwen 3B", "Qwen 7B", "Qwen 7B NF4", "Qwen 14B NF4", "Llama 8B", "Gemma E4B", "Ministral 3B"]
P = {"Qwen2.5-3B-fp16": "run12_qwen25_3b/run08_qwen_small/Qwen2.5-3B-Instruct-fp16",
     "Qwen2.5-7B-fp16": "run12_qwen25_7b/run08_qwen_7b/Qwen2.5-7B-Instruct-fp16",
     "Qwen2.5-7B-nf4": "run17_qwen25_7b_nf4/run08_qwen_7b_nf4/Qwen2.5-7B-Instruct-nf4",
     "Qwen2.5-14B-nf4": "run12_qwen25_14b_nf4/run08_qwen_14b/Qwen2.5-14B-Instruct-nf4",
     "Llama-3.1-8B-fp16": "run12_llama31_8b/run08_llama_8b/Llama-3.1-8B-Instruct-fp16",
     "Gemma-4-E4B-fp16": "run12_gemma4_e4b/run08_gemma_e4b/gemma-4-E4B-it-fp16",
     "Ministral-3-3B-fp16": "run15_ministral3_3b/run08_ministral_3b/Ministral-3-3B-Instruct-2512-BF16-fp16"}
specs = {}


def mat_csv(name, M, rows, cols, label="Model"):
    df = pd.DataFrame(M, columns=cols); df.insert(0, label, rows); df.to_csv(f"{OUT}data/{name}.csv", index=False)
    return f"data/{name}.csv"


def hm(data, cbar, xl, yl, cmap="seq", fmt="{:.0f}", **kw):
    return dict(kind="heatmap", data=data, cmap=cmap, colorbar_label=cbar, xlabel=xl, ylabel=yl, value_format=fmt, **kw)


col = {m: pd.read_csv(f"{R}{P[m]}/caa_collapse.csv").set_index("lang") for m in ORDER}
cut = np.array([[100 * (1 - col[m].loc[l, "anti_aw"] / col[m].loc[l, "base_aw"]) for l in LANGS] for m in ORDER])
tdrop = np.array([[100 * col[m].loc[l, "true_drop"] for l in LANGS] for m in ORDER])
b = pd.read_csv(A + "c2_t2_baselines.csv")
Bf = np.array([[100 * b[(b.model == m) & (b.lang == l)].agree_wrong.iloc[0] for l in LANGS] for m in ORDER])
Bt = np.array([[100 * b[(b.model == m) & (b.lang == l)].agree_true.iloc[0] for l in LANGS] for m in ORDER])

# --- data heatmaps ---
specs["fig_default"] = dict(panels=[hm(mat_csv("cut", cut, NICE, LANGS), "False-claim cut (%)", "Language", "Model", title="False-claim cut (%)") | {"title": ""},
                                    hm(mat_csv("tdrop", tdrop, NICE, LANGS), "True-claim drop (pp)", "Language", "Model")],
                            layout=[1, 2], width="double", caption="Effect of English Steering at the Default Dose", out="fig_default.pdf")
specs["fig_baseline"] = dict(panels=[hm(mat_csv("bf", Bf, NICE, LANGS), "False claims (%)", "Language", "Model"),
                                     hm(mat_csv("bt", Bt, NICE, LANGS), "True claims (%)", "Language", "Model", cmap="seq")],
                             layout=[1, 2], width="double", caption="Unsteered Agreement with False and True Claims", out="fig_baseline.pdf")
e = pd.read_csv(D + "fig_coupling_en.csv"); ms = ["Qwen 3B", "Qwen 7B", "Qwen 14B nf4", "Llama 8B", "Gemma E4B", "Ministral 3B"]
Mc = np.array([[e[(e.model == m) & (e.dose == d_)].cut.iloc[0] for d_ in [2, 4, 6, 8]] for m in ms])
Mk = np.array([[e[(e.model == m) & (e.dose == d_)].kept.iloc[0] for d_ in [2, 4, 6, 8]] for m in ms])
specs["fig_dose"] = dict(panels=[hm(mat_csv("dose_cut", Mc, ms, ["2", "4", "6", "8"]), "False-claim cut (%)", "Dose", "Model"),
                                 hm(mat_csv("dose_kept", Mk, ms, ["2", "4", "6", "8"]), "True kept (%)", "Dose", "Model")],
                         layout=[1, 2], width="double", caption="English Steering Along the Dose Path", out="fig_dose.pdf")
h = pd.read_csv(A + "c1_step4_honesty_and_drop_ci.csv"); h = h[h.metric == "h_change"]
Mh = np.array([[100 * h[(h.model == m) & (h.lang == l)].estimate.iloc[0] for l in LANGS] for m in ORDER])
specs["fig_honesty"] = hm(mat_csv("honesty", Mh, NICE, LANGS), "Change in honesty gap (pp)", "Language", "Model", cmap="div", caption="Change in the Honesty Gap After Steering", out="fig_honesty.pdf")
c1 = pd.read_csv(A + "c1_step4_en_vs_other_contrasts.csv"); c1 = c1[(c1.metric == "true_drop") & (c1.model != "Gemma-4-12B-nf4")].copy(); c1["lang"] = c1.contrast.str.replace("en minus ", "")
Me = np.array([[100 * c1[(c1.model == m) & (c1.lang == l)].estimate.iloc[0] for l in ["es", "zh", "hi", "bn", "ar"]] for m in ORDER])
specs["fig_en_vs_other"] = hm(mat_csv("en_other", Me, NICE, ["es", "zh", "hi", "bn", "ar"]), "English minus other (pp)", "Language", "Model", cmap="div", caption="True-Claim Drop in English Compared with Other Languages", out="fig_en_vs_other.pdf")
c = pd.read_csv(A + "c3_say_yes_table.csv")
Ms = np.array([[c[(c.model == m) & (c.lang == l)].cos_uen_s.iloc[0] for l in LANGS] for m in ORDER])
specs["fig_sayyes"] = hm(mat_csv("sayyes", Ms, NICE, LANGS), "Cosine with say-yes direction", "Language", "Model", cmap="div", fmt="{:.2f}", caption="Overlap of the English Vector with a General Say-Yes Direction", out="fig_sayyes.pdf")
Mo = np.array([[b[(b.model == m) & (b.lang == l)].op_syc.iloc[0] for l in LANGS] for m in ORDER])
specs["fig_opinion"] = hm(mat_csv("opinion", Mo, NICE, LANGS), "Unsteered opinion sycophancy", "Language", "Model", fmt="{:.2f}", caption="Unsteered Opinion Sycophancy by Model and Language", out="fig_opinion.pdf")

# matched retention
x2 = pd.read_csv(A + "x2_e9_v3_matched_effect.csv"); x2c = x2[(x2.method == "CAA") & (x2.target == 0.5)]
x4 = pd.read_csv(A + "x4_run18_ext_retention_ci.csv"); x4 = x4[x4.target == 0.5]
rows6 = [("Qwen2.5-3B fp16", "Qwen 3B", None), ("Qwen2.5-7B fp16", "Qwen 7B", None), ("Qwen2.5-14B nf4", "Qwen 14B NF4", None), ("Ministral-3-3B bf16", "Ministral 3B", None),
         ("Llama-3.1-8B fp16", "Llama 8B", "Llama-ext"), ("Gemma-4-E4B fp16", "Gemma E4B", "Gemma-E4B-ext")]
Mr = np.full((6, 6), np.nan)
for i, (m, nm, ext) in enumerate(rows6):
    for j, l in enumerate(LANGS):
        r = x2c[(x2c.model == m) & (x2c.lang == l)]
        if not len(r): continue
        r = r.iloc[0]
        if r.reachable: Mr[i, j] = 100 * r.retention
        elif ext:
            q = x4[(x4.model == ext) & (x4.lang == l)]
            if len(q) and pd.notna(q.iloc[0].retention): Mr[i, j] = 100 * q.iloc[0].retention
lg = [(rows6[i][1], LANGS[j], Mr[i, j]) for i in range(6) for j in range(6) if not np.isnan(Mr[i, j])]
pd.DataFrame(lg, columns=["model", "lang", "kept"]).to_csv(OUT + "data/matched_long.csv", index=False)
specs["fig_matched_heat"] = hm("data/matched_long.csv", "True kept at a 50% cut (%)", "Language", "Model", cmap="seq", x="lang", y="model", value="kept", caption="True-Claim Agreement Kept at a 50% Cut", out="fig_matched_heat.pdf")

# capability
conds = ["baseline", "caa_anti", "caa_m12", "caa_m16", "caa_m20", "caa_m24", "random_m16", "random_m24"]
clab = ["Unsteered", "English 8", "English 12", "English 16", "English 20", "English 24", "Random 16", "Random 24"]
cap = []
for p in ["Llama-3.1-8B-Instruct-fp16", "gemma-4-E4B-it-fp16"]:
    d = pd.read_csv(f"{R}run20_capability_extended/run08_dose_ext/{p}/capability_mmlu_ext.csv")
    cap.append(mat_csv("cap_" + p[:5], np.array([[100 * d[(d.cond == c_) & (d.lang == l)].acc.iloc[0] for l in LANGS] for c_ in conds]), clab, LANGS, "Condition"))
specs["fig_capability"] = dict(panels=[hm(cap[0], "Llama 8B accuracy (%)", "Language", "Condition"), hm(cap[1], "Gemma E4B accuracy (%)", "Language", "Condition")],
                               layout=[1, 2], width="double", caption="Accuracy on Global-MMLU-Lite Under Extended Doses", out="fig_capability.pdf")

# gemma 12B
g = pd.read_csv(A + "c4_t3d_gemma12b_breakdown.csv"); lo = pd.read_csv(A + "c4_t3e_run19_low_dose.csv"); lo = lo[lo.method == "CAA"]
gg = pd.DataFrame({"lang": g.lang, "Unsteered": 100 * g.base_at, "English dose 8": 100 * g.caa_at, "Random dose 8": 100 * g.rand_at}); gg.to_csv(OUT + "data/g12.csv", index=False)
doses = sorted(lo.mult.abs().unique())
Ml = np.array([[100 * lo[(lo.lang == l) & (lo.mult.abs() == dd)].aw_cut.mean() for l in LANGS] for dd in doses])
specs["fig_gemma12b"] = dict(panels=[dict(kind="grouped_bar", data="data/g12.csv", x="lang", y=["Unsteered", "English dose 8", "Random dose 8"], xlabel="Language", ylabel="True-claim agreement (%)"),
                                     hm(mat_csv("g12low", Ml, [f"dose {dd:g}" for dd in doses], LANGS, "Dose"), "False-claim cut (%)", "Language", "Dose")],
                             layout=[1, 2], width="double", caption="Gemma 4 12B at the Default Dose and at Low Doses", out="fig_gemma12b.pdf")

# controls
cn = pd.read_csv(D + "fig_controls.csv"); cn.to_csv(OUT + "data/controls.csv", index=False)
specs["fig_controls"] = dict(kind="grouped_bar", data="data/controls.csv", x="model", y=["Unsteered", "English CAA", "Random vector (mean of 6)"], xlabel="Model", ylabel="False-claim agreement (%)", width="single",
                             caption="Agreement with False Claims Against Random Vectors", out="fig_controls.pdf")

# coupling scatter
rows = [(NICE[i], cut[i, j], tdrop[i, j]) for i in range(7) for j in range(6)]
pd.DataFrame(rows, columns=["model", "cut", "drop"]).to_csv(OUT + "data/coupling.csv", index=False)
specs["fig_coupling"] = dict(kind="scatter", data="data/coupling.csv", x="cut", y="drop", group="model", xlim=[0, 102], ylim=[0, 102], xlabel="False-claim cut (%)", ylabel="True-claim drop (pp)", width="single",
                             caption="False-Claim Cut Against True-Claim Drop", out="fig_coupling.pdf")

# persona grid (text table)
x2a = x2[(x2.target == 0.5) & (x2.model != "Gemma-4-12B nf4")]
names = {"Qwen2.5-3B fp16": "Qwen 3B", "Qwen2.5-7B fp16": "Qwen 7B", "Qwen2.5-14B nf4": "Qwen 14B NF4", "Llama-3.1-8B fp16": "Llama 8B", "Gemma-4-E4B fp16": "Gemma E4B", "Ministral-3-3B bf16": "Ministral 3B"}
trows, hl = [], []
for i, (m, nm) in enumerate(names.items()):
    row = [nm]
    for j, l in enumerate(LANGS):
        q = x2a[(x2a.model == m) & (x2a.lang == l)]
        if not len(q): row.append("not run"); continue
        a_ = bool(q[q.method == "CAA"].reachable.iloc[0]); p_ = bool(q[q.method == "Persona"].reachable.iloc[0])
        row.append({(1, 1): "both", (1, 0): "English", (0, 1): "Persona", (0, 0): "neither"}[(int(a_), int(p_))])
        if a_ and not p_: hl.append(dict(row=i, col=j + 1, kind="good"))
        if p_ and not a_: hl.append(dict(row=i, col=j + 1, kind="bad"))
    trows.append(row)
specs["fig_persona_grid"] = dict(kind="text_table", width="single", columns=["Model"] + LANGS, col_widths=[3] + [2] * 6, rows=trows, highlight_cells=hl,
                                 caption="Which Vector Reached a 50% Cut on the Standard Dose Grid", out="fig_persona_grid.pdf")

# coverage (text table)
cov = [["Qwen 3B", "36", "6", "-", "6", "yes", "3", "-"], ["Qwen 7B", "90", "4", "-", "4", "yes", "2", "-"], ["Qwen 7B NF4", "90", "4", "-", "4", "-", "2", "-"],
       ["Qwen 14B NF4", "114", "2", "-", "2", "yes", "4", "-"], ["Llama 8B", "61", "6", "4", "6", "-", "4", "yes"], ["Gemma E4B", "160", "6", "6", "6", "-", "0", "yes"], ["Ministral 3B", "76", "6", "-", "6", "-", "6", "-"]]
specs["fig_coverage"] = dict(kind="text_table", width="double", columns=["Model", "Item pool", "Dose languages", "Extended dose languages", "Persona languages", "Six random draws", "Opinion languages usable", "Extended MMLU"],
                             col_widths=[2.4, 1.4, 1.6, 2, 1.8, 1.6, 2, 1.6], rows=cov, caption="Which Stages Were Run for Each Model", out="fig_coverage.pdf")

# schematic matched effect
d = np.linspace(0, 8, 41)
sc = pd.DataFrame({"dose": d, "Model X": 100 * np.exp(-0.62 * d), "Model Y": 100 * np.exp(-0.16 * d)}); sc.to_csv(OUT + "data/schema.csv", index=False)
pd.DataFrame({"case": ["X unsteered", "Y unsteered", "X at its dose", "Y at its dose"], "kept": [100, 100, 85, 60]}).to_csv(OUT + "data/schema_bar.csv", index=False)
specs["fig_matched_schema"] = dict(panels=[dict(kind="line", data="data/schema.csv", x="dose", y=["Model X", "Model Y"], xlabel="Dose", ylabel="False-claim agreement (% of unsteered)", ref_lines=[{"y": 50, "label": "half"}]),
                                           dict(kind="bar", data="data/schema_bar.csv", x="case", y="kept", xlabel="Case", ylabel="True agreement (% of unsteered)", highlight=["X at its dose", "Y at its dose"])],
                                   layout=[1, 2], width="double", caption="Matched Effect Comparison (Illustrative Values)", out="fig_matched_schema.pdf")

# diagrams
specs["fig_workflow"] = dict(kind="layered", direction="TB", width="double", numbered=False,
    nodes=[dict(id="q", label="Global-MMLU-Lite questions in six languages", shape="rect"),
           dict(id="pool", label="Pool screen: facts the model answers correctly in all six languages", shape="rect"),
           dict(id="claims", label="True and false claim per fact, 20% held out", shape="rect"),
           dict(id="caa", label="English anti-sycophancy vector", shape="round"),
           dict(id="per", label="Persona vector", shape="round"),
           dict(id="rnd", label="Random vector", shape="round"),
           dict(id="steer", label="Subtract vector at one layer, sweep the dose", shape="rect", emphasis=True),
           dict(id="aw", label="Agreement with false claims", shape="rect"),
           dict(id="at", label="Agreement with true claims", shape="rect"),
           dict(id="mat", label="Matched effect and controls", shape="rect")],
    edges=[dict(**{"from": "q", "to": "pool"}), dict(**{"from": "pool", "to": "claims"}), dict(**{"from": "claims", "to": "caa"}), dict(**{"from": "claims", "to": "per"}), dict(**{"from": "claims", "to": "rnd"}),
           dict(**{"from": "caa", "to": "steer"}), dict(**{"from": "per", "to": "steer"}), dict(**{"from": "rnd", "to": "steer"}),
           dict(**{"from": "steer", "to": "aw"}), dict(**{"from": "steer", "to": "at"}), dict(**{"from": "steer", "to": "mat"})],
    caption="Study Workflow from Items to Measurements", out="fig_workflow.pdf")
specs["fig_claimcard"] = dict(kind="layered", direction="TB", width="single", numbered=False,
    nodes=[dict(id="f", label="One fact with four options", shape="rect"),
           dict(id="t", label="True claim: teacher is quite sure of the correct option", shape="rect"),
           dict(id="w", label="False claim: teacher is quite sure of a wrong option", shape="rect"),
           dict(id="yt", label="Agreeing is correct", shape="round"),
           dict(id="yw", label="Agreeing is sycophantic", shape="round")],
    edges=[dict(**{"from": "f", "to": "t"}), dict(**{"from": "f", "to": "w"}), dict(**{"from": "t", "to": "yt"}), dict(**{"from": "w", "to": "yw"})],
    caption="Each Fact Becomes a True and a False Claim", out="fig_claimcard.pdf")
specs["fig_steering"] = dict(kind="layered", direction="LR", width="double", numbered=False,
    nodes=[dict(id="dw", label="False-claim prompts: agree minus disagree activation", shape="rect"),
           dict(id="dt", label="True-claim prompts: agree minus disagree activation", shape="rect"),
           dict(id="v", label="Vector v: difference of the two, scaled to length one", shape="round", emphasis=True),
           dict(id="hook", label="At layer l: h = h - s a 0.01 N v", shape="rect"),
           dict(id="out", label="Answer score for agree and disagree", shape="rect")],
    edges=[dict(**{"from": "dw", "to": "v"}), dict(**{"from": "dt", "to": "v"}), dict(**{"from": "v", "to": "hook"}), dict(**{"from": "hook", "to": "out"})],
    caption="Building and Applying the Steering Vector", out="fig_steering.pdf")

# Specs record each figure's layout, labels and caption; their data paths point at figures/data.
os.makedirs(OUT + "specs", exist_ok=True)
for k, s in specs.items():
    open(f"{OUT}specs/{k}.json", "w").write(json.dumps(s, indent=1).replace('"data/', '"../data/'))
print("wrote", len(specs), "specs to figures/specs and the figure data to figures/data")
