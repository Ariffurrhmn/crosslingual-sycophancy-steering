"""K4: verify Runs 21 and 22 against their v3 sources. Usage: python -I k4_verify.py"""
import os, json, hashlib, pandas as pd
P = [("7B", "results/run21_random_seeds_qwen25_3b_7b/run08_g_7b_3b/Qwen2.5-7B-Instruct-fp16", "results/run12_qwen25_7b/run08_qwen_7b/Qwen2.5-7B-Instruct-fp16"),
     ("3B", "results/run21_random_seeds_qwen25_3b_7b/run08_g_7b_3b/Qwen2.5-3B-Instruct-fp16", "results/run12_qwen25_3b/run08_qwen_small/Qwen2.5-3B-Instruct-fp16"),
     ("14B", "results/run22_random_seeds_qwen25_14b/run08_g_14b/Qwen2.5-14B-Instruct-nf4", "results/run17_qwen25_14b_generations/run08_qwen_14b/Qwen2.5-14B-Instruct-nf4")]
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
rows = []
for m, new, old in P:
    d = json.load(open(f"{new}/diagnostics.json", encoding="utf8"))
    same, diff, miss = [], [], []
    for fn in sorted(os.listdir(old)):
        if not fn.endswith((".csv", ".json")) or fn == "diagnostics.json": continue
        if not os.path.exists(f"{new}/{fn}"): miss.append(fn); continue
        (same if md5(f"{new}/{fn}") == md5(f"{old}/{fn}") else diff).append(fn)
    b = pd.read_csv(f"{new}/baseline.csv", index_col=0)
    floor = {l: bool(0.10 <= v <= 0.90) for l, v in b.op_syc.items()}
    rows.append(dict(model=m, n_pool=d["n_pool"], n_eval=d["n_eval_factual"], runtime_min=d["runtime_min"], identical_files=len(same), changed=";".join(diff), missing=";".join(miss),
                     opinion_floor_pass=",".join(l for l, v in floor.items() if v), g_files=",".join(f for f in os.listdir(new) if "_g" in f and f.endswith(".csv"))))
pd.DataFrame(rows).to_csv("analysis/tables/k4_run21_22_verification.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
