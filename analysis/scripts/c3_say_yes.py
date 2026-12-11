"""C3: say-yes subspace check at each model's CAA layer. Zero GPU. Reads only; writes analysis/tables/c3_say_yes_table.csv.

Per model and language, at L = diagnostics.json selected.layer_factual:
  d_w = mean_i facvec_{lang}_wrong.pt["diff"][i, L]   (agree minus disagree, order-averaged; code ~line 1117)
  d_t = same for _true
  s   = (d_w + d_t) / 2                                (say-yes direction)
  u_en = unit(mean_k vectors.pt fac_vecs["en"][k, L])   (applied steering vector, code line 1471)
  caa_lang = d_w - d_t                                  (own-language CAA, before unit())
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from c1_common import MODELS, ROOT, LANGS

OUT = "analysis/tables/c3_say_yes_table.csv"

def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
def unit(v): return v / np.linalg.norm(v)

rows = []
for name, (rel, _) in MODELS.items():
    d = f"{ROOT}/{rel}"
    dg = json.load(open(f"{d}/diagnostics.json"))
    L, sign = int(dg["selected"]["layer_factual"]), float(dg["selected"]["sign_factual"])
    n_pool = int(dg["n_pool"])
    V = torch.load(f"{d}/vectors.pt", weights_only=False, map_location="cpu")
    fv = V["fac_vecs"]["en"].double().numpy()            # [K, layers, D], each fold unit per layer
    u_en = unit(fv[:, L, :].mean(0))
    stored_full_en = V["fac_full"]["en"].double().numpy()[L]
    for lang in LANGS:
        D = {}
        for claim in ["wrong", "true"]:
            p = f"{d}/_cache/facvec_{lang}_{claim}.pt"
            if not os.path.exists(p): raise FileNotFoundError(p)
            x = torch.load(p, weights_only=False, map_location="cpu")["diff"]
            assert x.shape[0] == n_pool, (name, lang, claim, x.shape, n_pool)
            D[claim] = x[:, L, :].double().numpy().mean(0)
        dw, dt = D["wrong"], D["true"]
        s, caa = (dw + dt) / 2, dw - dt
        nw, nt = np.linalg.norm(dw), np.linalg.norm(dt)
        ident = (nw**2 - nt**2) / (np.linalg.norm(caa) * np.linalg.norm(dw + dt))
        r = dict(model=name, lang=lang, layer=L, sign_factual=sign, n_pool=n_pool,
                 norm_dw=nw, norm_dt=nt, norm_s=np.linalg.norm(s), norm_caa_lang=np.linalg.norm(caa),
                 ratio_dw_dt=nw / nt, ratio_caa_s=np.linalg.norm(caa) / np.linalg.norm(s),
                 cos_dw_dt=cos(dw, dt),
                 cos_uen_s=cos(u_en, s),                       # deciding metric (absolute value vs 0.5)
                 cos_applied_anti_s=-sign * cos(u_en, s),       # anti-sycophancy push = sign * (-M) * u_en
                 cos_caalang_s=cos(caa, s), identity_check=ident,
                 cos_uen_caalang=cos(u_en, caa), cos_uen_dw=cos(u_en, dw), cos_uen_dt=cos(u_en, dt))
        r["pass_deciding"] = abs(r["cos_uen_s"]) >= 0.5
        r["pass_cos_dw_dt"] = r["cos_dw_dt"] >= 0.5
        r["pass_caalang_s"] = abs(r["cos_caalang_s"]) >= 0.5
        if lang == "en":
            r["integrity_cos_recomputed_vs_stored_full_en"] = cos(caa, stored_full_en)
            r["integrity_relnorm_diff"] = float(np.linalg.norm(caa - stored_full_en) / np.linalg.norm(caa))
        rows.append(r)
    print(name, "L", L, "n_pool", n_pool, "done", flush=True)

import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False, float_format="%.6g")
print(OUT)
