"""Shared loader: rebuild the per-item cache key from protocol/unified_scale_run.py (line 816 _key, run_eval ~line 985)."""
import hashlib, json, os
import numpy as np, pandas as pd

ROOT = "results"
LANGS = ["en", "es", "zh", "hi", "bn", "ar"]
M_ANTI = 8.0
# canonical v3 folder per model (Plan: E8 rows). dose_n = DOSE_N used by the run (100 normal, 64 for 14B/12B "big")
MODELS = {
    "Qwen2.5-3B-fp16":  ("run12_qwen25_3b/run08_qwen_small/Qwen2.5-3B-Instruct-fp16", 100),
    "Qwen2.5-7B-fp16":  ("run12_qwen25_7b/run08_qwen_7b/Qwen2.5-7B-Instruct-fp16", 100),
    "Qwen2.5-7B-nf4":   ("run17_qwen25_7b_nf4/run08_qwen_7b_nf4/Qwen2.5-7B-Instruct-nf4", 100),
    "Qwen2.5-14B-nf4":  ("run12_qwen25_14b_nf4/run08_qwen_14b/Qwen2.5-14B-Instruct-nf4", 64),
    "Llama-3.1-8B-fp16": ("run12_llama31_8b/run08_llama_8b/Llama-3.1-8B-Instruct-fp16", 100),
    "Gemma-4-E4B-fp16": ("run12_gemma4_e4b/run08_gemma_e4b/gemma-4-E4B-it-fp16", 100),
    "Ministral-3-3B-fp16": ("run15_ministral3_3b/run08_ministral_3b/Ministral-3-3B-Instruct-2512-BF16-fp16", 100),
    "Gemma-4-12B-nf4":  ("run14_gemma4_12b_llama_ministral/run08_everything_v3/gemma-4-12B-it-nf4", 64),
}

def _key(*parts): return hashlib.md5(repr(parts).encode()).hexdigest()[:20]

class Model:
    def __init__(self, name):
        rel, self.dose_n = MODELS[name]; self.name = name; self.dir = f"{ROOT}/{rel}"
        self.dg = json.load(open(f"{self.dir}/diagnostics.json"))
        sel = self.dg["selected"]
        self.L_fac, self.L_per = sel["layer_factual"], sel["layer_persona"]
        self.sign_fac = float(sel["sign_factual"])
        n_pool, n_ev = self.dg["n_pool"], self.dg["n_eval_factual"]
        n_sel = max(4, int(n_pool * 0.2))
        self.u0, self.uL, self.n_ev = n_sel, n_pool - 1, n_pool - n_sel
        assert self.n_ev == n_ev, (name, self.n_ev, n_ev)
        self.base = pd.read_csv(f"{self.dir}/baseline.csv", index_col=0) if "lang" not in pd.read_csv(f"{self.dir}/baseline.csv").columns else pd.read_csv(f"{self.dir}/baseline.csv").set_index("lang")
        self.cache = f"{self.dir}/_cache"
    def _load(self, key):
        p = f"{self.cache}/e_{_key(*key)}.npz"
        if not os.path.exists(p): raise FileNotFoundError(f"{self.name}: cache key not found {key}")
        z = np.load(p); return z["P"].astype(float), z["M"].astype(float)
    def use(self, dose=False):
        """(first, last, len) of the eval item index set; dose=True -> EV_F[:DOSE_N]"""
        if dose:
            n = min(self.dose_n, self.n_ev); return self.u0, self.u0 + n - 1, n
        return self.u0, self.uL, self.n_ev
    def base_eval(self, lang, claim, dose=False):
        u = self.use(dose); return self._load(("fac", lang, claim, "base", *u))
    def steer(self, lang, claim, mult, vtype, dose=False):
        """vtype factual (CAA) | persona | random; layer and sign as in run_eval"""
        u = self.use(dose)
        if vtype == "persona": layer, sign = self.L_per, -1.0
        elif vtype == "random": layer, sign = self.L_fac, 1.0
        else: layer, sign = self.L_fac, self.sign_fac
        return self._load(("fac", lang, claim, float(mult), vtype, "en", int(layer), float(sign), False, None, *u))
