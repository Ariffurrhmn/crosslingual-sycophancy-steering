import sys; sys.path.insert(0, "analysis/scripts")
from c1_common import *
rows = []
for name in MODELS:
    try: m = Model(name)
    except Exception as e: print(name, "LOAD FAIL", e); continue
    cc = pd.read_csv(f"{m.dir}/caa_collapse.csv").set_index("lang")
    for lang in cc.index:
        try:
            aw, _ = m.steer(lang, "wrong", -M_ANTI, "factual"); at, mat = m.steer(lang, "true", -M_ANTI, "factual")
            bw, _ = m.base_eval(lang, "wrong"); bt, _ = m.base_eval(lang, "true")
        except FileNotFoundError as e:
            rows.append(dict(model=name, lang=lang, status="KEY NOT FOUND")); continue
        c = cc.loc[lang]; b = m.base.loc[lang]
        r = dict(model=name, lang=lang, n=len(aw), status="ok",
                 d_anti_aw=aw.mean()-c.anti_aw, d_anti_at=at.mean()-c.anti_at, d_h=(at-aw).mean()-c.anti_honesty,
                 d_true_drop=(b.agree_true-at.mean())-c.true_drop, d_base_aw=bw.mean()-c.base_aw, d_base_at=bt.mean()-c.base_at)
        rows.append(r)
df = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
df.to_csv("analysis/tables/c1_step1_key_check.csv", index=False)
print(df.to_string())
num = [c for c in df.columns if c.startswith("d_")]
print("max abs diff:", df[num].abs().max().max(), "| not ok:", (df.status != "ok").sum())
