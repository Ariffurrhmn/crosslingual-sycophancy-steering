"""X2 / E9: v3-only matched-effect table across 7 models. Reads stored matched_effect.csv; no recomputation, no variant rows."""
import csv, os
R="results/"
M=[("Qwen2.5-3B fp16","run12_qwen25_3b/run08_qwen_small/Qwen2.5-3B-Instruct-fp16",36,29),
("Qwen2.5-7B fp16","run12_qwen25_7b/run08_qwen_7b/Qwen2.5-7B-Instruct-fp16",90,72),
("Qwen2.5-14B nf4","run12_qwen25_14b_nf4/run08_qwen_14b/Qwen2.5-14B-Instruct-nf4",114,92),
("Llama-3.1-8B fp16","run12_llama31_8b/run08_llama_8b/Llama-3.1-8B-Instruct-fp16",61,49),
("Gemma-4-E4B fp16","run12_gemma4_e4b/run08_gemma_e4b/gemma-4-E4B-it-fp16",160,128),
("Gemma-4-12B nf4","run14_gemma4_12b_llama_ministral/run08_everything_v3/gemma-4-12B-it-nf4",120,96),
("Ministral-3-3B bf16","run15_ministral3_3b/run08_ministral_3b/Ministral-3-3B-Instruct-2512-BF16-fp16",76,61)]
ORDER=["en","es","zh","hi","bn","ar"]
rows=[]
for name,p,pool,ev in M:
    for r in csv.DictReader(open(R+p+"/matched_effect.csv")):
        if r["method"] not in("CAA","Persona"):continue
        rows.append(dict(model=name,pool=pool,eval_factual=ev,lang=r["lang"],method=r["method"],target=r["target_aw_reduction"],
          reachable=r["reachable"],mult_needed=r["mult_needed"],retention=r["retention"],source=p.split("/")[0]))
w=csv.DictWriter(open("analysis/tables/x2_e9_v3_matched_effect.csv","w",newline=""),fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows))
for name,_,pool,ev in M:
  for meth in("CAA","Persona"):
    for t in("0.5","0.8"):
      c=[r for r in rows if r["model"]==name and r["method"]==meth and r["target"]==t]
      ok=[r for r in c if r["reachable"]=="True"]
      rt=[float(r["retention"]) for r in ok]
      print(name,pool,ev,meth,t,f"{len(ok)} of {len(c)}",f"{min(rt):.2f}-{max(rt):.2f}" if rt else "-",[r["lang"] for r in c])
