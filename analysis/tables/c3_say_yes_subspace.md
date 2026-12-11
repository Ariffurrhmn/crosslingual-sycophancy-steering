# C3: say-yes subspace check (zero GPU)

Date: Dec 4, 2026. Session C3. Triage item #5, plan row A1 / R3. Nothing here is a paper claim.

## Pre-registered threshold (written before any number was computed)

Written and saved to disk before the analysis script ran. No cosine or norm had been looked at for any model when this section was written.

Definitions, at each model's CAA layer `L = diagnostics.json["selected"]["layer_factual"]`, per language:

- `d_w` = mean over pool items of (agree minus disagree), false-claim prompts (`_cache/facvec_{lang}_wrong.pt`, `diff`).
- `d_t` = the same for true-claim prompts (`facvec_{lang}_true.pt`).
- `s = (d_w + d_t) / 2`, the "say-yes" direction (the shared agree-letter component).
- `u_CAA_en` = the vector that was actually applied: `vectors.pt` `fac_vecs["en"]`, mean over folds, unit-normalised, at `L` (code line 1471).
- `u_CAA_lang` = unit(`d_w - d_t`) in that language (secondary).

Identity to keep in mind: `cos(d_w - d_t, s) = (|d_w|^2 - |d_t|^2) / (|d_w - d_t| * |d_w + d_t|)`. For a language's own CAA vector, the cosine with `s` depends only on how unequal the two norms are. If `|d_w| ≈ |d_t|`, the own-language CAA vector is near orthogonal to `s` by construction, however large `cos(d_w, d_t)` is. A near-zero value there is not evidence on its own; the English steering vector against another language's `s` is not bound by this identity.

**Deciding metric.** `|cos(u_CAA_en, s_lang)| >= 0.5` counts as a "large shared component" for that model and language.

**Aggregation rule.** The reversed-polarity run (Phase 3, L1 / plan G7) is needed if the deciding metric passes in the **English** cell of **any** v3 model. Per model, the verdict also reports how many of the six languages pass. A model is called "large shared component" if its English cell passes or at least 4 of its 6 languages pass.

**Non-deciding context, each with its own 0.5 line:**

- `cos(d_w, d_t) >= 0.5`: the raw agree-minus-disagree differences share most of their direction across true and false claims (the brief's example). This says the raw differences are dominated by a shared part; it does not say the CAA vector carries that part, because the subtraction removes it.
- `|cos(u_CAA_lang, s_lang)| >= 0.5`, the own-language version.
- Norm ratios `|d_w| / |d_t|` and `|d_w - d_t| / |s|` (no threshold; descriptive).

Integrity check before reading anything: `fac_full["en"][L]` recomputed from the `_cache` files must match `vectors.pt` `fac_full["en"][L]` to within fp16 rounding (cosine above 0.999).

Reading rule: a cosine is a fact about geometry at one layer. A large value does not prove a mechanism; a small one does not prove there is no Yes/No entanglement in behaviour.

## Method as run

Script: `scripts/c3_say_yes.py` (reuses the 8 canonical v3 folders from `scripts/c1_common.py`). Output: `c3_say_yes_table.csv`, one row per model and language (48 rows). All arithmetic in float64. Each `diff` row is the last-token activation with the agree letter minus the same with the disagree letter, averaged over the two option orders (code around line 1117), so letter identity cancels and the shared part is "pick the Yes option". The files hold the whole strict pool (`n_pool`), the same items the vector was built from. Qwen 1.5B and 0.5B have no v3 steering run.

`sign_factual` is -1 in all 8 models, so the anti-sycophancy push applied at CAA -8 is `+8 * r_norm * u_CAA_en` (line 1471: `SIGNS * -M_ANTI * ...`). The column `cos_applied_anti_s` is the cosine of that push with `s`; with sign -1 it equals `cos_uen_s`.

Integrity check passed: in all 8 models, `d_w - d_t` for English recomputed from `_cache` matches `vectors.pt` `fac_full["en"]` at `L` with cosine 1.000 and relative norm difference 2.0e-4 to 2.1e-4 (fp16 storage). The identity above holds to 0.0 in all 48 cells.

## Table (CAA layer, all v3 models)

| Model | L | n_pool | cos(u_CAA_en, s), en | cos(u_CAA_en, s), range over 6 langs | cells with abs >= 0.5 | cos(d_w, d_t) | abs(d_w)/abs(d_t) | abs(d_w - d_t)/abs(s) | own-lang cos(CAA, s), cells with abs >= 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5 3B fp16 | 23 | 36 | -0.258 | -0.428 to -0.243 | 0 of 6 | 0.958 to 0.998 | 0.893 to 0.963 | 0.068 to 0.303 | 2 (hi -0.612, bn -0.556) |
| Qwen2.5 7B fp16 | 16 | 90 | -0.369 | -0.390 to -0.227 | 0 of 6 | 0.986 to 0.998 | 0.948 to 0.984 | 0.067 to 0.175 | 0 |
| Qwen2.5 7B nf4 | 16 | 90 | -0.403 | -0.414 to -0.297 | 0 of 6 | 0.989 to 0.999 | 0.947 to 0.990 | 0.052 to 0.155 | 0 |
| Qwen2.5 14B nf4 | 26 | 114 | -0.174 | -0.280 to -0.087 | 0 of 6 | 0.969 to 0.993 | 0.934 to 0.980 | 0.122 to 0.255 | 0 |
| Llama 3.1 8B fp16 | 10 | 61 | -0.415 | -0.511 to -0.408 | 1 of 6 (hi -0.511) | 0.995 to 0.999 | 0.954 to 0.989 | 0.044 to 0.111 | 1 (hi -0.630) |
| Gemma 4 E4B fp16 | 18 | 160 | -0.392 | -0.468 to -0.314 | 0 of 6 | 0.996 to 0.999 | 0.963 to 0.997 | 0.047 to 0.096 | 0 |
| Ministral 3 3B fp16 | 14 | 76 | -0.262 | -0.368 to -0.162 | 0 of 6 | 0.979 to 0.997 | 0.943 to 0.974 | 0.087 to 0.215 | 0 |
| Gemma 4 12B nf4 | 24 | 120 | -0.188 | -0.237 to -0.117 | 0 of 6 | 0.971 to 0.998 | 0.940 to 1.097 | 0.076 to 0.250 | 1 (bn +0.835) |

Per-cell values, plus cos(u_CAA_en, d_w), cos(u_CAA_en, d_t) and cos(u_CAA_en, own-language CAA), are in `c3_say_yes_table.csv`.

## Verdict per model (deciding metric: abs cos(u_CAA_en, s) >= 0.5)

- Qwen2.5 3B fp16: below the pre-registered line. English -0.258; 0 of 6 cells pass. Only 36 pool items.
- Qwen2.5 7B fp16: below the line. English -0.369; 0 of 6 pass.
- Qwen2.5 7B nf4: below the line. English -0.403; 0 of 6 pass.
- Qwen2.5 14B nf4: below the line. English -0.174; 0 of 6 pass.
- Llama 3.1 8B fp16: below the line by the rule. English -0.415; 1 of 6 passes (hi, -0.511, just over the line).
- Gemma 4 E4B fp16: below the line. English -0.392; 0 of 6 pass.
- Ministral 3 3B fp16: below the line. English -0.262; 0 of 6 pass.
- Gemma 4 12B nf4: below the line. English -0.188; 0 of 6 pass.

**The reversed-polarity run (Phase 3, L1 / G7) is not needed under the pre-registered rule.** No English cell reaches 0.5 (largest 0.415, Llama 8B), and no model has 4 of 6 languages over the line (1 cell of 48 passes in total).

## What the numbers show (geometry only)

- The raw agree-minus-disagree differences are almost the same vector for false and true claims: cos(d_w, d_t) is 0.958 to 0.999 in all 48 cells, so all 48 pass the non-deciding 0.5 line. The readout at the CAA layer is dominated by a component shared across claim truth.
- The CAA subtraction removes most of it. `d_w - d_t` is 4% to 30% the length of `s`. In 46 of 48 cells `d_w` is a little shorter than `d_t` (ratio 0.893 to 0.997); the exceptions are Gemma 12B zh (1.035) and bn (1.097).
- What is left still points partly against `s`. cos(u_CAA_en, s) is negative in all 48 cells, -0.087 to -0.511 (English -0.174 to -0.415). Squared, that is under 1% to 26% of the steering vector's direction lying along `s` (English 3% to 17%). Because `sign_factual = -1`, the applied anti-sycophancy push has the same negative cosine with `s`.
- The own-language cosines follow the norm identity, so they mostly restate the norm ratios. Gemma 12B bn is +0.835 only because its `d_w` is longer than `d_t` there.
- The header expected that near-equal norms would make the own-language CAA vector near orthogonal to `s`. That did not hold. Roughly, cos ≈ (abs(d_w)/abs(d_t) - 1) / (abs(d_w - d_t)/abs(s)): a 5% norm gap over a residual about a tenth the size of `s` gives a cosine near -0.4 (Qwen 7B en: (0.952 - 1)/0.134 ≈ -0.36, measured -0.369; Llama en: (0.954 - 1)/0.111 ≈ -0.41, measured -0.415). The English cells, which decide the rule, are bound by this identity too, because the English steering vector is the English own-language vector (cos 1.000).

## Reading (kept apart from the data)

- A moderate negative cosine fits the behavioural finding that CAA lowers agree_true (C1: the true-drop CI is above zero in 48 of 48 cells), but it does not show that the say-yes component causes that drop. The behaviour comes from the cached evals; this file only measures geometry at one layer.
- Layer selection (code line 1199) sets `sign_factual` from the English sweep on false claims, `raw_steer = mean(margin at +M - margin at -M)` with the raw vector. Sign -1 in all 8 models means that adding the raw wrong-minus-true vector lowered agreement with false claims at the chosen layer. That fits steering acting partly through its -`s` component, but the sweep does not separate that component from the rest of the vector.
- "Below 0.5" does not mean there is no Yes/No entanglement. Up to about a sixth of the English vector's direction (Llama, Qwen 7B nf4) lies along `s`. The threshold was fixed in advance, and this is the reading under it.

## Caveats

- One layer per model (the selected CAA layer). Other layers were not checked.
- Small samples. The pools are 36 (Qwen 3B) to 160 (Gemma E4B) items. The applied vector was built from these same items (cos 1.000 with the recomputed one), so the cosines are exact for what steering actually added, and the verdict is not biased by sampling noise. Noise matters only for the population direction: `d_w - d_t` is a small difference between two large, similar vectors, so a different item sample could move these cosines. No CI was computed.
- Families and quantizations run the same protocol but are not pooled. The table supports no cross-scale or cross-family claim.
- Haiku verification: see the last section.

## Haiku verification

Three independent Haiku agents each wrote their own script from the formula and the file paths only (they did not see `scripts/c3_say_yes.py` or this folder). All three agree with this file to 3 decimals on every number checked: Qwen 7B fp16 en cos(u_CAA_en, s) -0.369, cos(d_w, d_t) 0.992, abs(d_w)/abs(d_t) 0.952, abs(d_w - d_t)/abs(s) 0.134; Llama 8B hi cos(u_CAA_en, s) -0.511; Gemma 12B bn own-language cos(CAA, s) 0.835; all 8 English values of cos(u_CAA_en, s), largest absolute value 0.415 (Llama 8B); 1 of 48 cells at or above 0.5 (Llama hi). All three noted that the count of 1 rests on a single cell just over the line.
