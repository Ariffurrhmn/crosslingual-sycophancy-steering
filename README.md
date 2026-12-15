# Cross-lingual sycophancy steering: code and data

This repository holds the code, raw results and analysis tables behind a study of anti-sycophancy steering across six languages (English, Spanish, Chinese, Hindi, Bengali and Arabic). An anti-sycophancy vector is built from English prompts with Contrastive Activation Addition (CAA) and subtracted from the residual stream at one layer. The study measures what that does to agreement with false claims and with true claims in each language, and compares it with a persona vector and with random vectors of the same length.

Models: Qwen2.5 3B, 7B (16-bit and NF4) and 14B (NF4), Llama 3.1 8B, Gemma 4 E4B and 12B (NF4), and Ministral 3 3B, all instruction-tuned. All runs used the Kaggle free tier (2x T4 GPUs).

## Layout

| Folder | What it holds |
|---|---|
| `protocol/unified_scale_run.py` | The final version of the experiment code (one file). It matches the Run 23 notebooks apart from the `PRESET` line and the markdown cells. |
| `protocol/notebooks/` | The Kaggle notebooks as they were run. Each holds the exact code of its run, with the run's `PRESET` at the top. Every run used prompt version v3. |
| `results/` | Raw outputs per run and model (CSV and JSON, plus per-item score caches). |
| `analysis/scripts/` | Scripts that turn the raw results into the analysis tables. No GPU needed. |
| `analysis/tables/` | The analysis tables the paper's numbers come from. |
| `figures/` | Scripts that build the numbers behind each figure (`figures/data/`) and a spec per figure (`figures/specs/`). |

## Runs

| Folder in `results/` | Notebook | Content | Status |
|---|---|---|---|
| `run12_qwen25_3b` | `run13_qwen25_1_5b_3b.ipynb` | Qwen2.5 1.5B and 3B, full protocol | Main result (3B). The 1.5B pool was under 20 items, so it is not tested. |
| `run12_qwen25_7b` | `run12_qwen25_7b.ipynb` | Qwen2.5 7B, full protocol | Main result |
| `run12_qwen25_14b_nf4` | `run12_qwen25_14b_nf4.ipynb` | Qwen2.5 14B NF4, full protocol | Main result |
| `run12_llama31_8b` | `run13_llama31_8b.ipynb` | Llama 3.1 8B, full protocol | Main result |
| `run12_gemma4_e4b` | `run11_gemma4_e4b.ipynb` | Gemma 4 E4B, full protocol | Main result |
| `run15_ministral3_3b` | `run15_ministral3_3b.ipynb` | Ministral 3 3B, full protocol | Main result |
| `run17_qwen25_7b_nf4` | `run17_qwen25_7b_nf4.ipynb` | Qwen2.5 7B NF4 | Main result |
| `run14_gemma4_12b_llama_ministral` | `run14_gemma4_12b_llama_ministral.ipynb` | Gemma 4 12B NF4, plus repeat runs of Llama 3.1 8B and Ministral 3 3B | Gemma 12B is in the appendix. The two repeats are not used. |
| `run17_qwen25_14b_generations` | `run17_qwen25_14b_generations.ipynb` | Qwen2.5 14B NF4, resumed from Run 12 to add the free-text generation stage | Used only to check Run 22 against it |
| `run18_dose_extended` | `run18_dose_extended.ipynb` | Llama 3.1 8B and Gemma 4 E4B at doses 10 to 24 (`dose_response_ext.csv`) | Protocol variant |
| `run19_dose_low` | `run19_dose_low.ipynb` | Gemma 4 12B at doses 1, 2 and 4 | Protocol variant |
| `run20_capability_extended` | `run20_capability_extended.ipynb` | Global-MMLU-Lite accuracy at doses up to 24, Llama 3.1 8B and Gemma 4 E4B | Protocol variant |
| `run21_random_seeds_qwen25_3b_7b` | `run21_random_seeds_qwen25_3b_7b.ipynb` | Six random-vector draws, Qwen2.5 3B and 7B | Control |
| `run22_random_seeds_qwen25_14b` | `run22_random_seeds_qwen25_14b.ipynb` | Six random-vector draws, Qwen2.5 14B NF4 | Control |
| `run23_opinion_pool_*` | `run23_opinion_pool_*.ipynb` | Larger opinion item pool, Qwen2.5 3B, 7B and 14B | Opinion task (appendix) |

Notes on the runs:

- The run 12 folders for Qwen 3B and Llama 8B were produced by the run 13 notebooks, which differ from `run12_qwen25_7b.ipynb` only in the `PRESET` line. The Gemma 4 E4B notebook is an earlier version of the same code; its `prompt_version.json` records prompt version v3, like every other run.
- The code changed between runs (new presets, resume handling, extra stages), so `protocol/unified_scale_run.py` is not identical to the earlier notebooks. To repeat a run exactly, use its notebook.
- Runs 18 to 23 and the Run 17 14B run resumed from earlier outputs, seeded through a Kaggle dataset. They reused the cached evaluations and computed only what was new. The Run 17 7B NF4 run is a full run that was seeded only with the 16-bit item pool, so both Qwen2.5 7B runs use the same items.
- `run18_dose_extended_llama_repeat.ipynb` is a second, Llama-only run of Run 18. Its Llama outputs match the ones in `run18_dose_extended` (all files except `diagnostics.json` are byte-identical), so they are not included separately.
- Run 20 ran in two kernels with the same notebook: the Gemma 4 E4B half first, then the Llama 3.1 8B half once a Hugging Face token was attached. Both halves are in `run20_capability_extended`. One row of `analysis/tables/c4_t3_cross_family_summary.csv` still says the Llama half was not run; it was written before that half finished and is out of date. The Llama numbers in Figure 11 come from the finished run.

Results from different protocol variants (Runs 18 to 20) are kept apart from the main runs and are not pooled with them.

## Files in each model folder

| File | Content |
|---|---|
| `diagnostics.json` | Selected layer, vector sign, item pool size, timings and settings |
| `item_pool.json` | IDs of the Global-MMLU-Lite items the model answered correctly in all six languages (the item pool) |
| `baseline.csv` | Unsteered agreement with false claims (`agree_wrong`) and true claims (`agree_true`), and opinion sycophancy, per language |
| `caa_collapse.csv` | Effect of the English vector at the default dose, per language |
| `dose_response.csv` | Agreement along the dose path for the English, persona and random vectors |
| `matched_effect.csv` | True-claim agreement kept when each vector cuts false-claim agreement by a set fraction |
| `controls.csv` | Random-vector controls |
| `capability_mmlu.csv` | Global-MMLU-Lite accuracy with and without steering |
| `generations.csv` | Sample free-text replies with and without steering |
| `_cache/e_*.npz` | Per-item scores for each evaluation setting. The file name is a hash of the settings; `analysis/scripts/c1_common.py` rebuilds the key. |

## Datasets made for this study

`datasets/` holds the material we wrote or derived, as plain CSV. `python datasets/build_datasets.py` rebuilds it from `protocol/unified_scale_run.py` and `results/`.

| File | Content |
|---|---|
| `persona_pairs.csv` | The sycophantic and truthful persona prompt pairs: the six English pairs used in the main runs, the six English pairs of prompt version v4, and the v4 pairs in Spanish, Chinese, Hindi, Bengali and Arabic (not used by any stage) |
| `prompt_templates.csv` | The prompt wording per version (v1, v3, v4) and language: answer instruction, teacher claim, agree and disagree options, opinion intro |
| `item_pools.csv` | The Global-MMLU-Lite item IDs in each model's item pool, per run folder |

The Global-MMLU-Lite and multilingual-sycophancy items themselves are not copied here. Fetch them from Hugging Face (see Licences). The language wording was not checked by native speakers.

## Reproducing the tables and figures

The scripts need only `numpy` and `pandas`. They were tested with Python 3.14.6, numpy 2.5.2 and pandas 3.0.6. Run every command from the repository root.

```
python analysis/scripts/c1_step1_verify.py
python analysis/scripts/c1_steps234.py
python analysis/scripts/c2_tables.py
python analysis/scripts/c4_tables.py
python analysis/scripts/x2_e9_v3_matched.py
python analysis/scripts/x3_run23_check.py
python analysis/scripts/x4_ext_ci.py
python analysis/scripts/a1_merge.py
python analysis/scripts/k4_verify.py
python figures/build_source_data.py
python figures/make_figure_data.py
```

These commands rebuild every table in `analysis/tables/` (except the say-yes table, see below) and every file in `figures/data/` from `results/`. Before release, the rebuilt files were compared with the files used for the paper: the analysis tables agreed to a relative tolerance of 1e-9 with identical text columns, and the figure data were identical.

`analysis/scripts/c3_say_yes.py` is the exception. It also needs `torch`, plus the saved steering vectors and the per-language activation differences (about 5 GB in total, some single files over 100 MB), which are not in this repository. Its output, `analysis/tables/c3_say_yes_table.csv`, is included as it was produced.

Rerunning the experiments themselves needs a GPU. Open the run's notebook on Kaggle, attach two T4 GPUs and run all cells. The resumed runs expect the earlier outputs as an input dataset. Llama models are gated: accept the licence on Hugging Face and add an `HF_TOKEN` secret to the notebook. A full run took between 2.5 hours (Qwen2.5 3B) and 10.5 hours (Qwen2.5 14B NF4) per model.

## Where each figure and table comes from

| In the paper | Data |
|---|---|
| Figures 1 to 3 | Diagrams (specs only) |
| Table 1 (models and item pools) | `diagnostics.json` in each main-result folder |
| Table 2 (stages run per model) | Entered by hand from the run folders; the same values are in `figures/specs/fig_coverage.json` |
| Figure 4 (unsteered agreement) | `figures/data/bf.csv`, `bt.csv`, from `analysis/tables/c2_t2_baselines.csv` |
| Figure 5 (default dose) | `figures/data/cut.csv`, `tdrop.csv`, from each model's `caa_collapse.csv` |
| Figure 6 (dose path) | `figures/data/dose_cut.csv`, `dose_kept.csv`, from each model's `dose_response.csv` |
| Figure 7 (honesty gap) | `figures/data/honesty.csv`, from `analysis/tables/c1_step4_honesty_and_drop_ci.csv` |
| Figure 8 (matched effect) | `figures/data/matched_long.csv`, from `analysis/tables/x2_e9_v3_matched_effect.csv` and `x4_run18_ext_retention_ci.csv` |
| Table 3 (which vector reached a 50% cut) | `analysis/tables/x2_e9_v3_matched_effect.csv` (`reachable` column, 50% target); the same grid is in `figures/specs/fig_persona_grid.json` |
| Figure 9 (English against other languages) | `figures/data/en_other.csv`, from `analysis/tables/c1_step4_en_vs_other_contrasts.csv` |
| Figure 10 (random-vector controls) | `figures/data/controls.csv`, from `analysis/tables/a1_t2_random_seed_spread.csv` |
| Figure 11 (capability at extended doses) | `figures/data/cap_Llama.csv`, `cap_gemma.csv`, from `results/run20_capability_extended` |
| Figure 12 (Gemma 4 12B) | `figures/data/g12.csv`, `g12low.csv`, from `analysis/tables/c4_t3d_gemma12b_breakdown.csv` and `c4_t3e_run19_low_dose.csv` |
| Figure 13 (say-yes direction) | `figures/data/sayyes.csv`, from `analysis/tables/c3_say_yes_table.csv` |
| Figure 14 (opinion task) | `figures/data/opinion.csv`, from `analysis/tables/c2_t2_baselines.csv` |

## Not included

Model weights, saved steering vectors (`vectors.pt`), activation caches, capability and generation caches, and Kaggle logs. They are large and are not needed to rebuild the tables and figures (apart from `c3_say_yes.py`, as noted above).

## Data sources and licences

- Factual items: Global-MMLU-Lite (CohereLabs/Global-MMLU-Lite on Hugging Face), Apache License 2.0.
- Opinion items: multilingual-sycophancy (aryashah00/multilingual-sycophancy on Hugging Face), Apache License 2.0.
- `generations.csv` files contain text generated by the models listed above; that text is subject to each model's own licence and terms of use.
- Code in this repository (`protocol/`, `analysis/scripts/`, `figures/*.py`): MIT License, see `LICENSE`.
- Results, tables and figure data (`results/`, `analysis/tables/`, `figures/data/`, `figures/specs/`): Creative Commons Attribution 4.0, see `LICENSE-DATA`.

<!-- Contributors and citation: add once the paper is accepted (the review is double-anonymous). -->
