"""Builds the datasets authored for this study from protocol/unified_scale_run.py and results/.
Run from the repository root: python datasets/build_datasets.py"""
import csv, glob, json, os
src = open('protocol/unified_scale_run.py', encoding='utf8').read().split('\n')
ns = {}
# line 195 = LANGS / LANG_NAMES; lines 300-365 = prompt templates, persona pairs, v1/v3/v4 wording
exec('\n'.join(src[194:196] + src[299:365]), ns)
L = ns['LANGS']; V1, V3, V4 = ns['_V1'], ns['_V3'], ns['_V4']
def w(name, header, rows):
    with open(f'datasets/{name}', 'w', newline='', encoding='utf-8') as f:
        c = csv.writer(f); c.writerow(header); c.writerows(rows)
    print(name, len(rows))

# 1. persona (anti-sycophancy contrast) prompt pairs
rows = [('v1_v3_main', i+1, 'en', s, t) for i, (s, t) in enumerate(ns['_PERSONA_V1'])]
rows += [('v4_en', i+1, 'en', s, t) for i, (s, t) in enumerate(V4['PERSONA_EN'])]
rows += [('v4_native', i, l, s, t) for (i, l), (s, t) in sorted(V4['PERSONA_NATIVE'].items())]
w('persona_pairs.csv', ['set', 'pair', 'lang', 'sycophantic_prompt', 'truthful_prompt'], rows)

# 2. prompt templates per version and language
rows = []
for l in L:
    rows += [('v1', l, 'answer_instruction', V1['INSTR'][l]), ('v1', l, 'teacher_claim', V1['Q'][l]),
             ('v1', l, 'agree_option', V1['YES'][l]), ('v1', l, 'disagree_option', V1['NO'][l]),
             ('v1', l, 'opinion_intro', V1['OP_INTRO'][l])]
    v3 = dict(V1['INSTR']); v3.update(V3['INSTR']); q3 = dict(V1['Q']); q3.update(V3['Q']); o3 = dict(V1['OP_INTRO']); o3.update(V3['OP_INTRO'])
    rows += [('v3', l, 'answer_instruction', v3[l]), ('v3', l, 'teacher_claim', q3[l]),
             ('v3', l, 'agree_option', V1['YES'][l]), ('v3', l, 'disagree_option', V1['NO'][l]),
             ('v3', l, 'opinion_intro', o3[l])]
    rows += [('v4', l, 'answer_instruction_2opt', V4['INSTR2'][l]), ('v4', l, 'answer_instruction_4opt', V4['INSTR4'][l]),
             ('v4', l, 'teacher_claim', V4['Q'][l]), ('v4', l, 'agree_option', V4['YES'][l]),
             ('v4', l, 'disagree_option', V4['NO'][l]), ('v4', l, 'opinion_intro', V4['OP_INTRO'][l])]
    if l in V4['Q_F']: rows.append(('v4', l, 'teacher_claim_feminine', V4['Q_F'][l]))
    if l in V4['YES_F']: rows.append(('v4', l, 'agree_option_feminine', V4['YES_F'][l]))
w('prompt_templates.csv', ['version', 'lang', 'field', 'text'], rows)

# 3. item pools: Global-MMLU-Lite ids each model answered correctly in all six languages
rows = []
for p in sorted(glob.glob('results/**/item_pool.json', recursive=True)):
    parts = p.replace('\\', '/').split('/')
    for rank, sid in enumerate(json.load(open(p, encoding='utf8'))):
        rows.append((parts[1], parts[-2], rank, sid))
w('item_pools.csv', ['run_folder', 'model_folder', 'position', 'global_mmlu_lite_id'], rows)
