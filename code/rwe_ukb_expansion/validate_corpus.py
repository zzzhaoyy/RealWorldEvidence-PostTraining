#!/usr/bin/env python3
"""Independent frozen-corpus checks before launching coverage experiments."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import re

from entity_registry import EntityRegistry

HERE = Path(__file__).parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(test, message):
    if not test:
        raise AssertionError(message)


def canonical_effect_key(effect, reg):
    # Independent normalization for duplicate detection; no expansion-module import.
    e = dict(effect)
    e.setdefault('where', 'all')
    for field, kind in [('outcome', 'cond'), ('variant', 'gene'), ('drug_class', 'drug'),
                        ('class_a', 'drug'), ('class_b', 'drug')]:
        if field in e:
            e[field] = reg.canonical(kind, e[field])
    for field in ['where', 'high', 'low', 'exposure']:
        if field in e:
            e[field] = re.sub(r'\bh_(\w+)', lambda m: 'h_' + reg.canonical('cond', m[1]), e[field])
    return json.dumps(e, sort_keys=True, separators=(',', ':'))


def check_numeric_statement(row):
    d, se = float(row['estimate']), float(row['se'])
    require(math.isfinite(d) and math.isfinite(se) and se > 0, 'Invalid estimate or SE')
    match = re.search(r'95% CI ([+\-\d.eE]+) to ([+\-\d.eE]+)', row['text'])
    require(match is not None, 'Missing machine-checkable 95% CI')
    lo, hi = map(float, match.groups())
    require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, 'Invalid displayed CI')
    if row['cohort'] == 'ukb':
        t = row['effect']['type']
        expected = [d, d - 1.96 * se, d + 1.96 * se]
        if t in {'hr', 'rate', 'gen_out', 'drug_out'}:
            expected = [math.exp(v) for v in expected]
        expected = [float(f'{x:.4g}') for x in expected]
        point = re.search(r' is ([+\-\d.eE]+) \(95% CI', row['text'])
        require(point is not None and float(point[1]) == expected[0], 'Displayed point estimate differs')
        require([lo, hi] == expected[1:], 'Displayed confidence interval differs')
        if t == 'hr' and row['effect']['exposure'] in {'male', 'cur'}:
            require('per SD' not in row['text'], 'Binary hazard-ratio exposure mislabeled per SD')


def validate(data_dir, tokenizer_path=None, max_length=None):
    data_dir = Path(data_dir)
    m = json.loads((data_dir / 'scaling_manifest.json').read_text())
    rp = Path(m['registry']['path'])
    require(sha(rp) == m['registry']['sha256'], 'Registry changed after corpus construction')
    reg = EntityRegistry.load(rp)
    for info in m['sources'].values():
        require(sha(info['path']) == info['sha256'], f"Source changed: {info['path']}")
    for info in [*m['artifacts'].values(), *m['levels'].values()]:
        require(sha(data_dir / info['path']) == info['sha256'], f"Artifact hash differs: {info['path']}")
    require((data_dir / 'eval_questions.json').read_bytes() == Path(m['sources']['original_eval']['path']).read_bytes(),
            'Evaluation questions, prompts or labels were changed')
    pool = json.loads((data_dir / 'ukb_distinct_statements.json').read_text())
    byid = {r['evidence_id']: r for r in pool}
    require(len(byid) == len(pool), 'Repeated UKB evidence ID in distinct pool')
    keys = set()
    for r in pool:
        require(r['fold'] == 'D' and reg.allowed_claim(r['effect']), f"Held-out entity or non-D evidence: {r['id']}")
        key = canonical_effect_key(r['effect'], reg)
        require(key not in keys, 'Repeated canonical UKB estimand in distinct pool')
        keys.add(key)
        check_numeric_statement(r)
    original_cpt = json.loads(Path(m['sources']['original_cpt']['path']).read_text())
    mimic = {f"mimic|{r['evidence_id']}": r for r in original_cpt
             if r['cohort'] == 'mimic' and r['id'].endswith('wording0')
             and not any(reg.blocked_mimic(n) for n in r['condition_entities'])}
    original_sft = {r['id']: r for r in json.loads(Path(m['sources']['original_sft']['path']).read_text())}
    sft = json.loads((data_dir / 'sft_joint.json').read_text())
    require(len({r['id'] for r in sft}) == len(sft), 'Repeated SFT ID')
    for row in sft:
        require(reg.allowed_training_row(row), f"Held-out entity in SFT: {row['id']}")
        require(original_sft[row['id']] == row, 'Original SFT labels or prompt content were changed')
    retained_sft = {key for key, row in original_sft.items() if reg.allowed_training_row(row)}
    require({r['id'] for r in sft} == retained_sft, 'Corrected SFT unexpectedly omits/adds questions')
    selected, counts, lengths_text = {}, {}, set()
    for level in ['small', 'medium', 'full']:
        info = m['levels'][level]
        rows = json.loads((data_dir / info['path']).read_text())
        require(len({r['id'] for r in rows}) == len(rows), 'Draw IDs repeat')
        count = collections.Counter(r['cohort'] for r in rows)
        require(count['ukb'] == count['mimic'], 'Mixture differs from 50:50')
        require(len(rows) == info['n_rows'], 'Materialized sample count differs')
        ukb_ids, mimic_ids = set(), set()
        for row in rows:
            require(row['fold'] == 'D', 'Non-discovery evidence in training')
            lengths_text.add(row['text'])
            if row['cohort'] == 'ukb':
                orig = byid[row['evidence_id']]
                for field in ['text', 'effect', 'estimate', 'se', 'evidence_id']:
                    require(row[field] == orig[field], 'Draw differs from canonical evidence pool')
                ukb_ids.add(row['evidence_id'])
            else:
                orig = mimic[row['evidence_id']]
                for field in ['text', 'estimate', 'se', 'condition_entities']:
                    require(row[field] == orig[field], 'MIMIC control changed across levels')
                mimic_ids.add(row['evidence_id'])
        require(mimic_ids == set(mimic), 'MIMIC coverage changed')
        require(len(ukb_ids) == info['ukb_unique'], 'UKB unique count differs')
        for cohort in ['ukb', 'mimic']:
            frequency = collections.Counter(r['evidence_id'] for r in rows if r['cohort'] == cohort)
            require(max(frequency.values()) - min(frequency.values()) <= 1, 'Cycling introduces uneven evidence weights')
        selected[level], counts[level] = ukb_ids, dict(count)
    require(selected['small'] < selected['medium'] < selected['full'], 'Scale pools are not properly nested')
    require(selected['small'] == {r['evidence_id'] for r in pool if r['is_base']}, 'Small level differs from eligible base grid')
    require(selected['full'] == set(byid), 'Full level misses expanded evidence')
    require(len({sum(v.values()) for v in counts.values()}) == 1, 'Training sample budgets differ by scale')
    report = {'status': 'passed', 'registry_sha256': sha(rp), 'manifest_sha256': sha(data_dir / 'scaling_manifest.json'),
              'ukb_distinct': len(pool), 'mimic_distinct': len(mimic), 'sft_rows': len(sft),
              'unique_ukb_by_scale': {k: len(v) for k, v in selected.items()}, 'materialized_counts': counts,
              'checks': ['all_known_heldout_entity_roles_excluded', 'subgroup_proxy_exclusion', 'discovery_D_only',
                         'canonical_UKB_duplicates_absent', 'numerical_statement_CI_verified', 'original_eval_bytes_unchanged',
                         'SFT_prompt_and_gold_unchanged_for_retained_rows', 'strictly_nested_scales',
                         'MIMIC_pool_constant', 'equal_sample_budgets', 'equal_cohort_mixture', 'uniform_cycling']}
    if tokenizer_path:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        strings = sorted(lengths_text)
        token_lengths = []
        for start in range(0, len(strings), 256):
            text = [x if x.endswith(tok.eos_token) else x + tok.eos_token for x in strings[start:start + 256]]
            token_lengths.extend(map(len, tok(text, truncation=False)['input_ids']))
        report['cpt_token_lengths'] = {'min': min(token_lengths), 'max': max(token_lengths),
                                       'distinct_texts': len(token_lengths), 'total_distinct_text_tokens': sum(token_lengths)}
        if max_length is not None:
            require(max(token_lengths) <= max_length, f'Maximum CPT length {max(token_lengths)} exceeds {max_length}')
            report['checks'].append('no_CPT_token_truncation')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=HERE / 'data')
    ap.add_argument('--tokenizer')
    ap.add_argument('--max-length', type=int)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    report = validate(a.data, a.tokenizer, a.max_length)
    out = a.out or a.data / 'validation.json'
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
