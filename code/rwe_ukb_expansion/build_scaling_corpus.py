#!/usr/bin/env python3
"""Freeze alias-screened evidence-coverage contrasts without changing test questions.

One canonical statement represents each distinct estimand. Each scale uses the
same number of materialized samples and a 50:50 MIMIC/UKB mixture. Repeated draws
are explicitly identified; they are never counted as new evidence.
"""
import argparse
import ast
import collections
import hashlib
import json
import math
from pathlib import Path
import random
import re

from entity_registry import EntityRegistry

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'rwe_posttraining_20261130' / 'data'
SOURCE = Path('/path/to/workspace/CVD_ModelBased/discovery')
BIO = {'ldl': 'LDL cholesterol', 'hdl': 'HDL cholesterol', 'tg': 'triglycerides',
       'tc': 'total cholesterol', 'apob': 'apolipoprotein B', 'lpa': 'lipoprotein(a)',
       'crp': 'C-reactive protein', 'hba1c': 'HbA1c', 'egfr': 'estimated glomerular filtration rate',
       'uacr': 'urinary albumin-to-creatinine ratio', 'bmi': 'body mass index',
       'sbp': 'systolic blood pressure', 'dbp': 'diastolic blood pressure',
       'weight': 'body weight', 'glucose': 'glucose', 'age': 'age', 'male': 'male sex',
       'cur': 'current smoking'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    content = json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + '\n'
    if path.exists():
        if path.read_text() == content:
            return
        raise RuntimeError(f'Refusing to replace frozen artifact: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(content)
    temp.replace(path)


def names():
    tree = ast.parse((SOURCE / 'kgx/k10_map.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'COND' for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Condition-name dictionary missing')


NAMES = names()


def label(value):
    match = re.fullmatch(r'(.+)_(mean6|sd6|slope6|pslope6)', value)
    if match:
        base, feature = match.groups()
        description = {'mean6': 'mean level', 'sd6': 'within-person standard deviation',
                       'slope6': 'annual slope in original measurement units',
                       'pslope6': 'annual slope in percentile points'}[feature]
        return f'{description} of {label(base)} over the six years after baseline'
    return BIO.get(value) or NAMES.get(value) or value.replace('_', ' ')


def expression(value):
    special = {'all': 'all eligible adults', 'male==0': 'female participants',
               'male==1': 'male participants', 'age<60': 'participants aged under 60 years',
               'age>=60': 'participants aged 60 years or older',
               'cur==0': 'participants who were not current smokers',
               'cur==1': 'current smokers', 'bmi<30': 'participants with baseline BMI below 30',
               'bmi>=30': 'participants with baseline BMI at least 30'}
    if value in special:
        return special[value]
    genetic = re.fullmatch(r'g_(rs\d+)(==0|>=1)', value)
    if genetic:
        dosage = 'zero copies' if genetic[2] == '==0' else 'at least one copy'
        return f'participants carrying {dosage} of the counted allele of {genetic[1]}'
    match = re.fullmatch(r'h_(\w+)\s*==\s*([01])', value)
    if match:
        return f"{'with' if match[2] == '1' else 'without'} a hospital-record history of {label(match[1])} before baseline"
    # Retain exact closed-language eligibility rules for uncommon cached contexts.
    return f'participants satisfying the baseline eligibility rule ({value})'


def statement(record):
    e = record['effect']; t = e['type']; d = float(record['d']); se = float(record['se'])
    if not math.isfinite(d) or not math.isfinite(se) or se <= 0:
        raise ValueError('Invalid estimate')
    if t in {'gen_out', 'rate', 'hr', 'drug_out'}:
        vals = [math.exp(x) for x in (d, d - 1.96 * se, d + 1.96 * se)]
    else:
        vals = [d, d - 1.96 * se, d + 1.96 * se]
    v, lo, hi = (f'{x:.4g}' for x in vals)
    population = expression(e.get('where', 'all'))
    prefix = f'UK Biobank discovery region D; population: {population}. '
    if t == 'gen_out':
        detail = (f"For each additional copy of the counted allele of {e['variant']}, the odds ratio of ever having "
                  f"a hospital-record diagnosis of {label(e['outcome'])}, adjusted for age, sex and ancestry")
    elif t == 'gen_bio':
        detail = (f"For each additional copy of the counted allele of {e['variant']}, the difference in baseline "
                  f"{label(e['biomarker'])}, adjusted for age, sex and ancestry, in SD units")
    elif t == 'rate':
        detail = (f"Comparing people {expression(e['high'])} with people {expression(e['low'])}, "
                  f"the age- and sex-standardised rate ratio of a new hospital diagnosis of {label(e['outcome'])} after baseline")
    elif t == 'mean':
        detail = (f"Comparing people {expression(e['high'])} with people {expression(e['low'])}, "
                  f"the age- and sex-standardised mean difference in {label(e['var'])}, in SD units")
    elif t == 'hr':
        numeric = e['exposure'] in (set(BIO) - {'male', 'cur'})
        unit = f"per SD of baseline {label(e['exposure'])}" if numeric else f"for baseline exposure ({e['exposure']}), yes versus no"
        detail = f"The age- and sex-adjusted Cox hazard ratio of {label(e['outcome'])} after baseline {unit}"
    elif t == 'drug_bio':
        detail = (f"In first-time starters of {label(e['drug_class'])}, the change in {label(e['biomarker'])} "
                  "from the year before the first prescription to years 1-3 after, minus the change in matched non-starters, in SD units")
    elif t == 'drug_out':
        detail = (f"In an active-comparator new-user analysis starting follow-up at the first prescription, the hazard ratio "
                  f"of {label(e['outcome'])} for starters of {label(e['class_a'])} versus starters of {label(e['class_b'])}")
    else:
        raise ValueError(f'Unsupported effect type {t}')
    return prefix + detail + f' is {v} (95% CI {lo} to {hi}).'


def balanced_draws(pool, size, cohort, level):
    draws = []; cycle = 0
    while len(draws) < size:
        order = list(pool)
        random.Random(f'coverage-mixture-v1|{cohort}|{cycle}').shuffle(order)
        for row in order:
            if len(draws) == size:
                break
            draws.append({**row, 'id': f'{level}|{cohort}|draw{len(draws):08d}', 'sampling_cycle': cycle})
        cycle += 1
    return draws


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--effects', type=Path, required=True)
    ap.add_argument('--registry', type=Path, default=HERE / 'registry.json')
    ap.add_argument('--out', type=Path, default=HERE / 'data')
    args = ap.parse_args()
    reg = EntityRegistry.load(args.registry)
    records = [json.loads(line) for line in args.effects.read_text().splitlines() if line.strip()]
    assert records and len({r['id'] for r in records}) == len(records)
    ukb = []
    for r in records:
        assert r['fold'] == 'D' and reg.allowed_claim(r['effect'])
        ukb.append({'id': r['id'], 'evidence_id': r['id'], 'cohort': 'ukb', 'fold': 'D',
                    'text': statement(r), 'effect': r['effect'], 'estimate': r['d'], 'se': r['se'],
                    'is_base': any(p['kind'] == 'base_grid' for p in r['provenance'])})
    mimic = []
    for r in json.loads((OLD / 'cpt_joint.json').read_text()):
        if r['cohort'] != 'mimic' or not r['id'].endswith('wording0'):
            continue
        if any(reg.blocked_mimic(n) for n in r['condition_entities']):
            continue
        mimic.append({**r, 'evidence_id': 'mimic|' + r['evidence_id']})
    sft_all = json.loads((OLD / 'sft_joint.json').read_text())
    sft = [r for r in sft_all if reg.allowed_training_row(r)]
    assert mimic and sft
    base = sorted([r for r in ukb if r['is_base']], key=lambda r: r['evidence_id'])
    extra = sorted([r for r in ukb if not r['is_base']], key=lambda r: hashlib.sha256(('nested-v1|' + r['id']).encode()).hexdigest())
    assert base and len(extra) >= 2, 'Need actual additional evidence for a scale contrast'
    medium_n = min(len(ukb) - 1, max(len(base) + 1, min(2 * len(base), len(base) + len(extra) // 2)))
    pools = {'small': base, 'medium': base + extra[:medium_n - len(base)], 'full': base + extra}
    side = max(len(mimic), len(ukb))
    assert side <= 34224, 'Increase the frozen training budget before running: largest pool exceeds one CPT pass'
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    save(out / 'sft_joint.json', sft)
    # Byte-for-byte preservation of every evaluation prompt, option and gold.
    eval_bytes = (OLD / 'eval_questions.json').read_bytes()
    ep = out / 'eval_questions.json'
    if ep.exists() and ep.read_bytes() != eval_bytes:
        raise RuntimeError('Refusing to change frozen evaluation questions')
    ep.write_bytes(eval_bytes)
    levels = {}
    for name, pool in pools.items():
        rows = balanced_draws(mimic, side, 'mimic', name) + balanced_draws(pool, side, 'ukb', name)
        random.Random('coverage-mixture-row-order-v1').shuffle(rows)
        path = out / f'cpt_{name}.json'; save(path, rows)
        levels[name] = {'path': path.name, 'sha256': sha(path), 'ukb_unique': len(pool),
                        'mimic_unique': len(mimic), 'n_rows': len(rows), 'ukb_rows': side, 'mimic_rows': side,
                        'one_text_per_distinct_estimand': True,
                        'ukb_effect_types': dict(collections.Counter(x['effect']['type'] for x in pool))}
    save(out / 'ukb_distinct_statements.json', ukb)
    manifest = {'protocol': 'fixed-test-known-alias-screened-coverage-scaling-v1',
                'registry': {'path': str(args.registry.resolve()), 'sha256': sha(args.registry)},
                'sources': {'effects': {'path': str(args.effects.resolve()), 'sha256': sha(args.effects)},
                            'original_cpt': {'path': str(OLD / 'cpt_joint.json'), 'sha256': sha(OLD / 'cpt_joint.json')},
                            'original_sft': {'path': str(OLD / 'sft_joint.json'), 'sha256': sha(OLD / 'sft_joint.json')},
                            'original_eval': {'path': str(OLD / 'eval_questions.json'), 'sha256': sha(OLD / 'eval_questions.json')}},
                'builder_sha256': sha(Path(__file__)), 'levels': levels,
                'artifacts': {name: {'path': name, 'sha256': sha(out / name)} for name in ['sft_joint.json','eval_questions.json','ukb_distinct_statements.json']},
                'sft_counts': dict(collections.Counter(x['cohort'] for x in sft)),
                'sft_excluded_from_previous': len(sft_all) - len(sft),
                'design': {'mixture': {'mimic': 0.5, 'ukb': 0.5}, 'sampling': 'deterministic cycling to equal corpus sizes',
                           'scale_nesting': 'small is all eligible base-grid estimands; medium adds hash-selected new estimands; full adds all new estimands',
                           'budget': '2139 updates at 32 examples/update; fixed samples, not matched tokens or FLOPs',
                           'evaluation': 'original frozen questions and gold unchanged; all stages share corrected SFT'},
                'limitations': ['Estimands can share participants and are not statistically independent.',
                                'Coverage expansion adds contexts and measurement types; this is not only an IID sample-size intervention.',
                                'Known aliases and conservative source links are screened; exhaustive biomedical synonym isolation is not certified.',
                                'Cached subgroup estimates were originally selected on main-effect strength; new systematic grid retains all releasable estimates regardless of significance.']}
    save(out / 'scaling_manifest.json', manifest)
    print(json.dumps({'levels': levels, 'sft_counts': manifest['sft_counts'], 'excluded_sft': manifest['sft_excluded_from_previous']}, indent=2))


if __name__ == '__main__':
    main()
