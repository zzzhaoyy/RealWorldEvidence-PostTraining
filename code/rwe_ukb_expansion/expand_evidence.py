#!/usr/bin/env python3
"""Freeze and expand aggregate UKB discovery-D evidence, with entity exclusions.

No test labels are used. Source estimates are retained regardless of significance.
New estimates use the existing disclosure-gated toolbox; raw records never enter
the outputs. All new caches and disclosure logs stay below --out.
"""
import argparse
import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
SOURCE = Path('/path/to/workspace/CVD_ModelBased/discovery')
DATA = Path('/path/to/cohort_tables/ukb_cvd/tb')
POPULATIONS = ['all', 'male==0', 'male==1', 'age<60', 'age>=60',
               'cur==0', 'cur==1', 'bmi<30', 'bmi>=30']
TRAJECTORIES = [f'{b}_{s}' for b in ['hba1c', 'ldl', 'hdl', 'tg', 'egfr', 'sbp', 'weight']
                for s in ['mean6', 'sd6', 'slope6']]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def effect_key(effect):
    return json.dumps(effect, sort_keys=True, separators=(',', ':'))


def canonical_effect(effect, registry):
    e = dict(effect)
    e.setdefault('where', 'all')
    if 'outcome' in e:
        e['outcome'] = registry.canonical('cond', e['outcome'])
    if 'variant' in e:
        e['variant'] = registry.canonical('gene', e['variant'])
    for k in ['drug_class', 'class_a', 'class_b']:
        if k in e: e[k] = registry.canonical('drug', e[k])
    for field in ['high', 'low', 'where', 'exposure']:
        if field in e:
            e[field] = re.sub(r'\bh_(\w+)', lambda m: 'h_' + registry.canonical('cond', m[1]), e[field])
    return e


def add_record(records, effect, estimate, provenance, registry, extra=None):
    if not registry.allowed_claim(effect): return False
    if not estimate or len(estimate) != 2: return False
    d, se = map(float, estimate)
    if not math.isfinite(d) or not math.isfinite(se) or se <= 0: return False
    provenance = dict(provenance)
    if 'file' in provenance: provenance.setdefault('path', provenance['file'])
    canonical = canonical_effect(effect, registry)
    key = effect_key(canonical)
    identity = hashlib.sha256(key.encode()).hexdigest()
    if key in records:
        row = records[key]
        if not (math.isclose(row['d'], d, rel_tol=1e-7, abs_tol=1e-8) and
                math.isclose(row['se'], se, rel_tol=1e-7, abs_tol=1e-8)):
            # Keep exact source disagreement auditable, never silently average.
            row.setdefault('alternate_estimates', []).append({'d': d, 'se': se, 'provenance': provenance})
        if provenance not in row['provenance']: row['provenance'].append(provenance)
        return False
    row = {'id': 'ukb-D-' + identity[:24], 'cohort': 'ukb', 'fold': 'D',
           'effect': dict(effect), 'canonical_effect': canonical, 'd': d, 'se': se,
           'entities': registry.claim_entities(effect), 'provenance': [provenance],
           'source_kind': provenance['kind']}
    if extra: row.update(extra)
    records[key] = row
    return True


def read_source(path, hashes):
    hashes[str(path)] = sha(path)
    return json.loads(path.read_text())


def harvest(source, registry):
    records = {}; hashes = {}; counts = {}; base_effects = []
    path = source / 'out/rl/grid.json'; grid = read_source(path, hashes)
    for pid, cells in grid.items():
        for c in cells:
            e = c['claim']['E']
            if not registry.allowed_claim(e): continue
            base_effects.append(e)
            add_record(records, e, [c['d'], c['se']],
                       {'file': str(path), 'pid': pid, 'family': c['fam'], 'kind': 'base_grid'}, registry)
    counts['base_distinct'] = len(records)
    path = source / 'out/subgroup/grid.json'
    if path.exists():
        grid = read_source(path, hashes)
        for pid, cells in grid.items():
            for c in cells:
                for index, field in enumerate(['A', 'B']):
                    add_record(records, c['claim'][field], c['est'][index],
                               {'file': str(path), 'pid': pid, 'modifier': c['mod'],
                                'kind': 'existing_subgroup', 'claim_family': c['family']}, registry)
    counts['after_subgroup'] = len(records)
    for path in sorted((source / 'out/baseline').glob('pool_s[0-9].json')):
        for problem in read_source(path, hashes):
            for c in problem['claims']:
                cc = c['claim']; es = [cc['E']] if cc['form'] == 'effect' else [cc['A'], cc['B']]
                for e, estimate in zip(es, c.get('est', [])):
                    add_record(records, e, estimate, {'file': str(path), 'pid': problem['pid'],
                               'kind': 'existing_pool', 'claim_family': c['family']}, registry)
    counts['after_pools'] = len(records)
    return records, base_effects, hashes, counts


def build_candidates(base_effects, registry, source):
    sys.path.insert(0, str(source)); import dv_spec as spec
    ent = json.loads((source / 'out/entities_D.json').read_text())
    table = json.loads((source / 'out/rl/table2.json').read_text())
    catalogue = {'columns': set(ent['columns']), 'outcomes': set(ent['conditions']) |
                 {'mace','mace4','mi','stroke','hf','af','as','revasc','death','cvdeath','noncvdeath'},
                 'classes': set(ent['drugs']), 'variants': {x[2:] for x in ent['columns'] if x.startswith('g_')},
                 'biomarkers_pc': {'hba1c','glucose','ldl','hdl','tc','tg','egfr','sbp','dbp','weight','bmi'}}
    candidates = {}; rejected = collections.Counter()
    def submit(e, design):
        for pop in POPULATIONS:
            ee = spec.norm_est(dict(e, where=pop))
            if not registry.allowed_claim(ee): rejected['entity_filter'] += 1; continue
            reason = spec.check_static({'form': 'effect', 'E': ee}, catalogue)
            if reason: rejected[reason[:2]] += 1; continue
            key = effect_key(canonical_effect(ee, registry))
            candidates.setdefault(key, {'effect': ee, 'design': design})
    for e in base_effects: submit(e, 'systematic_population_expansion')
    for row in table.values():
        entity = row['entity']
        if row['kind'] == 'cond':
            for variable in ['uacr'] + TRAJECTORIES:
                if variable in catalogue['columns']:
                    submit({'type': 'mean', 'var': variable, 'high': f'h_{entity}==1',
                            'low': f'h_{entity}==0'}, 'additional_measurements_and_trajectory_summaries')
            submit({'type': 'hr', 'exposure': 'uacr', 'outcome': entity}, 'additional_baseline_biomarker')
        elif row['kind'] == 'gene':
            submit({'type': 'gen_bio', 'variant': entity, 'biomarker': 'uacr'}, 'additional_baseline_biomarker')
        elif row['kind'] == 'drug':
            for b in ['tc', 'dbp', 'bmi']:
                submit({'type': 'drug_bio', 'drug_class': entity, 'biomarker': b}, 'additional_primary_care_biomarkers')
    return candidates, dict(rejected)


_TB = _SPEC = _OUT = _SOURCE = None


def initialize_worker(source, out):
    global _TB, _SPEC, _OUT, _SOURCE
    _OUT = Path(out); _SOURCE = Path(source)
    os.environ['TB_FOLD'] = 'D'
    os.environ['TB_GATE_DIR'] = str(_OUT / 'gate')
    os.environ['TB_DIR'] = str(DATA)
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[name] = '1'
    sys.path.insert(0, str(_SOURCE.parent / 'toolbox')); sys.path.insert(0, str(_SOURCE))
    import toolbox2 as tb
    import dv_spec as spec
    _TB, _SPEC = tb, spec
    tb.person(); tb.dx(); tb.rxidx()


def compute_one(item):
    key, candidate = item; e = candidate['effect']; tool, args = _SPEC.call_of(e)
    callkey = tool + '|' + json.dumps(args, sort_keys=True)
    digest = hashlib.blake2b(callkey.encode(), digest_size=12).hexdigest()
    local = _OUT / 'cacheD' / (digest + '.json')
    original = _SOURCE / 'out/cacheD' / (digest + '.json')
    source = 'new_gated_computation'; started = time.monotonic()
    if local.exists():
        result = json.loads(local.read_text()); source = 'local_cache'
    elif original.exists():
        result = json.loads(original.read_text()); source = 'existing_D_cache'
    else:
        try: result = json.loads(json.dumps(_TB.call(tool, args)))
        except Exception as exc: result = {'tool': tool, 'error': 'tool failed: ' + type(exc).__name__}
        atomic_json(local, result)
    estimate = _SPEC.extract(e, result)
    counts = {k: result[k] for k in ['n','events','n_high','n_low','n_a','n_b'] if k in result}
    return {'effect': e, 'estimate': estimate, 'design': candidate['design'],
            'tool': tool, 'args': args, 'cache_path': str(original if source == 'existing_D_cache' else local),
            'source_kind': source, 'elapsed_seconds': round(time.monotonic() - started, 4),
            'released_counts': counts, 'error': result.get('error') if estimate is None else None}


def write_records(out, records):
    p = out / 'effects_D.jsonl'; temp = p.with_suffix('.jsonl.tmp')
    with temp.open('w') as f:
        for key in sorted(records): f.write(json.dumps(records[key], ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temp, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=SOURCE)
    ap.add_argument('--registry', type=Path, default=HERE/'registry.json')
    ap.add_argument('--out', type=Path, default=HERE/'evidence')
    ap.add_argument('--mode', choices=['inventory','smoke','run'], default='inventory')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    if not 1 <= args.workers <= 16: ap.error('workers must be between 1 and 16')
    from entity_registry import EntityRegistry
    reg = EntityRegistry.load(args.registry)
    args.out.mkdir(parents=True, exist_ok=True); (args.out/'cacheD').mkdir(exist_ok=True)
    records, base, hashes, harvested = harvest(args.source, reg)
    candidates, rejected = build_candidates(base, reg, args.source)
    missing = sorted((k,v) for k,v in candidates.items() if k not in records)
    status = {'mode':args.mode, 'status':'inventory_complete', 'registry_sha256':sha(args.registry),
              'script_sha256':sha(__file__), 'source_sha256':hashes, 'harvested':harvested,
              'candidate_count':len(candidates), 'candidate_static_rejections':rejected,
              'pending_candidates':len(missing), 'populations':POPULATIONS,
              'estimand_note':'Different contexts share people/relationships; not statistically independent observations.',
              'by_effect_type':dict(collections.Counter(x['effect']['type'] for x in records.values()))}
    write_records(args.out, records)
    atomic_json(args.out/'candidates.json', [v for _,v in missing])
    atomic_json(args.out/'status.json',status)
    print(json.dumps({k:v for k,v in status.items() if k!='source_sha256'}),flush=True)
    if args.mode == 'inventory': return
    if args.mode == 'smoke':
        # Include two genuinely different calls per family before broad launch.
        picked=collections.Counter(); selected=[]
        for key,c in missing:
            family=c['effect']['type']
            if picked[family]<2: selected.append((key,c));picked[family]+=1
        missing=selected
    if args.limit:missing=missing[:args.limit]
    counts=collections.Counter();start=time.monotonic();status.update(status='running',selected_candidates=len(missing))
    atomic_json(args.out/'status.json',status)
    progress=args.out/('smoke_results.jsonl' if args.mode=='smoke' else 'compute_results.jsonl')
    with progress.open('a') as log, mp.get_context('spawn').Pool(args.workers,initializer=initialize_worker,
                initargs=(str(args.source),str(args.out))) as pool:
        for i,result in enumerate(pool.imap_unordered(compute_one,missing,chunksize=1),1):
            log.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');log.flush()
            counts[result['source_kind']]+=1
            if result['estimate']:
                counts['estimable']+=1
                new=add_record(records,result['effect'],result['estimate'],
                    {'kind':result['source_kind'],'file':result['cache_path'],'tool':result['tool'],
                     'design':result['design']},reg,{'released_counts':result['released_counts']})
                counts['added']+=int(new)
            else:counts['unusable']+=1
            if i%100==0 or i==len(missing):
                status.update(completed_candidates=i,results=dict(counts),effects=len(records),
                              elapsed_seconds=round(time.monotonic()-start,2))
                atomic_json(args.out/'status.json',status)
                print(json.dumps({'completed':i,'total':len(missing),'effects':len(records),
                                  'seconds':status['elapsed_seconds'],'results':dict(counts)}),flush=True)
                write_records(args.out,records)
    write_records(args.out,records)
    status.update(status='complete',effects=len(records),results=dict(counts),
                  elapsed_seconds=round(time.monotonic()-start,2),effects_sha256=sha(args.out/'effects_D.jsonl'))
    atomic_json(args.out/'status.json',status)


if __name__=='__main__': main()
