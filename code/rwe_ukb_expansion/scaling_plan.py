#!/usr/bin/env python3
"""Freeze a two-seed, fixed-update UKB evidence-size experiment; never launch it."""
import argparse
from collections import Counter
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / 'rwe_posttraining_20261130'
DEFAULT_PYTHON = HERE.parent / 'clinical_reasoning_rl/.venv/bin/python'
DEFAULT_MODEL = Path('/path/to/scratch/models/Qwen2.5-7B-Instruct')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    with os.fdopen(fd, 'w') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def absolute(value, relative_to):
    path = Path(value)
    return (path if path.is_absolute() else relative_to / path).resolve()


def checked_artifact(entry, relative_to, default_path=None):
    if not isinstance(entry, dict) or not entry.get('sha256'):
        raise ValueError('Each artifact needs a SHA256 and optionally a path')
    path = absolute(entry.get('path', default_path), relative_to)
    digest = sha(path)
    if digest != entry['sha256']:
        raise ValueError('Artifact SHA256 mismatch: ' + str(path))
    return {'path': str(path), 'sha256': digest}


def resolve_artifact(manifest, parent, names):
    artifacts = manifest.get('artifacts', {})
    for name in names:
        if name in artifacts:
            return checked_artifact(artifacts[name], parent, name)
    raise ValueError('Manifest has no artifact named any of ' + ', '.join(names))


def validate_training(path, stage):
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('Training artifact must be a nonempty JSON list')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Materialized training row IDs must remain unique')
    if stage == 'cpt':
        if not all(r.get('fold') == 'D' and isinstance(r.get('text'), str) and r['text'] for r in rows):
            raise ValueError('CPT rows must be nonempty discovery-D evidence texts')
    elif not all(r.get('source_split') == 'train' and
                 [m['role'] for m in r['messages']] == ['system', 'user', 'assistant'] and
                 r['messages'][-1]['content'] in ('A', 'B', 'C') for r in rows):
        raise ValueError('SFT rows must be training-only questions with one-letter targets')
    return rows


def snapshot(source, directory):
    target = directory / source.name
    directory.mkdir(parents=True, exist_ok=True)
    digest = sha(source)
    if target.exists():
        if sha(target) != digest:
            raise FileExistsError('Different frozen script already exists: ' + str(target))
    else:
        shutil.copyfile(source, target)
    return {'source_path': str(source.resolve()), 'path': str(target.resolve()), 'sha256': digest}


def build_plan(manifest_path, output, python, model, original=ORIGINAL, cpt_steps=2139, cpt_max_length=192):
    manifest_path = Path(manifest_path).resolve()
    parent = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    sft = resolve_artifact(manifest, parent, ('sft_joint.json', 'sft', 'sft_corrected.json'))
    evaluation = resolve_artifact(manifest, parent, ('eval_questions.json', 'eval', 'evaluation'))
    sft_rows = validate_training(sft['path'], 'sft')
    eval_rows = json.loads(Path(evaluation['path']).read_text())
    if not eval_rows or len({q['id'] for q in eval_rows}) != len(eval_rows):
        raise ValueError('Evaluation IDs must be nonempty and unique')
    original_eval = original / 'data/eval_questions.json'
    if sha(original_eval) != evaluation['sha256']:
        raise ValueError('Evaluation artifact differs from the original frozen question file')
    levels = {}
    expected_row_count = None
    expected_mimic_signature = None
    previous_ukb_ids = set()
    for name in ('small', 'medium', 'full'):
        entry = manifest['levels'][name]
        resolved = checked_artifact(entry, parent)
        rows = validate_training(resolved['path'], 'cpt')
        counts = Counter(r.get('cohort') for r in rows)
        if set(counts) != {'ukb', 'mimic'} or counts['ukb'] != counts['mimic']:
            raise ValueError(name + ': CPT rows must have exactly 50:50 UKB:MIMIC mixture')
        if expected_row_count is None:
            expected_row_count = len(rows)
        if len(rows) != expected_row_count:
            raise ValueError('Materialized row count must be identical across scale levels')
        # Compare the multiset of MIMIC texts, independent of generated row IDs.
        mimic_signature = hashlib.sha256(json.dumps(sorted(Counter(
            r['text'] for r in rows if r['cohort'] == 'mimic').items())).encode()).hexdigest()
        if expected_mimic_signature is None:
            expected_mimic_signature = mimic_signature
        if mimic_signature != expected_mimic_signature:
            raise ValueError('MIMIC text exposure differs across UKB scale levels')
        for key, observed in [('n_rows', len(rows)), ('ukb_rows', counts['ukb']), ('mimic_rows', counts['mimic'])]:
            if entry.get(key) != observed:
                raise ValueError(f'{name}: declared {key} differs from actual rows')
        for key in ('ukb_unique', 'mimic_unique'):
            if type(entry.get(key)) is not int or entry[key] < 1:
                raise ValueError(f'{name}: positive {key} is required')
            cohort = key.removesuffix('_unique')
            observed = len({r['evidence_id'] for r in rows if r['cohort'] == cohort})
            if observed != entry[key]:
                raise ValueError(f'{name}: {key} differs from distinct stable evidence IDs')
        ukb_ids = {r['evidence_id'] for r in rows if r['cohort'] == 'ukb'}
        if not previous_ukb_ids <= ukb_ids:
            raise ValueError('UKB scale levels must be nested by stable evidence ID')
        previous_ukb_ids = ukb_ids
        levels[name] = {**resolved, **{k: entry[k] for k in
            ('ukb_unique', 'mimic_unique', 'n_rows', 'ukb_rows', 'mimic_rows')},
            'mimic_text_multiset_sha256': mimic_signature}
    sizes = [levels[name]['ukb_unique'] for name in ('small', 'medium', 'full')]
    if not sizes[0] < sizes[1] < sizes[2]:
        raise ValueError('UKB unique-association counts must increase small < medium < full')
    if len({x['mimic_unique'] for x in levels.values()}) != 1:
        raise ValueError('MIMIC unique-association count must be fixed')
    output = Path(output).resolve()
    root = output.parent
    train = snapshot(original / 'train_stage.py', root / 'frozen_scripts')
    evaluate = snapshot(original / 'evaluate_stage.py', root / 'frozen_scripts')
    # Keep the virtualenv entry point rather than resolving its Python symlink.
    python = Path(python).absolute()
    model = Path(model).resolve()
    if not python.is_file() or not (model / 'config.json').is_file():
        raise FileNotFoundError('Python executable or local model config is unavailable')
    jobs = []

    def eval_stage(name, out, adapter=None):
        command = [str(python), evaluate['path'], '--data', evaluation['path'], '--out', str(out),
                   '--model', str(model), '--batch-size', '64']
        if adapter:
            command += ['--adapter', str(adapter)]
        return {'name': name, 'command': command, 'required_outputs': [str(out / 'summary.json')],
                'completion_receipt': str(out / 'summary.json')}

    def train_stage(name, out, data, seed, init=None):
        command = [str(python), train['path'], '--stage', name, '--data', data,
                   '--out', str(out), '--model', str(model), '--seed', str(seed),
                   '--batch-size', '32', '--gradient-accumulation', '1', '--lr', '1e-4']
        command += ['--max-steps', str(cpt_steps), '--max-length', str(cpt_max_length)] if name == 'cpt' else ['--epochs', '2']
        if init:
            command += ['--init', str(init)]
        return {'name': name, 'command': command,
                'required_outputs': [str(out / 'adapter/adapter_config.json'),
                                     str(out / 'adapter/adapter_model.safetensors'), str(out / 'status.json')],
                'completion_receipt': str(out / 'status.json')}

    base_out = root / 'runs/base'
    jobs.append({'name': 'base', 'kind': 'base', 'output': str(base_out),
                 'stages': [eval_stage('eval_base', base_out / 'eval_base')]})
    for seed in (0, 1):
        name = f'no_cpt_sft_seed{seed}'
        out = root / 'runs' / name
        jobs.append({'name': name, 'kind': 'sft_control', 'seed': seed, 'output': str(out),
                     'stages': [train_stage('sft', out / 'sft', sft['path'], seed),
                                eval_stage('eval_sft', out / 'eval_sft', out / 'sft/adapter')]})
    for level in ('small', 'medium', 'full'):
        for seed in (0, 1):
            name = f'cpt_{level}_seed{seed}'
            out = root / 'runs' / name
            jobs.append({'name': name, 'kind': 'cpt_then_sft', 'level': level, 'seed': seed,
                         'output': str(out), 'stages': [
                             train_stage('cpt', out / 'cpt', levels[level]['path'], seed),
                             eval_stage('eval_cpt', out / 'eval_cpt', out / 'cpt/adapter'),
                             train_stage('sft', out / 'sft', sft['path'], seed, out / 'cpt/adapter'),
                             eval_stage('eval_sft', out / 'eval_sft', out / 'sft/adapter')]})
    plan = {'schema': 'rwe-ukb-fixed-update-scaling-v1',
            'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'root': str(root), 'manifest': {'path': str(manifest_path), 'sha256': sha(manifest_path)},
            'artifacts': {'sft': sft, 'evaluation': evaluation}, 'levels': levels,
            'source_scripts': {'train': train, 'evaluate': evaluate},
            'planner': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
            'worker': {'path': str(HERE / 'scaling_worker.py'), 'sha256': sha(HERE / 'scaling_worker.py')},
            'python': str(python), 'model': {'path': str(model), 'config_sha256': sha(model / 'config.json'),
                'full_weight_hashes_computed': False},
            'budget': {'cpt_max_steps': cpt_steps, 'cpt_max_length': cpt_max_length,
                'batch_size': 32, 'gradient_accumulation': 1,
                'learning_rate': 0.0001, 'sft_epochs': 2, 'seeds': [0, 1],
                'mixture_by_materialized_rows': {'ukb': 0.5, 'mimic': 0.5},
                'claim': 'Fixed optimizer-update budget and equal materialized example count; not token- or compute-matched.',
                'parameter_update': 'LoRA r32 alpha64 dropout0.05, identical to preserved original trainer',
                'sft_rows': len(sft_rows), 'evaluation_rows': len(eval_rows)},
            'allowed_initial_devices': ['0', '2', '3'], 'jobs': jobs,
            'limitations': ['Evidence estimates from shared participants are not statistically independent.',
                'Different evidence types and text lengths can change along the data-size axis.',
                'No full-parameter CPT arm is included in this fixed-LoRA data-size experiment.']}
    if output.exists():
        raise FileExistsError('Refusing to replace an existing frozen plan: ' + str(output))
    atomic_json(output, plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=HERE / 'data/scaling_manifest.json')
    parser.add_argument('--out', type=Path, default=HERE / 'scaling_plan.json')
    parser.add_argument('--python', type=Path, default=DEFAULT_PYTHON)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--cpt-steps', type=int, default=2139)
    parser.add_argument('--cpt-max-length', type=int, default=192)
    args = parser.parse_args()
    if min(args.cpt_steps, args.cpt_max_length) < 1:
        parser.error('--cpt-steps and --cpt-max-length must be positive')
    plan = build_plan(args.manifest, args.out, args.python, args.model,
                      cpt_steps=args.cpt_steps, cpt_max_length=args.cpt_max_length)
    print(json.dumps({'plan': str(args.out.resolve()), 'jobs': len(plan['jobs']),
                      'levels': {k: v['ukb_unique'] for k, v in plan['levels'].items()},
                      'budget': plan['budget'], 'launched': False}, indent=2))


if __name__ == '__main__':
    main()
