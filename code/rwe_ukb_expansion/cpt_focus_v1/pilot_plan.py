#!/usr/bin/env python3
"""Freeze two CPT-only arms, a validation-only selection rule, and bounded orchestration."""
import argparse
import copy
import datetime
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from scaling_plan import atomic_json, sha
from scaling_worker import verify as verify_worker_plan

ARMS = ['natural', 'replay50']
STEPS = [2139, 4278, 8556, 17112]
VAL_GROUPS = ['mimic__val__within', 'mimic__val__cross', 'ukb__val__within', 'ukb__val__cross']


def artifact(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path)}


def check_artifact(entry):
    if sha(entry['path']) != entry['sha256']:
        raise ValueError('Frozen artifact changed: ' + entry['path'])


def verify(plan, check_weights=True):
    if check_weights:
        verify_worker_plan(plan)
    else:
        # Model weights are fully checked before launch and by each evaluator;
        # lightweight status refreshes retain the inventory seal without rereading GBs.
        lightweight = copy.deepcopy(plan)
        lightweight['artifacts'] = {k: v for k, v in plan['artifacts'].items() if not k.startswith('base_file:')}
        verify_worker_plan(lightweight)
    for item in [plan['base_inventory'], plan['prior_main_plan'], plan['prior_priority_plan']]:
        check_artifact(item)
    for item in plan['helpers'].values():
        check_artifact(item)
    if plan['arms'] != ARMS or plan['checkpoint_steps'] != STEPS or plan['training_devices'] != ['0', '2'] or plan['evaluation_device'] != '3':
        raise ValueError('Unexpected focus pilot scope or devices')


def build(output, validation_path, inventory_path):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Refusing to overwrite a frozen pilot plan')
    old_path = ROOT / 'scaling_plan.json'
    main_path = ROOT / 'composite_fix_v3/training/scaling_plan.json'
    priority_path = ROOT / 'cpt_priority_diagnostics_v1/priority_plan.json'
    original = json.loads(old_path.read_text())
    main = json.loads(main_path.read_text())
    priority = json.loads(priority_path.read_text())
    verify_worker_plan(original)
    verify_worker_plan(main)
    for value in priority['frozen'].values():
        check_artifact(value)
    data_path = HERE / 'data/manifest.json'
    data = json.loads(data_path.read_text())
    if data['steps'] != 17112 or data['batch_size'] != 32 or data['seed'] != 0 or data['checkpoints'] != STEPS or set(data['streams']) != set(ARMS):
        raise ValueError('Unexpected paired stream design')
    validation_path = Path(validation_path).resolve()
    questions = json.loads(validation_path.read_text())
    if not questions or any(q['split'] != 'val' for q in questions):
        raise ValueError('Focus validation corpus must contain only split=val')
    groups = {'__'.join((q['cohort'], q['split'], q['form'])) for q in questions}
    if groups != set(VAL_GROUPS) or len({q['id'] for q in questions}) != len(questions):
        raise ValueError('Unexpected validation groups or duplicate IDs')
    frozen_main_questions = json.loads(Path(main['artifacts']['evaluation']['path']).read_text())
    expected = [q for q in frozen_main_questions if q['split'] == 'val']
    if questions != expected:
        raise ValueError('Validation questions differ from the unchanged original val subset')
    artifacts = {'validation': artifact(validation_path),
                 'validation_manifest': artifact(HERE / 'validation_manifest.json'),
                 'probes': artifact(ROOT / 'cpt_learning_diagnostics_v1/data/eval_questions.json'),
                 'probe_manifest': artifact(ROOT / 'cpt_learning_diagnostics_v1/data/manifest.json'),
                 'probe_membership': artifact(ROOT / 'cpt_learning_diagnostics_v1/data/probe_membership.json'),
                 'numeric_pairs': artifact(HERE / 'numeric_probe/pairs.json'),
                 'numeric_manifest': artifact(HERE / 'numeric_probe/manifest.json'),
                 'numeric_scorer': artifact(HERE / 'numeric_probe/score_numeric.py'),
                 'score_validation_helper': artifact(ROOT / 'summarize_scaling.py'),
                 'trainer_validation': artifact(HERE / 'trainer_validation.json'),
                 'data_validation': artifact(HERE / 'data/validation.json')}
    base_eval = ROOT / 'runs/base/eval_base'
    artifacts['prior_base_summary'] = artifact(base_eval / 'summary.json')
    for group in VAL_GROUPS:
        artifacts['prior_base:' + group] = artifact(base_eval / (group + '.json'))
    for key, item in [('pool', data['pool']), *data['streams'].items()]:
        entry = artifact(data_path.parent / item['path'])
        if entry['sha256'] != item['sha256']:
            raise ValueError('Paired stream artifact changed: ' + key)
        artifacts['data:' + key] = entry
    inventory_path = Path(inventory_path).resolve()
    inventory = json.loads(inventory_path.read_text())
    if inventory.get('model_path', inventory.get('model')) != original['model']['path']:
        raise ValueError('Base inventory belongs to another model')
    files = inventory['files']
    if not files:
        raise ValueError('Empty model inventory')
    for i, item in enumerate(files):
        check_artifact(item)
        artifacts['base_file:' + str(i)] = {'path': item['path'], 'sha256': item['sha256']}
    artifacts['base_inventory'] = artifact(inventory_path)
    trainer = artifact(HERE / 'train_focus.py')
    helpers = {name: artifact(HERE / name) for name in ['orchestrate.py', 'summarize_focus.py', 'evaluate_checkpoint.py']}
    main_summary = artifact(ROOT / 'composite_fix_v3/summarize_training.py')
    priority_summary = artifact(ROOT / 'cpt_priority_diagnostics_v1/summarize_priority.py')
    artifacts['prior_main_summary'] = main_summary
    artifacts['prior_priority_summary'] = priority_summary
    for name, entry in priority['frozen'].items():
        artifacts['priority_dependency:' + name] = entry
    for path in [HERE / 'train_focus_validation.json', HERE / 'evaluation_validation.json']:
        if path.exists():
            artifacts[path.name] = artifact(path)
    root = output.parent
    jobs, checkpoints = [], {}
    for arm in ARMS:
        out = root / 'runs' / arm
        train_out = out / 'cpt'
        checkpoints[arm] = {str(step): {'path': str(train_out / f'checkpoint-{step}'),
            'receipt': str(train_out / f'checkpoint-{step}' / 'checkpoint_receipt.json'),
            'eval_output': str(root / 'evaluations' / arm / f'step_{step}')} for step in STEPS}
        command = [original['python'], trainer['path'], '--manifest', str(data_path), '--arm', arm,
                   '--out', str(train_out), '--model', original['model']['path']]
        if str(train_out) == str(out):
            raise ValueError('Trainer output must be a clean child of worker receipt/log directory')
        jobs.append({'name': arm, 'kind': 'cpt_focus', 'seed': 0, 'level': arm, 'output': str(out), 'training_output': str(train_out),
                     'stages': [{'name': 'cpt', 'command': command,
                         'completion_receipt': str(train_out / 'status.json'),
                         'required_outputs': [str(train_out / 'status.json'), checkpoints[arm]['17112']['receipt']]}]})
    plan = {'schema': 'cpt-focus-two-arm-pilot-v1', 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'root': str(root), 'manifest': artifact(data_path), 'artifacts': artifacts, 'levels': {},
            'source_scripts': {'train': {**trainer, 'source_path': trainer['path']},
                               'evaluate': copy.deepcopy(original['source_scripts']['evaluate'])},
            'planner': artifact(__file__), 'worker': copy.deepcopy(original['worker']), 'helpers': helpers,
            'python': original['python'], 'model': copy.deepcopy(original['model']),
            'base_inventory': artifact(inventory_path), 'arms': ARMS, 'checkpoint_steps': STEPS,
            'prior_base_evaluation_data_sha256': main['artifacts']['evaluation']['sha256'],
            'jobs': jobs, 'checkpoints': checkpoints, 'training_devices': ['0', '2'], 'evaluation_device': '3',
            'allowed_initial_devices': ['0', '2'],
            'prior_main_plan': {**artifact(main_path), 'root': main['root'], 'summary': main_summary,
                                'job_names': [j['name'] for j in main['jobs']]},
            'prior_priority_plan': {**artifact(priority_path), 'root': priority['root'], 'summary': priority_summary},
            'budget': {'cpt_max_steps': 17112, 'batch_size': 32, 'seed': 0, 'arms': 2,
                       'estimated_training_gpu_hours': 10.1, 'waiting_max_hours': 12, 'run_max_hours': 12,
                       'learning_rate_schedule': 'Both arms start fresh adapters and share one 17112-step cosine schedule; old 2139-step cosine adapters are not paired initializations.',
                       'no_sft_or_rl': True},
            'selection': {'groups': VAL_GROUPS, 'metric': 'equal_weight_macro_accuracy_of_four_validation_groups',
                          'tie_break': ['earlier_step', 'natural_before_replay50'], 'requires_all_eight_evaluations': True,
                          'main_test_used': False},
            'scope': 'Exploratory seed0 CPT-only pilot; checkpoint/arm selection uses validation only. Probe/numeric diagnostics do not select the winner. No fresh untouched test claim.',
            'limitations': data['limitations']}
    atomic_json(output, plan)
    verify(plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'training/pilot_plan.json')
    parser.add_argument('--validation', type=Path, default=HERE / 'validation_questions.json')
    parser.add_argument('--base-inventory', type=Path, default=HERE / 'base_model_inventory.json')
    args = parser.parse_args()
    plan = build(args.out, args.validation, args.base_inventory)
    print(json.dumps({'plan': str(args.out), 'training_jobs': len(plan['jobs']), 'evaluations': 8, 'launched': False}, indent=2))


if __name__ == '__main__':
    main()
