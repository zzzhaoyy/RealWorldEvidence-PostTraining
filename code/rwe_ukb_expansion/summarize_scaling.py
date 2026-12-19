#!/usr/bin/env python3
"""Validate saved predictions against frozen IDs/gold and write live result tables."""
import argparse
from collections import Counter, defaultdict
import datetime
import json
import math
from pathlib import Path
import statistics
import struct
import time

from scaling_plan import atomic_json, sha
from scaling_worker import verify

HERE = Path(__file__).resolve().parent
KEYS = ['mimic__test__within', 'mimic__test__cross', 'mimic__rev_test__rev',
        'ukb__test__within', 'ukb__test__cross']
LABELS = ['MIMIC within', 'MIMIC cross', 'MIMIC 反转对', 'UKB within', 'UKB cross']
TERMINAL = {'complete', 'failed', 'interrupted', 'refused_existing_output'}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def f32(value):
    return struct.unpack('f', struct.pack('f', value))[0]


def argmax(values):
    return max(range(len(values)), key=lambda i: values[i])


def score_group(saved, questions):
    """Independently recompute saved three-class scoring, including float32 ties."""
    n = len(questions)
    if saved.get('ids') != [q['id'] for q in questions]:
        raise ValueError('Frozen question IDs/order differ')
    if saved.get('qids') != [q['qid'] for q in questions]:
        raise ValueError('Frozen source question IDs/order differ')
    gold = [q['gold'] for q in questions]
    if saved.get('gold') != gold or not all(type(x) is int for x in saved['gold']):
        raise ValueError('Frozen answer labels differ')
    fields = ['s_orig', 's_swap', 'pred_orig', 'pred_swap', 'pred_free',
              'prompt_sha256_orig', 'prompt_sha256_swap']
    if any(not isinstance(saved.get(k), list) or len(saved[k]) != n for k in fields):
        raise ValueError('Prediction arrays have missing or mismatched lengths')
    for key in ('prompt_sha256_orig', 'prompt_sha256_swap'):
        if any(not isinstance(x, str) or len(x) != 64 or any(c not in '0123456789abcdef' for c in x)
               for x in saved[key]):
            raise ValueError('Invalid prompt SHA256 metadata')
    original, swapped, free = [], [], []
    mapping = [1, 0, 2]
    for a, b in zip(saved['s_orig'], saved['s_swap']):
        if not isinstance(a, list) or not isinstance(b, list) or len(a) != 3 or len(b) != 3 or not all(finite(v) for v in a + b):
            raise ValueError('Nonfinite or malformed answer scores')
        original.append(argmax(a))
        swapped.append(mapping[argmax(b)])
        free.append(argmax([f32(a[i] + b[mapping[i]]) for i in range(3)]))
    for key, values in [('pred_orig', original), ('pred_swap', swapped), ('pred_free', free)]:
        if saved[key] != values or not all(type(x) is int for x in saved[key]):
            raise ValueError('Saved ' + key + ' differs from scores')
    correct = sum(a == b for a, b in zip(gold, free))
    metrics = {'n': n, 'correct': correct, 'accuracy_percent': 100 * correct / n,
               'original_percent': 100 * sum(a == b for a, b in zip(gold, original)) / n,
               'swapped_percent': 100 * sum(a == b for a, b in zip(gold, swapped)) / n,
               'same_option_percent': 100 * sum(a == b for a, b in zip(original, swapped)) / n}
    if questions[0]['form'] == 'rev':
        groups = defaultdict(list)
        for i, question in enumerate(questions):
            groups[question['group']].append(i)
        values = []
        for indices in groups.values():
            left = [i for i in indices if gold[i] == 0]
            right = [i for i in indices if gold[i] == 1]
            if not left or not right:
                raise ValueError('Incomplete opposite-answer reversal group')
            values.append(sum(free[i] == 0 for i in left) / len(left) *
                          sum(free[i] == 1 for i in right) / len(right))
        metrics['reversal_groups'] = len(values)
        metrics['reversal_both_correct_macro_percent'] = 100 * statistics.mean(values)
    return metrics


def validate_evaluation(stage, plan, expected, sources):
    path = Path(stage['completion_receipt'])
    summary = read(path)
    if summary is None:
        progress = read(path.parent / 'progress.json')
        return {'status': 'pending', 'metrics': {}, 'issues': [],
                'completed_groups': len(progress.get('groups', {})) if isinstance(progress, dict) else 0}
    issues = []
    identity = summary.get('identity', {})
    if summary.get('status') != 'complete':
        issues.append('summary_not_complete')
    if identity.get('partial_smoke') is not False:
        issues.append('not_a_full_evaluation')
    if identity.get('data_sha256') != plan['artifacts']['evaluation']['sha256']:
        issues.append('evaluation_data_hash_mismatch')
    if identity.get('script_sha256') != plan['source_scripts']['evaluate']['sha256']:
        issues.append('evaluation_code_hash_mismatch')
    if identity.get('base_config_sha256') != plan['model']['config_sha256']:
        issues.append('model_config_hash_mismatch')
    if identity.get('model') != plan['model']['path']:
        issues.append('model_path_mismatch')
    command = stage['command']
    adapter = command[command.index('--adapter') + 1] if '--adapter' in command else None
    if identity.get('adapter') != adapter:
        issues.append('adapter_path_mismatch')
    if identity.get('n') != sum(len(v) for v in expected.values()):
        issues.append('evaluation_count_mismatch')
    if set(summary.get('groups', {})) != set(expected):
        issues.append('evaluation_group_coverage_mismatch')
    metrics = {}
    for name, questions in expected.items():
        prediction = path.parent / (name + '.json')
        try:
            saved = read(prediction)
            if saved is None:
                raise ValueError('Missing saved predictions')
            computed = score_group(saved, questions)
            recorded = summary.get('groups', {}).get(name, {})
            for key, value in computed.items():
                if not finite(recorded.get(key)) or abs(recorded[key] - value) > 1e-7:
                    raise ValueError('Summary metric mismatch: ' + key)
            metrics[name] = computed
            sources[str(prediction)] = sha(prediction)
        except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
            issues.append(name + ': ' + str(exc))
    sources[str(path)] = sha(path)
    return {'status': 'invalid' if issues else 'valid', 'metrics': {} if issues else metrics,
            'issues': issues, 'completed_groups': len(metrics)}


def value(metrics, key):
    field = 'reversal_both_correct_macro_percent' if key.endswith('__rev') else 'accuracy_percent'
    return metrics.get(key, {}).get(field)


def summarize(plan_path):
    plan = json.loads(Path(plan_path).read_text())
    root = Path(plan['root'])
    issues = []
    try:
        verify(plan)
    except (ValueError, OSError) as exc:
        issues.append('Frozen plan input failed verification: ' + str(exc))
    questions = json.loads(Path(plan['artifacts']['evaluation']['path']).read_text())
    expected = defaultdict(list)
    for q in questions:
        expected['__'.join((q['cohort'], q['split'], q['form']))].append(q)
    jobs, evaluations, sources = [], [], {}
    for planned in plan['jobs']:
        pipeline_path = Path(planned['output']) / 'pipeline_status.json'
        pipeline = read(pipeline_path) or {}
        pstatus = pipeline.get('status', 'pending')
        job = {'name': planned['name'], 'kind': planned['kind'], 'seed': planned.get('seed'),
               'level': planned.get('level'), 'status': pstatus, 'gpu': pipeline.get('gpu'),
               'current_stage': pipeline.get('current_stage'), 'issues': [], 'stages': []}
        if pipeline:
            sources[str(pipeline_path)] = sha(pipeline_path)
            if pipeline.get('job_name') != planned['name'] or pipeline.get('plan_sha256') != sha(plan_path):
                job['issues'].append('pipeline_identity_mismatch')
        observed = {s['name']: s for s in pipeline.get('stages', [])}
        if set(observed) - {s['name'] for s in planned['stages']}:
            job['issues'].append('unplanned_stage_receipt')
        for stage in planned['stages']:
            receipt = observed.get(stage['name'], {})
            state = receipt.get('status', 'pending')
            detail = {'name': stage['name'], 'status': state, 'issues': []}
            if receipt and receipt.get('command') != stage['command']:
                detail['issues'].append('stage_command_mismatch')
            if state == 'complete':
                if receipt.get('exit_code') != 0:
                    detail['issues'].append('complete_stage_nonzero_exit')
                if any(not Path(p).is_file() for p in stage['required_outputs']):
                    detail['issues'].append('complete_stage_missing_outputs')
            if stage['name'].startswith('eval_'):
                detail['evaluation'] = validate_evaluation(stage, plan, expected, sources)
                evaluations.append({'job': planned['name'], 'kind': planned['kind'],
                    'level': planned.get('level'), 'seed': planned.get('seed'), 'stage': stage['name'],
                    'pipeline_status': pstatus, 'stage_status': state, **detail['evaluation']})
                detail['issues'].extend(detail['evaluation']['issues'])
                if state == 'complete' and detail['evaluation']['status'] != 'valid':
                    detail['issues'].append('complete_stage_without_valid_evaluation')
            else:
                training = read(stage['completion_receipt'])
                if training:
                    config = training.get('configuration', {})
                    command = stage['command']
                    data_path = command[command.index('--data') + 1]
                    artifact = next((x for x in list(plan['levels'].values()) + [plan['artifacts']['sft']]
                                     if x['path'] == data_path), None)
                    if not artifact or config.get('data_sha256') != artifact['sha256']:
                        detail['issues'].append('training_data_hash_mismatch')
                    if config.get('script_sha256') != plan['source_scripts']['train']['sha256']:
                        detail['issues'].append('training_code_hash_mismatch')
                    if state == 'complete' and training.get('status') != 'complete':
                        detail['issues'].append('training_not_complete')
                    if stage['name'] == 'cpt' and state == 'complete' and training.get('global_step') != plan['budget']['cpt_max_steps']:
                        detail['issues'].append('cpt_update_budget_mismatch')
                elif state == 'complete':
                    detail['issues'].append('missing_training_receipt')
            job['stages'].append(detail)
        if pstatus == 'complete' and any(s['status'] != 'complete' for s in job['stages']):
            job['issues'].append('pipeline_complete_with_incomplete_stages')
        jobs.append(job)
    expected_eval_runs = sum(s['name'].startswith('eval_') for j in plan['jobs'] for s in j['stages'])
    valid_eval_runs = sum(e['status'] == 'valid' for e in evaluations)
    all_complete = bool(jobs) and not issues and all(j['status'] == 'complete' and not j['issues'] and
        all(s['status'] == 'complete' and not s['issues'] for s in j['stages']) for j in jobs) and valid_eval_runs == expected_eval_runs
    comparisons = []
    index = {(e['kind'], e['level'], e['stage'], e['seed']): e for e in evaluations if e['status'] == 'valid'}
    for kind, level, stage in [('sft_control', None, 'eval_sft')] + [
            ('cpt_then_sft', level, stage) for level in ('small', 'medium', 'full') for stage in ('eval_cpt', 'eval_sft')]:
        available = {seed: index[(kind, level, stage, seed)] for seed in (0, 1)
                     if (kind, level, stage, seed) in index}
        means, deltas = {}, {}
        if len(available) == 2:
            for key in KEYS:
                values = [value(available[seed]['metrics'], key) for seed in (0, 1)]
                if all(x is not None for x in values):
                    means[key] = {'mean_percent': statistics.mean(values),
                                  'seed_values_percent': dict(zip((0, 1), values))}
                if kind == 'cpt_then_sft' and stage == 'eval_sft':
                    controls = [index.get(('sft_control', None, 'eval_sft', seed)) for seed in (0, 1)]
                    control_values = [value(x['metrics'], key) if x else None for x in controls]
                    if all(x is not None for x in values + control_values):
                        differences = [a - b for a, b in zip(values, control_values)]
                        deltas[key] = {'mean_percentage_points': statistics.mean(differences),
                                      'paired_seed_differences': dict(zip((0, 1), differences))}
        comparisons.append({'kind': kind, 'level': level, 'stage': stage, 'available_seeds': sorted(available),
                            'both_seeds_valid': len(available) == 2, 'means': means,
                            'delta_vs_same_seed_no_cpt_sft': deltas})
    result = {'generated_utc': now(), 'plan_path': str(Path(plan_path).resolve()), 'plan_sha256': sha(plan_path),
        'all_complete_and_valid': all_complete, 'all_jobs_terminal': all(j['status'] in TERMINAL for j in jobs),
        'expected_jobs': len(jobs), 'expected_evaluation_runs': expected_eval_runs,
        'valid_evaluation_runs': valid_eval_runs, 'expected_groups_per_evaluation': len(expected),
        'expected_validated_groups_total': expected_eval_runs * len(expected),
        'issues': issues, 'jobs': jobs, 'evaluations': evaluations, 'seed_comparisons': comparisons,
        'source_sha256': sources, 'budget': plan['budget'],
        'validation_scope': 'Exact frozen IDs, source qids and gold; finite scores; float32 original/swapped/combined argmax; recomputed summary metrics including reversal pairs. Prompt hashes are checked for format; tokenized prompts are not regenerated here.'}
    atomic_json(root / 'RESULT_TABLE.json', result)
    lines = ['# UKB 证据规模实验', '', f"更新时间（UTC）：{result['generated_utc']}", '',
        f"完整且通过校验：{'是' if all_complete else '否'}；评测完成并通过校验 {valid_eval_runs}/{expected_eval_runs}。",
        '', '| 任务 | GPU | 状态 | 当前阶段 |', '|---|---:|---|---|']
    lines += [f"| {j['name']} | {j['gpu'] if j['gpu'] is not None else '—'} | {j['status']} | {j['current_stage'] or '—'} |" for j in jobs]
    lines += ['', '| 任务 / 阶段 | 校验状态 | ' + ' | '.join(LABELS) + ' |', '|---|---|' + '---:|' * len(KEYS)]
    for row in evaluations:
        values = [value(row['metrics'], key) for key in KEYS]
        lines.append('| ' + row['job'] + ' / ' + row['stage'] + ' | ' + row['status'] + ' | ' +
                     ' | '.join('—' if v is None else f'{v:.2f}' for v in values) + ' |')
    lines += ['', '两随机种子均通过校验后才报告均值；Δ 为 CPT→SFT 相对相同种子直接 SFT 的百分点差。', '',
              '| 方法 | 有效种子 | ' + ' | '.join(LABELS) + ' |', '|---|---|' + '---:|' * len(KEYS)]
    for row in comparisons:
        name = '直接 SFT' if row['kind'] == 'sft_control' else row['level'] + (' CPT' if row['stage'] == 'eval_cpt' else ' CPT→SFT')
        values = []
        for key in KEYS:
            metric = row['means'].get(key)
            delta = row['delta_vs_same_seed_no_cpt_sft'].get(key)
            cell = '—' if metric is None else f"{metric['mean_percent']:.2f}"
            if delta:
                cell += f" (Δ {delta['mean_percentage_points']:+.2f})"
            values.append(cell)
        lines.append('| ' + name + ' | ' + ','.join(map(str, row['available_seeds'])) + ' | ' + ' | '.join(values) + ' |')
    lines += ['', '分数为百分比；反转对为各组相反答案题对同时答对率的宏平均。缺失或无效评测不计为零。',
              '预算固定更新步数和物化样本数，未匹配 token 数或计算量。详细错误、原始数值与来源哈希见 RESULT_TABLE.json。', '']
    # Reuse the same atomic-write discipline for the human-readable table.
    from tempfile import NamedTemporaryFile
    import os
    with NamedTemporaryFile('w', dir=root, prefix='RESULT_TABLE.md.', delete=False) as handle:
        handle.write('\n'.join(lines))
        handle.flush()
        os.fsync(handle.fileno())
        temporary = handle.name
    os.replace(temporary, root / 'RESULT_TABLE.md')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'scaling_plan.json')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=float, default=60)
    parser.add_argument('--max-hours', type=float, default=12)
    args = parser.parse_args()
    if not 0 < args.interval <= 60 or not 0 < args.max_hours <= 24:
        parser.error('interval must be in (0,60], max-hours in (0,24]')
    started = time.monotonic()
    while True:
        result = summarize(args.plan)
        print(json.dumps({k: result[k] for k in ['generated_utc', 'all_complete_and_valid',
                                               'valid_evaluation_runs', 'expected_evaluation_runs']}), flush=True)
        if not args.watch or result['all_jobs_terminal'] or time.monotonic() - started >= args.max_hours * 3600:
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
