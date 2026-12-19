#!/usr/bin/env python3
"""Validate focus checkpoints; select only by four-group validation macro accuracy."""
import argparse
from collections import defaultdict
import datetime
from fractions import Fraction
import json
import math
from pathlib import Path

from pilot_plan import HERE, ARMS, STEPS, VAL_GROUPS, verify
from scaling_plan import atomic_json, sha
from summarize_scaling import score_group


def group_questions(questions):
    groups = defaultdict(list)
    for row in questions:
        groups['__'.join((row['cohort'], row['split'], row['form']))].append(row)
    return groups


def validate_groups(folder, summary, questions, artifact, plan, checkpoint, receipt):
    expected = group_questions(questions)
    identity = summary['identity']
    if summary['status'] != 'complete' or identity.get('partial_smoke') is not False or set(summary['groups']) != set(expected):
        raise ValueError('Incomplete evaluation groups')
    for key, value in [('data_sha256', artifact['sha256']), ('n', len(questions)), ('adapter', checkpoint),
                       ('script_sha256', plan['source_scripts']['evaluate']['sha256']),
                       ('base_config_sha256', plan['model']['config_sha256'])]:
        if identity.get(key) != value:
            raise ValueError('Evaluation identity mismatch: ' + key)
    expected_hashes = {key: receipt['files'][key] for key in ('adapter_config.json', 'adapter_model.safetensors')}
    if identity['adapter_sha256'] != expected_hashes:
        raise ValueError('Evaluated checkpoint differs from committed adapter')
    metrics = {}
    for group, refs in expected.items():
        saved = json.loads((folder / (group + '.json')).read_text())
        measured = score_group(saved, refs)
        if any(not math.isclose(summary['groups'][group][k], value, abs_tol=1e-7) for k, value in measured.items()):
            raise ValueError('Stored metrics differ from raw predictions: ' + group)
        metrics[group] = measured
    return metrics


def validate_numeric(value, pairs, plan):
    if value.get('status') != 'complete' or value.get('pairs_sha256') != plan['artifacts']['numeric_pairs']['sha256'] or value.get('scorer_sha256') != plan['artifacts']['numeric_scorer']['sha256']:
        raise ValueError('Numeric scorer/data identity mismatch')
    if value.get('pair_count') != len(pairs) or [r['pair_id'] for r in value['results']] != [p['pair_id'] for p in pairs]:
        raise ValueError('Incomplete numeric pair coverage')
    aggregates = defaultdict(list)
    for pair, result in zip(pairs, value['results']):
        for key in ('evidence_id', 'split', 'present_in_cpt', 'donor_source', 'donor_evidence_id', 'donor_present_in_cpt', 'reciprocal_pair'):
            if result[key] != pair[key]:
                raise ValueError('Numeric pair provenance mismatch')
        computed = {}
        for kind in ('true', 'foil'):
            total, count = 0.0, 0
            for field in ('point', 'low', 'high'):
                item = result[kind]['fields'][field]
                values = item['token_logprobs']
                n = len(pair[kind]['numeric_token_indices'][field])
                if len(values) != n or not all(math.isfinite(x) for x in values) or item['token_count'] != n:
                    raise ValueError('Numeric token coverage/values invalid')
                if not math.isclose(item['sum_logprob'], sum(values), abs_tol=1e-6) or not math.isclose(item['mean_logprob'], sum(values) / n, abs_tol=1e-6):
                    raise ValueError('Numeric field score mismatch')
                total += sum(values); count += n
            computed[kind] = total / count
            if not math.isclose(result[kind]['mean_logprob'], computed[kind], abs_tol=1e-6):
                raise ValueError('Numeric total score mismatch')
        margin = computed['true'] - computed['foil']
        point = result['true']['fields']['point']['mean_logprob'] - result['foil']['fields']['point']['mean_logprob']
        if not math.isclose(result['numeric_mean_logprob_margin'], margin, abs_tol=1e-6) or not math.isclose(result['point_mean_logprob_margin'], point, abs_tol=1e-6):
            raise ValueError('Numeric contrast mismatch')
        for key in (pair['split'] + '|all', pair['split'] + '|' + pair['donor_source']):
            aggregates[key].append((margin, point))
    return {key: {'n': len(rows), 'mean_numeric_margin': sum(r[0] for r in rows) / len(rows),
                  'mean_point_margin': sum(r[1] for r in rows) / len(rows),
                  'true_preference_percent': 100 * sum(r[0] > 0 for r in rows) / len(rows),
                  'point_true_preference_percent': 100 * sum(r[1] > 0 for r in rows) / len(rows)}
            for key, rows in aggregates.items()}


def rank_evaluations(rows):
    """Exact rational ranking; no approximate tie threshold and no diagnostic tie-break."""
    def key(row):
        macro = sum(Fraction(row['validation_groups'][g]['correct'], row['validation_groups'][g]['n']) for g in VAL_GROUPS) / 4
        return -macro, row['step'], ARMS.index(row['arm'])
    return sorted(rows, key=key)


def summarize(plan_path):
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text()); verify(plan, check_weights=False)
    digest = sha(plan_path); root = Path(plan['root'])
    validation = json.loads(Path(plan['artifacts']['validation']['path']).read_text())
    probes = json.loads(Path(plan['artifacts']['probes']['path']).read_text())
    pairs = json.loads(Path(plan['artifacts']['numeric_pairs']['path']).read_text())
    if any(q['split'] != 'val' for q in validation) or set(group_questions(validation)) != set(VAL_GROUPS):
        raise ValueError('Selection data must be the four validation groups')
    baseline_summary = json.loads(Path(plan['artifacts']['prior_base_summary']['path']).read_text())
    if (baseline_summary.get('status') != 'complete' or baseline_summary['identity'].get('adapter') is not None or
            baseline_summary['identity'].get('data_sha256') != plan['prior_base_evaluation_data_sha256']):
        raise ValueError('Existing base evaluation identity mismatch')
    baseline_groups = {}
    for group, refs in group_questions(validation).items():
        measured = score_group(json.loads(Path(plan['artifacts']['prior_base:' + group]['path']).read_text()), refs)
        if any(not math.isclose(measured[k], baseline_summary['groups'][group][k], abs_tol=1e-7) for k in measured):
            raise ValueError('Base validation scores differ from saved predictions')
        baseline_groups[group] = measured
    baseline = {'groups': baseline_groups,
                'validation_macro_percent': float(100 * sum(Fraction(baseline_groups[g]['correct'], baseline_groups[g]['n']) for g in VAL_GROUPS) / 4),
                'ukb_validation_mean_percent': sum(baseline_groups[g]['accuracy_percent'] for g in VAL_GROUPS if g.startswith('ukb')) / 2,
                'mimic_validation_mean_percent': sum(baseline_groups[g]['accuracy_percent'] for g in VAL_GROUPS if g.startswith('mimic')) / 2}
    rows, training = [], []
    for job in plan['jobs']:
        path = Path(job['training_output']) / 'status.json'
        value = json.loads(path.read_text()) if path.exists() else {}
        valid = False
        if value.get('status') == 'complete':
            conf = value['configuration']
            final = Path(plan['checkpoints'][job['name']]['17112']['receipt'])
            valid = (value.get('global_step') == 17112 and conf.get('arm') == job['name'] and
                     conf.get('manifest_sha256') == plan['manifest']['sha256'] and
                     value.get('final_receipt_sha256') == sha(final))
        training.append({'arm': job['name'], 'status': value.get('status', 'pending'), 'complete_and_valid': valid,
                         'global_step': value.get('global_step'), 'observed_rows': value.get('observed_rows'),
                         'observed_unmasked_tokens': value.get('observed_unmasked_tokens')})
    for step in STEPS:
        for arm in ARMS:
            entry = plan['checkpoints'][arm][str(step)]; out = Path(entry['eval_output'])
            row = {'key': f'{arm}:{step}', 'arm': arm, 'step': step, 'valid': False, 'status': 'pending', 'issues': []}
            status_path = out / 'status.json'
            if status_path.exists():
                status = json.loads(status_path.read_text()); row['status'] = status.get('status')
                if status.get('status') == 'complete':
                    try:
                        summary_path = out / 'summary.json'; summary = json.loads(summary_path.read_text())
                        receipt_path = Path(entry['receipt']); receipt = json.loads(receipt_path.read_text())
                        process = json.loads((out / 'eval_process.json').read_text())
                        for item in (status, summary, process):
                            if item.get('status') != 'complete' or item.get('plan_sha256') != digest or item.get('arm') != arm or item.get('step') != step:
                                raise ValueError('Evaluation receipt identity/status mismatch')
                        command = [plan['python'], plan['helpers']['evaluate_checkpoint.py']['path'], '--plan', str(plan_path),
                                   '--arm', arm, '--step', str(step), '--out', str(out)]
                        if process.get('exit_code') != 0 or process.get('command') != command or process.get('gpu') != '3':
                            raise ValueError('Evaluation process command/exit/device mismatch')
                        if status.get('summary_sha256') != sha(summary_path) or summary.get('base_inventory_sha256') != plan['base_inventory']['sha256']:
                            raise ValueError('Summary/base inventory seal mismatch')
                        if any(item.get('checkpoint_receipt_sha256') != sha(receipt_path) for item in (status, summary)):
                            raise ValueError('Checkpoint receipt seal mismatch')
                        if receipt.get('arm') != arm or receipt.get('global_step') != step or receipt.get('status') != 'complete' or receipt.get('manifest_sha256') != plan['manifest']['sha256'] or receipt.get('observed_rows') != step * 32:
                            raise ValueError('Checkpoint identity/stream consumption mismatch')
                        for name in ('adapter_config.json', 'adapter_model.safetensors'):
                            if sha(Path(entry['path']) / name) != receipt['files'][name]:
                                raise ValueError('Checkpoint adapter changed')
                        vg = validate_groups(out / 'validation', summary['validation'], validation, plan['artifacts']['validation'], plan, entry['path'], receipt)
                        pg = validate_groups(out / 'probes', summary['probes'], probes, plan['artifacts']['probes'], plan, entry['path'], receipt)
                        numeric = validate_numeric(summary['numeric'], pairs, plan)
                        macro = sum(Fraction(vg[g]['correct'], vg[g]['n']) for g in VAL_GROUPS) / 4
                        row.update(valid=True, status='valid', validation_groups=vg, validation_macro_percent=float(100 * macro),
                                   validation_macro_fraction={'numerator': macro.numerator, 'denominator': macro.denominator},
                                   ukb_validation_mean_percent=sum(vg[g]['accuracy_percent'] for g in VAL_GROUPS if g.startswith('ukb')) / 2,
                                   mimic_validation_mean_percent=sum(vg[g]['accuracy_percent'] for g in VAL_GROUPS if g.startswith('mimic')) / 2,
                                   probe_groups=pg, numeric=numeric, observed_exposure=receipt.get('exposure'),
                                   observed_unmasked_tokens=receipt.get('observed_unmasked_tokens'), checkpoint_receipt_sha256=sha(receipt_path))
                    except (KeyError, ValueError, TypeError, OSError) as exc:
                        row.update(status='invalid', issues=[str(exc)])
            rows.append(row)
    valid_rows = [r for r in rows if r['valid']]
    all_complete = len(valid_rows) == 8 and all(t['complete_and_valid'] for t in training)
    selected = None
    if all_complete:
        winner = rank_evaluations(valid_rows)[0]
        selected = {k: winner[k] for k in ['arm', 'step', 'validation_macro_percent', 'validation_macro_fraction', 'ukb_validation_mean_percent', 'mimic_validation_mean_percent']}
        selected['minus_base_percentage_points'] = {k: winner[k] - baseline[k] for k in
            ('validation_macro_percent', 'ukb_validation_mean_percent', 'mimic_validation_mean_percent')}
        selected['interpretation'] = 'Highest validation score among eight exploratory candidates; this alone does not establish improved general ability or independent test confirmation.'
    result = {'schema': 'cpt-focus-pilot-results-v1', 'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'plan_sha256': digest, 'training': training, 'evaluations': rows, 'valid_evaluations': len(valid_rows),
              'expected_evaluations': 8, 'all_complete_and_valid': all_complete, 'selected': selected, 'base_validation': baseline,
              'selection_rule': plan['selection'], 'scope': plan['scope'],
              'limitations': ['Selection is validation-only and waits for all eight valid checkpoints and both complete trajectories.',
                             'Single seed exploratory pilot; inspected historical tests are not a new untouched confirmation.',
                             'Probe and numeric scores diagnose selected training facts and never enter the selection metric.',
                             'Both arms start fresh and share the 17112-step cosine schedule; old 2139-step cosine checkpoints are not paired initializations.']}
    atomic_json(root / 'FOCUS_RESULTS.json', result)
    lines = ['# CPT focus pilot', '', f'有效 checkpoint 评测：{len(valid_rows)}/8；两臂训练完成：{sum(t["complete_and_valid"] for t in training)}/2。', '',
             '只在全部完成后按四个 validation accuracy 等权宏平均选择；精确并列先取更早 step，再取 natural。Probe/numeric 不参与选择。', '',
             '| Arm | Step | 状态 | Val 四组均值 | UKB Val 均值 | MIMIC Val 均值 |', '|---|---:|---|---:|---:|---:|']
    lines.append(f'| base | — | 已有基线 | {baseline["validation_macro_percent"]:.3f} | {baseline["ukb_validation_mean_percent"]:.3f} | {baseline["mimic_validation_mean_percent"]:.3f} |')
    for row in rows:
        values = [f'{row[k]:.3f}' if row['valid'] else '—' for k in ['validation_macro_percent', 'ukb_validation_mean_percent', 'mimic_validation_mean_percent']]
        lines.append(f'| {row["arm"]} | {row["step"]} | {row["status"]} | ' + ' | '.join(values) + ' |')
    lines += ['', '| Arm / Step | Probe 分组 | 准确率 | 换序一致率 |', '|---|---|---:|---:|']
    for row in valid_rows:
        for group, metrics in row['probe_groups'].items():
            lines.append(f'| {row["arm"]} / {row["step"]} | {group} | {metrics["accuracy_percent"]:.2f} | {metrics["same_option_percent"]:.2f} |')
    lines += ['', '| Arm / Step | 数值分组 | N | 数值 margin | 点估计 margin |', '|---|---|---:|---:|---:|']
    for row in valid_rows:
        for group, metrics in row['numeric'].items():
            lines.append(f'| {row["arm"]} / {row["step"]} | {group} | {metrics["n"]} | {metrics["mean_numeric_margin"]:+.4f} | {metrics["mean_point_margin"]:+.4f} |')
    lines += ['', ('已选：' + json.dumps(selected, ensure_ascii=False)) if selected else '尚未选择：需全部八项评测及两条训练轨迹完整有效。', '',
              '单种子探索性 CPT pilot；不运行 SFT/RL，不读取 test 作本轮选择，不声称独立确认性 test 结果。新旧训练轨迹的学习率日程不同。', '']
    lines += ['选择结果仅表示八个候选中的 validation 最优，不自动意味着能力提升；完整四组基线及 selected−base 差值见 JSON。', '']
    temporary = root / 'FOCUS_RESULTS.md.tmp'; temporary.write_text('\n'.join(lines)); temporary.replace(root / 'FOCUS_RESULTS.md')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'training/pilot_plan.json')
    args = parser.parse_args()
    result = summarize(args.plan)
    print(json.dumps({k: result[k] for k in ['all_complete_and_valid', 'valid_evaluations', 'selected']}, indent=2))


if __name__ == '__main__':
    main()
