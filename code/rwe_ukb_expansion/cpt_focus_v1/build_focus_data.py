#!/usr/bin/env python3
"""Freeze paired CPT draw streams; no model training or frozen-source mutations."""
import argparse
import collections
import hashlib
import io
import json
from pathlib import Path
import random

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'composite_fix_v3/data'
STEPS = 17112
BATCH = 32
CHECKPOINTS = [2139, 4278, 8556, 17112]
PROTOCOL = 'paired-type-matched-full-candidate-pool-context-replay-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_value(seed, purpose):
    return int.from_bytes(hashlib.sha256(f'{PROTOCOL}|{seed}|{purpose}'.encode()).digest(), 'big')


def write_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f'Refusing to replace different frozen artifact: {path}')
        return
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(payload)
    temp.replace(path)


def write_json(path, obj):
    write_bytes(path, (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode())


def write_npy(path, arr):
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    write_bytes(path, buf.getvalue())


def canonical_record(row):
    return {key: value for key, value in row.items() if key not in {'id', 'sampling_cycle'}}


def load_pool(source=SOURCE):
    source = Path(source)
    paths = {'full_corpus': source / 'cpt_full.json',
             'ukb_pool': source / 'ukb_distinct_statements.json',
             'scaling_manifest': source / 'scaling_manifest.json',
             'correction_audit': source.parent / 'correction_audit.json',
             'ingredient_registry': source.parent / 'drug_ingredient_registry.json'}
    manifest = json.loads(paths['scaling_manifest'].read_text())
    if sha(paths['full_corpus']) != manifest['levels']['full']['sha256']:
        raise ValueError('Corrected full corpus hash mismatch')
    if sha(paths['ukb_pool']) != manifest['artifacts']['ukb_distinct_statements.json']['sha256']:
        raise ValueError('Corrected unique UKB pool hash mismatch')
    by_id = {}
    for row in json.loads(paths['full_corpus'].read_text()):
        key = (row['cohort'], row['evidence_id'])
        record = canonical_record(row)
        if key in by_id and by_id[key] != record:
            raise ValueError(f'Inconsistent source records for {key}')
        by_id[key] = record
    unique_ukb = json.loads(paths['ukb_pool'].read_text())
    if len(unique_ukb) != 19546:
        raise ValueError('Unexpected corrected UKB candidate count')
    for row in unique_ukb:
        if canonical_record(row) != by_id.get(('ukb', row['evidence_id'])):
            raise ValueError('Unique UKB source differs from materialized full corpus')
    pool = [by_id[key] for key in sorted(by_id)]
    if collections.Counter(row['cohort'] for row in pool) != {'ukb': 19546, 'mimic': 4331}:
        raise ValueError('Unexpected corrected unique candidate pools')
    if any(row['fold'] != 'D' for row in pool):
        raise ValueError('Only discovery-fold aggregate evidence is permitted')
    return pool, paths


def pool_groups(pool):
    groups = {'ukb_all': [], 'ukb_subgroup': [], 'mimic': []}
    for index, row in enumerate(pool):
        if row['cohort'] == 'mimic':
            groups['mimic'].append(index)
        elif row['cohort'] == 'ukb':
            where = row['effect']['where']
            if not isinstance(where, str) or not where:
                raise ValueError('Missing UKB context')
            groups['ukb_all' if where == 'all' else 'ukb_subgroup'].append(index)
        else:
            raise ValueError('Unknown cohort')
    return {key: np.asarray(values, dtype=np.int32) for key, values in groups.items()}


def cyclic_sequence(indices, count, seed, purpose):
    if not len(indices) or count < 0:
        raise ValueError('Invalid cyclic pool or draw count')
    out = np.empty(count, dtype=np.int32)
    for cycle, start in enumerate(range(0, count, len(indices))):
        shuffled = list(map(int, indices))
        random.Random(seed_value(seed, f'{purpose}|cycle={cycle}')).shuffle(shuffled)
        length = min(len(indices), count - start)
        out[start:start+length] = shuffled[:length]
    return out


def allocate_quota(total, weights, seed, purpose):
    """Largest-remainder integer quotas with deterministic tie breaking."""
    denominator = sum(weights.values())
    quota = {key: total * weight // denominator for key, weight in weights.items()}
    order = sorted(weights, key=lambda key: (-(total * weights[key] % denominator),
                                              seed_value(seed, purpose + '|' + key)))
    for key in order[:total - sum(quota.values())]:
        quota[key] += 1
    return quota


def typed_groups(pool):
    groups = collections.defaultdict(list)
    for index, row in enumerate(pool):
        if row['cohort'] == 'ukb':
            groups[(row['effect']['type'], row['effect']['where'] == 'all')].append(index)
    return {key: np.asarray(values, dtype=np.int32) for key, values in groups.items()}


def make_streams(pool, seed=0, steps=STEPS):
    groups = pool_groups(pool)
    n_ukb = steps * 16
    typed = typed_groups(pool)
    types = sorted({key[0] for key in typed})
    type_counts = {kind: sum(len(typed.get((kind, flag), [])) for flag in [True, False]) for kind in types}
    empty_sub = [kind for kind in types if (kind, False) not in typed]
    if empty_sub != ['drug_out'] or any((kind, True) not in typed for kind in types):
        raise ValueError('Unexpected empty type/context pool; re-specify the replay design')
    type_stream = np.empty(n_ukb, dtype=np.int32)
    natural_flags = np.empty(n_ukb, dtype=bool)
    replay_flags = np.empty(n_ukb, dtype=bool)
    type_cursors = collections.Counter()
    segment_audit = []
    previous = 0
    boundaries = sorted({cp for cp in CHECKPOINTS if cp <= steps} | {steps})
    for checkpoint in boundaries:
        start, stop = previous * 16, checkpoint * 16
        segment_draws = stop - start
        allocation = allocate_quota(segment_draws, type_counts, seed, f'types-to-{checkpoint}')
        segment = [i for i, kind in enumerate(types) for _ in range(allocation[kind])]
        random.Random(seed_value(seed, f'type-order-to-{checkpoint}')).shuffle(segment)
        segment = np.asarray(segment, dtype=np.int32)
        type_stream[start:stop] = segment
        replay_remaining = segment_draws // 2 - allocation['drug_out']
        non_drug_counts = {kind: n for kind, n in allocation.items() if kind != 'drug_out'}
        if not 0 <= replay_remaining <= sum(non_drug_counts.values()):
            raise ValueError('Cannot achieve replay50 with compulsory all-only effects')
        replay_all = allocate_quota(replay_remaining, non_drug_counts, seed, f'replay-to-{checkpoint}')
        replay_all['drug_out'] = allocation['drug_out']
        for type_index, kind in enumerate(types):
            local = np.flatnonzero(segment == type_index)
            denominator = type_counts[kind]
            numerator = len(typed[(kind, True)])
            offset = seed_value(seed, f'natural-context-offset|{kind}') % denominator
            occurrence = np.arange(type_cursors[kind], type_cursors[kind] + len(local), dtype=np.int64)
            natural_flags[start+local] = ((occurrence+1)*numerator+offset)//denominator > (occurrence*numerator+offset)//denominator
            # The common target r among the six nondegenerate types is adjusted
            # only by integer quotas to make each registered checkpoint exactly
            # 50% all-population. Within-type placements stay evenly spaced.
            local_denominator = len(local)
            local_offset = seed_value(seed, f'replay-context-offset|{kind}|{checkpoint}') % local_denominator
            occurrence = np.arange(local_denominator, dtype=np.int64)
            numerator = replay_all[kind]
            replay_flags[start+local] = ((occurrence+1)*numerator+local_offset)//local_denominator > (occurrence*numerator+local_offset)//local_denominator
            type_cursors[kind] += len(local)
        segment_audit.append({'start_step_exclusive': previous, 'end_step_inclusive': checkpoint,
                              'ukb_draws': segment_draws, 'type_counts': allocation,
                              'replay_all_counts_by_type': replay_all,
                              'replay_common_nondegenerate_probability_before_integer_rounding': replay_remaining / sum(non_drug_counts.values())})
        previous = checkpoint
    flags = {'natural': natural_flags, 'replay50': replay_flags}
    ukb_draws = {arm: np.empty(n_ukb, dtype=np.int32) for arm in flags}
    for type_index, kind in enumerate(types):
        for all_flag in [True, False]:
            if (kind, all_flag) not in typed:
                continue
            masks = {arm: (type_stream == type_index) & (arm_flags == all_flag) for arm, arm_flags in flags.items()}
            shared_draws = cyclic_sequence(typed[(kind, all_flag)], max(int(mask.sum()) for mask in masks.values()),
                                          seed, f'{kind}|all={all_flag}')
            for arm, mask in masks.items():
                ukb_draws[arm][mask] = shared_draws[:int(mask.sum())]
    mimic_draws = cyclic_sequence(groups['mimic'], n_ukb, seed, 'mimic')
    permutations = np.empty((steps, BATCH), dtype=np.int32)
    order_rng = random.Random(seed_value(seed, 'within-batch-shared-slot-permutations'))
    for step in range(steps):
        slots = list(range(BATCH))
        order_rng.shuffle(slots)
        permutations[step] = slots
    streams = {}
    for arm, ukb in ukb_draws.items():
        unpermuted = np.concatenate([ukb.reshape(steps, 16), mimic_draws.reshape(steps, 16)], axis=1)
        streams[arm] = np.take_along_axis(unpermuted, permutations, axis=1)
    return streams, groups, segment_audit


def describe_draws(pool, stream, groups, checkpoints=CHECKPOINTS):
    n_pool = len(pool)
    result = {}
    for checkpoint in checkpoints:
        if checkpoint > len(stream):
            continue
        prefix = stream[:checkpoint].reshape(-1)
        counts = np.bincount(prefix, minlength=n_pool)
        grouped = {}
        for key, indices in groups.items():
            exposure = counts[indices]
            grouped[key] = {'candidate_evidence': len(indices), 'draws': int(exposure.sum()),
                            'unique_seen': int(np.count_nonzero(exposure)),
                            'minimum_exposures_including_unseen': int(exposure.min()),
                            'maximum_exposures': int(exposure.max()),
                            'mean_exposures': float(exposure.mean())}
        by_context, by_type, by_type_context = collections.Counter(), collections.Counter(), collections.Counter()
        for index, count in enumerate(counts):
            if count and pool[index]['cohort'] == 'ukb':
                by_context[pool[index]['effect']['where']] += int(count)
                by_type[pool[index]['effect']['type']] += int(count)
                by_type_context[pool[index]['effect']['type'] + '|' + ('all' if pool[index]['effect']['where'] == 'all' else 'subgroup')] += int(count)
        result[str(checkpoint)] = {'total_rows': len(prefix), 'groups': grouped,
                                   'ukb_by_context_draws': dict(sorted(by_context.items())),
                                   'ukb_by_effect_type_draws': dict(sorted(by_type.items())),
                                   'ukb_by_effect_type_context_draws': dict(sorted(by_type_context.items()))}
    return result


def validate_streams(pool, streams, groups):
    mimic_mask = np.array([row['cohort'] == 'mimic' for row in pool])
    all_mask = np.array([row['cohort'] == 'ukb' and row['effect']['where'] == 'all' for row in pool])
    type_lookup = np.array([row.get('effect', {}).get('type', 'mimic') for row in pool])
    a, b = streams['natural'], streams['replay50']
    if a.dtype != np.int32 or b.dtype != np.int32 or a.shape != b.shape or a.shape[1] != BATCH:
        raise ValueError('Stream schema mismatch')
    if min(int(a.min()), int(b.min())) < 0 or max(int(a.max()), int(b.max())) >= len(pool):
        raise ValueError('Out-of-range pool index')
    mask_a, mask_b = mimic_mask[a], mimic_mask[b]
    if not np.array_equal(mask_a, mask_b) or not np.all(mask_a.sum(axis=1) == 16):
        raise ValueError('Cohort positions or per-step mixture mismatch')
    if not np.array_equal(a[mask_a], b[mask_b]):
        raise ValueError('Paired MIMIC draw trajectories differ')
    if not np.array_equal(type_lookup[a], type_lookup[b]):
        raise ValueError('Effect types differ at a paired step/slot')
    for checkpoint in CHECKPOINTS:
        if checkpoint <= len(b) and int(all_mask[b[:checkpoint]].sum()) != checkpoint * 8:
            raise ValueError('Replay50 is not exact at a prespecified checkpoint')
    balanced_groups = {'mimic': groups['mimic'], **{f'{kind}|all={flag}': indices for (kind, flag), indices in typed_groups(pool).items()}}
    for arm, stream in streams.items():
        if len(np.unique(stream)) != len(pool):
            raise ValueError(f'{arm} does not cover every candidate')
        for group, indices in balanced_groups.items():
            counts = np.bincount(stream.reshape(-1), minlength=len(pool))[indices]
            if int(counts.max() - counts.min()) > 1:
                raise ValueError(f'{arm}/{group} violates cyclic balanced exposure')
    return {'all_candidates_seen_each_arm': True, 'all_steps_exactly_16_ukb_16_mimic': True,
            'mimic_indices_identical_at_every_step_and_slot': True,
            'cohort_positions_identical_at_every_step_and_slot': True,
            'ukb_effect_type_identical_at_every_step_and_slot': True,
            'replay50_all_subgroup_draws_exactly_half_at_each_checkpoint': True,
            'within_type_context_stratum_exposure_range_at_most_one': True}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=SOURCE)
    ap.add_argument('--out', type=Path, default=HERE / 'data')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    pool, sources = load_pool(args.source)
    streams, groups, segments = make_streams(pool, args.seed)
    validation = validate_streams(pool, streams, groups)
    write_json(args.out / 'pool.json', pool)
    for arm, stream in streams.items():
        write_npy(args.out / f'stream_{arm}_seed{args.seed}.npy', stream)
    cumulative = {arm: describe_draws(pool, stream, groups) for arm, stream in streams.items()}
    manifest = {'protocol': PROTOCOL, 'seed': args.seed, 'steps': STEPS, 'batch_size': BATCH,
                'rows_per_arm': STEPS * BATCH, 'checkpoints': CHECKPOINTS,
                'builder_sha256': sha(__file__), 'source_sha256': {str(p.resolve()): sha(p) for p in sources.values()},
                'pool': {'path': 'pool.json', 'sha256': sha(args.out / 'pool.json'), 'records': len(pool),
                         'groups': {key: len(indices) for key, indices in groups.items()}},
                'streams': {arm: {'path': f'stream_{arm}_seed{args.seed}.npy',
                                  'sha256': sha(args.out / f'stream_{arm}_seed{args.seed}.npy'),
                                  'dtype': 'int32', 'shape': list(stream.shape)} for arm, stream in streams.items()},
                'draw_contract': {'index': 'stream[step_index, slot] is the zero-based pool.json index',
                                  'step_index': 'zero-based; checkpoint values count completed optimizer updates',
                                  'slot': 'zero-based logical batch slot; batch size32 means16 UKB and16 MIMIC',
                                  'draw_id': 'derive as {arm}|seed{seed}|step{step_index+1:05d}|slot{slot:02d}',
                                  'loader': 'Consume rows in the supplied step/slot order. Disable Trainer/DataLoader shuffling, replacement sampling and epoch reshuffling. With gradient accumulation, consecutive microbatches must compose this exact logical batch.',
                                  'mimic': 'Identical pool indices at every matching MIMIC step/slot in both arms.'},
                'sampling': {'natural_all_fraction': len(groups['ukb_all']) / (len(groups['ukb_all']) + len(groups['ukb_subgroup'])),
                             'type_schedule': 'Identical effect type at each paired UKB slot. Per registered checkpoint interval, largest-remainder quotas preserve the natural full-pool effect-type proportions, with deterministic shuffled ordering.',
                             'natural_schedule': 'Within each effect type, an exact integer low-discrepancy schedule uses the source all/context proportion; prefix count error is less than one draw per type.',
                             'replay50_all_fraction': .5,
                             'replay_common_nondegenerate_probability_nominal': (0.5 - 84/19546)/(1 - 84/19546),
                             'replay_schedule': 'drug_out has no subgroup candidates and remains100% all. All other types share a common all probability near0.49784, with largest-remainder integer quotas making aggregate all/subgroup exactly50:50 at each checkpoint. The tiny per-interval adjustment and actual type-specific integer counts are recorded below.',
                             'segments': segments,
                             'evidence_order': 'Each effect-type/context stratum cycles through seeded independent permutations without replacement. Both arms use the same stratum sequences, consumed at different rates.',
                             'batch_order': 'Shared deterministic random permutation of16 UKB then16 MIMIC slots for each update.'},
                'actual_cumulative_exposures': cumulative, 'validation': validation,
                'limitations': ['The two arms share all19546 UKB evidence candidates and all4331 MIMIC candidates. Replay changes exposure weights, not candidate coverage.',
                                'All means the source effect where=all definition; subgroup means every other source context. No new evidence text or new clinical inference is generated.',
                                'Effect-type trajectories are exactly paired; within each type, changing all/subgroup exposure also changes the weights of specific facts. It does not hold unique-fact exposure fixed.',
                                'Subgroup categories retain their original evidence-count proportions within each effect type through cyclic sampling. No matching by estimated effect, CI direction, model predictions or validation outcomes is used.',
                                'The50:50 cohort mixture is by examples, not by tokens. Report realized unmasked tokens and runtime separately; fixed batches do not guarantee equal FLOPs.',
                                'Longer CPT increases UKB and MIMIC exposure together. This alone cannot prove that an effect comes specifically from UKB repeats.',
                                'This data builder does not choose a learning-rate schedule, validation criterion, checkpoint or launch training. Those must be fixed in a separate training protocol.']}
    write_json(args.out / 'manifest.json', manifest)
    print(json.dumps({'manifest_sha256': sha(args.out / 'manifest.json'), 'pool_size': len(pool),
                      'rows_per_arm': STEPS * BATCH, 'candidate_groups': manifest['pool']['groups'],
                      'checkpoint_exposures': {arm: {step: x['groups'] for step, x in summaries.items()}
                                               for arm, summaries in cumulative.items()}}, indent=2))


if __name__ == '__main__':
    main()
