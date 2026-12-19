#!/usr/bin/env python3
"""Check a completed discovery-only evidence expansion against its frozen inputs."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

from entity_registry import EntityRegistry


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path(__file__).parent/'evidence')
    ap.add_argument('--registry', type=Path, default=Path(__file__).parent/'registry.json')
    args = ap.parse_args()
    status = json.loads((args.out/'status.json').read_text())
    assert status['status'] == 'complete' and status['mode'] == 'run', 'Full expansion has not completed'
    assert status['registry_sha256'] == sha(args.registry), 'Registry changed during expansion'
    for source, expected in status['source_sha256'].items():
        assert sha(source) == expected, f'Source changed: {source}'
    reg = EntityRegistry.load(args.registry)
    path = args.out/'effects_D.jsonl'
    assert sha(path) == status['effects_sha256'], 'Output hash mismatch'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == status['effects']
    assert len({r['id'] for r in rows}) == len(rows)
    assert len({json.dumps(r['canonical_effect'], sort_keys=True) for r in rows}) == len(rows)
    for row in rows:
        assert row['cohort'] == 'ukb' and row['fold'] == 'D'
        assert reg.allowed_claim(row['effect']), row['id']
        assert math.isfinite(row['d']) and math.isfinite(row['se']) and row['se'] > 0
        assert row['provenance'] and all(p['path'] for p in row['provenance'])
        assert not ({'eid', 'patient_id', 'person_id', 'records', 'gold', 'label1', 'label2'} & row.keys())
    conflicts = [r['id'] for r in rows if r.get('alternate_estimates')]
    assert not conflicts, f'Conflicting duplicate estimates need resolution: {conflicts[:5]}'
    entities = collections.defaultdict(set)
    for r in rows:
        for kind, name in r['entities']: entities[kind].add(reg.canonical(kind, name))
    result = {'passed': True, 'n_effects': len(rows), 'effects_sha256': sha(path),
              'registry_sha256': sha(args.registry), 'conflicting_duplicates': len(conflicts),
              'by_type': dict(collections.Counter(r['effect']['type'] for r in rows)),
              'by_population': dict(collections.Counter(r['effect']['where'] for r in rows)),
              'by_first_source': dict(collections.Counter(r['source_kind'] for r in rows)),
              'entity_counts': {k:len(v) for k,v in entities.items()},
              'source_hashes_unchanged': True, 'heldout_entity_filter_passed': True,
              'all_numeric_evidence_from_discovery_D': True,
              'scope': 'Known aliases/exclusion components; not a certificate that all biomedical synonyms are resolved.'}
    (args.out/'quality_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
