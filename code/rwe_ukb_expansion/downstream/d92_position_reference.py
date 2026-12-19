#!/usr/bin/env python3
"""Fixed-choice references for the existing pair-balanced test metric.

No fitting or model inference. All original DATA/G selections, canonical-winner
classes and group weights come from d25. Always-first/second choose the displayed
A/B option. Canonical-first/second choose a fixed semantic member of each pair.
Only the latter have the exact-50 guarantee for this metric. These references
do not establish prompt-order stability of any evaluated model.
Usage: python d92_position_reference.py -> out/position_reference.json
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import d25_within_pair as P

H = Path(__file__).resolve().parent
out = {'sets': {}, 'source_sha256': {}}
for name, data in P.DATA.items():
    q, groups = data['Q'], data['G']
    v = {
        'always_first': np.array([float(x['gold'] == 0) for x in q]),
        'always_second': np.array([float(x['gold'] == 1) for x in q]),
        'canonical_first': np.array([float(P.win(x) == P.key(x)[1]) for x in q]),
        'canonical_second': np.array([float(P.win(x) == P.key(x)[2]) for x in q]),
    }
    scores = {k: P.bal(values, groups) for k, values in v.items()}
    assert scores['canonical_first'] == scores['canonical_second'] == 50.0
    assert abs(scores['always_first'] + scores['always_second'] - 100.0) < 1e-10
    out['sets'][name] = dict(directional_questions=len(q), mixed_pairs=len(groups), mixed_questions=data['nq'], **scores)
for name in ('suite.json', 'd25_within_pair.py', Path(__file__).name):
    out['source_sha256'][name] = hashlib.sha256((H / name).read_bytes()).hexdigest()
path = H / 'out/position_reference.json'
path.write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out['sets'], indent=2))
