#!/usr/bin/env python3
"""Freeze known entity aliases and held-out exclusion components without reading patients.

Exact aliases and conservative exclusion links are separate. The registry protects
all disease/variant/drug roles in the unchanged evaluation questions, including
their known source clusters and cross-cohort mappings. Biomarker endpoints may be
shared, but subgroup definitions that restate a protected condition are excluded.
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
from pathlib import Path
import re

DEFAULT_SOURCE = Path('/path/to/workspace/CVD_ModelBased/discovery')
DEFAULT_FROZEN = Path('/path/to/workspace/rwe_posttraining_20261130/data')
KINDS = {'C': 'cond', 'G': 'gene', 'R': 'drug'}
FAMILY_TARGET = {'B2C': 'bio', 'C2B': 'bio', 'C2D': 'cond', 'G2C': 'gene',
                 'G2B': 'bio', 'G2D': 'cond', 'R2B': 'bio'}
WORDS = {'and', 'or', 'not', 'all', 'True', 'False', 'isna', 'notna', 'isnull', 'notnull'}


def normalized(name):
    return re.sub(r'[^a-z0-9]+', '', str(name).lower())


def literal_assignment(path, name):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f'{name} is absent from {path}')


def pid_entity(pid):
    if not isinstance(pid, str) or len(pid) < 3 or pid[1] != '_' or pid[0] not in KINDS:
        raise ValueError(f'Unrecognized problem ID: {pid!r}')
    return KINDS[pid[0]], pid[2:]


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def build_registry(source_root=DEFAULT_SOURCE, frozen_data_dir=DEFAULT_FROZEN):
    source_root, frozen_data_dir = Path(source_root), Path(frozen_data_dir)
    paths = {
        'table': source_root / 'out/rl/table2.json',
        'grid': source_root / 'out/rl/grid.json',
        'catalogue': source_root / 'out/entities_D.json',
        'mimic_split': source_root / 'out/mimic/split.json',
        'eval': frozen_data_dir / 'eval_questions.json',
        'sft': frozen_data_dir / 'sft_joint.json',
        'ukb_within': source_root / 'out/rl/judge_questions.json',
        'ukb_cross': source_root / 'out/rl/judge_questions_x.json',
        'old_manifest': frozen_data_dir / 'manifest.json',
        'condition_names': source_root / 'kgx/k10_map.py',
        'design': source_root / 'dv_spec.py',
        'clusters': source_root / 'dv_env.py',
        'cross_cohort': source_root / 'mimic/m45_concordance.py',
    }
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()}
    read = lambda k: json.loads(paths[k].read_text())
    table, grid, catalogue, mimic, questions = (read(k) for k in ['table', 'grid', 'catalogue', 'mimic_split', 'eval'])
    names = literal_assignment(paths['condition_names'], 'COND')
    same = literal_assignment(paths['design'], 'SAME')
    links = literal_assignment(paths['clusters'], 'LINKS') + literal_assignment(paths['clusters'], 'XLINKS')
    cross = literal_assignment(paths['cross_cohort'], 'MAP')
    known = {k: set() for k in ['cond', 'gene', 'drug', 'bio', 'mimic']}
    known['cond'].update(catalogue['conditions'])
    known['drug'].update(catalogue['drugs'])
    known['mimic'].update(mimic)
    columns = set(catalogue['columns'])
    known['gene'].update(c[2:] for c in columns if c.startswith('g_'))
    for v in table.values():
        known[v['kind']].add(v['entity'])
    for pid, cells in grid.items():
        for c in cells:
            known[FAMILY_TARGET[c['fam']]].add(c['target'])
    held = set()
    question_roles = {}
    training_roles = {}
    for q in questions:
        if q['cohort'] == 'mimic':
            if q['split'] == 'seen':
                continue
            entities = {('mimic', n) for n in q['condition_entities']}
        else:
            meta, fam = q['metadata'], q['family']
            entities = {pid_entity(meta[k]) for k in ['pid', 'pid_b'] if k in meta}
            targets = [meta[k] for k in (['a', 'b'] if q['form'] == 'within' else ['target'])]
            entities.update((FAMILY_TARGET[fam], t) for t in targets)
            entities.update(('cond', n) for n in q['condition_entities'])
        for kind, name in entities:
            known[kind].add(name)
            if kind != 'bio':
                held.add((kind, name))
        question_roles[q['id']] = sorted([list(x) for x in entities if x[0] != 'bio'])
    ukb_question_lookup = {}
    for form, key in [('within', 'ukb_within'), ('cross', 'ukb_cross')]:
        for q in read(key):
            ukb_question_lookup[q['qid']] = (form, q)
    for row in read('sft'):
        if row['cohort'] == 'mimic':
            entities = {('mimic', n) for n in row['condition_entities']}
        else:
            form, q = ukb_question_lookup[row['qid']]
            entities = {pid_entity(q[k]) for k in ['pid', 'pid_b'] if k in q}
            targets = [q[k] for k in (['a', 'b'] if form == 'within' else ['target'])]
            entities.update((FAMILY_TARGET[q['fam']], t) for t in targets)
        for kind, name in entities:
            known[kind].add(name)
        training_roles[row['id']] = sorted([list(x) for x in entities])
    # All source validation/test nodes remain protected even if not selected in a question.
    held.update((v['kind'], v['entity']) for v in table.values() if v['split'] != 'train')
    held.update(('mimic', n) for n, v in mimic.items() if v['split'] != 'train')
    alias = UnionFind()
    for k, values in known.items():
        for n in values:
            alias.find(f'{k}:{n}')
    exact_aliases = []
    buckets = collections.defaultdict(list)
    for n in sorted(known['cond']):
        # These are source-maintained display names, not inferred KG matches.
        label = names.get(n, n)
        if label:
            buckets[normalized(label)].append(n)
    for ns in buckets.values():
        ns.sort()
        for n in ns[1:]:
            alias.join('cond:' + ns[0], 'cond:' + n)
            exact_aliases.append({'a': ns[0], 'b': n, 'source': 'source display-name normalized exact equality'})
    # Reciprocal h_* entries in SAME explicitly encode outcome/history aliases.
    for a, values in same.items():
        if a not in known['cond']:
            continue
        for value in values:
            if value.startswith('h_'):
                b = value[2:]
                if b in known['cond'] and a in same.get(b, set()):
                    alias.join('cond:' + a, 'cond:' + b)
                    exact_aliases.append({'a': a, 'b': b, 'source': 'dv_spec.SAME reciprocal outcome/history alias'})
    canon = {k: {n: alias.find(f'{k}:{n}').split(':', 1)[1] for n in sorted(ns)} for k, ns in known.items()}
    node = lambda k, n: k + ':' + canon[k][n]
    component = UnionFind()
    edges = []
    def connect(a, b, reason):
        component.join(a, b)
        edges.append({'a': a, 'b': b, 'reason': reason})
    for k, ns in known.items():
        if k != 'bio':
            for n in ns:
                component.find(node(k, n))
    for pid, v in table.items():
        connect(node(v['kind'], v['entity']), 'ukb_cluster:' + v['cluster'], 'source UKB cluster')
    for group in links:
        nodes = []
        for pid in group:
            kind, n = pid_entity(pid)
            if n in known[kind]:
                nodes.append(node(kind, n))
        for n in nodes[1:]:
            connect(nodes[0], n, 'source LINKS/XLINKS disease/gene/drug exclusion group')
    for n, v in mimic.items():
        connect(node('mimic', n), 'mimic_family:' + n.split('.')[0], 'MIMIC integer phecode family')
        connect(node('mimic', n), 'mimic_cluster:' + v['cluster'], 'MIMIC source cluster')
    by_name = collections.defaultdict(list)
    for n, v in mimic.items():
        by_name[normalized(v['name'])].append(n)
    for u in known['cond']:
        label = names.get(u, u)
        ms = by_name.get(normalized(label or u), [])
        if len(ms) == 1:
            connect(node('cond', u), node('mimic', ms[0]), 'cross-cohort source display-name exact equality')
        if u in cross and cross[u] in mimic:
            connect(node('cond', u), node('mimic', cross[u]), 'source manually specified UKB/MIMIC mapping')
    # Preserve the previous audited additions as exclusion links, not semantic aliases.
    for u, m in read('old_manifest')['mapping'].items():
        if u in known['cond'] and m in mimic:
            connect(node('cond', u), node('mimic', m), 'previous frozen known cross-cohort mapping')
    # Distinct named conditions which restate/overlap are exclusions, not merged labels.
    for a, values in same.items():
        if a not in known['cond']:
            continue
        for value in values:
            b = value[2:] if value.startswith('h_') else value
            if b in known['cond']:
                connect(node('cond', a), node('cond', b), 'dv_spec.SAME explicit condition overlap')
    held_components = {component.find(node(k, n)) for k, n in held}
    blocked = {k: sorted(n for n in known[k] if component.find(node(k, n)) in held_components)
               for k in known if k != 'bio'}
    variables = collections.defaultdict(set)
    subgroup_variables = collections.defaultdict(set)
    for n in known['cond']:
        variables['h_' + n].add(('cond', n))
        variables['E_' + n].add(('cond', n))
        variables['T_' + n].add(('cond', n))
        variables[n].add(('cond', n))
    for n in known['gene']:
        variables['g_' + n].add(('gene', n))
    for n in known['drug']:
        variables['on_' + n].add(('drug', n))
        if n not in known['bio']:
            variables[n].add(('drug', n))
    for disease, vals in same.items():
        if disease not in known['cond']:
            continue
        for value in vals:
            subgroup_variables[value].add(('cond', disease))
            # Numeric biomarker endpoints are intentionally shared. Their thresholds,
            # however, are screened as condition proxies in subgroup definitions.
            if value not in known['bio'] and not value.startswith('on_'):
                variables[value].add(('cond', disease))
    # Bare baseline variables are recognized only from the source catalogue.
    for bio in known['bio']:
        variables.setdefault(bio, set())
    unclassified_sensitive_columns = []
    for col in columns:
        if col in variables:
            continue
        if col.startswith(('c_', 'h_')):
            candidate = col[2:].removesuffix('_dx')
            if candidate in known['cond']:
                variables[col].add(('cond', candidate))
            else:
                unclassified_sensitive_columns.append(col)
        elif col.startswith(('on_', 'g_', 'E_', 'T_')):
            # No unclassified disease/drug/genotype/outcome column is a generic covariate.
            unclassified_sensitive_columns.append(col)
        else:
            variables.setdefault(col, set())
    result = {
        'version': 'known-alias-and-role-isolation-v3',
        'source_sha256': hashes,
        'canonical': canon,
        'known': {k: sorted(v) for k, v in known.items()},
        'blocked': blocked,
        'heldout_seeds': sorted([list(x) for x in held]),
        'components': {k: {n: component.find(node(k, n)) for n in sorted(known[k])} for k in known if k != 'bio'},
        'exact_aliases': sorted(exact_aliases, key=lambda x: (x['a'], x['b'])),
        'exclusion_links': sorted(edges, key=lambda x: (x['a'], x['b'], x['reason'])),
        'variables': {k: sorted([list(x) for x in v]) for k, v in sorted(variables.items())},
        'subgroup_variable_entities': {k: sorted([list(x) for x in v]) for k, v in sorted(subgroup_variables.items())},
        'unclassified_sensitive_columns_rejected': sorted(unclassified_sensitive_columns),
        'evaluation_entity_roles': question_roles,
        'training_entity_roles': training_roles,
        'policy': {'shared_biomarker_endpoints': True, 'screen_subgroup_condition_proxies': True,
                   'unknown_entities_or_variables': 'reject', 'heldout_questions_and_gold': 'unchanged'},
        'limitations': ['Known source aliases, source exclusion groups and exact names only; unknown biomedical synonyms are not certified absent.',
                        'Different associations share participants and are not statistically independent observations.',
                        'Exclusion components encode conservative overlap rules, not equivalence of estimands.'],
    }
    return result


class EntityRegistry:
    def __init__(self, data):
        self.data = data
        self._known = {k: set(v) for k, v in data['known'].items()}
        self._blocked = {k: set(v) for k, v in data['blocked'].items()}

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    from_path = load

    def canonical(self, kind, name):
        kind = 'cond' if kind == 'condition' else kind
        try:
            return self.data['canonical'][kind][str(name)]
        except KeyError as exc:
            raise ValueError(f'Unknown {kind} entity {name!r}') from exc

    def blocked(self, kind, name):
        kind = 'cond' if kind == 'condition' else kind
        self.canonical(kind, name)  # unknowns fail closed
        return str(name) in self._blocked.get(kind, set())

    def blocked_mimic(self, phecode):
        return self.blocked('mimic', str(phecode))

    def allowed_training_row(self, row):
        """Screen old frozen SFT rows using source question metadata, never prose."""
        if row.get('source_split') != 'train':
            return False
        entities = self.data['training_entity_roles'].get(row.get('id'))
        if entities is None:
            return False
        return not any(self.blocked(k, n) for k, n in entities)

    def allowed_ukb(self, pid, family, target, extra_entities=()):
        try:
            entities = [pid_entity(pid), (FAMILY_TARGET[family], target), *extra_entities]
            return not any(self.blocked(k, n) for k, n in entities)
        except (KeyError, ValueError):
            return False

    def canonical_evidence_key(self, pid, family, target, context=None):
        kind, anchor = pid_entity(pid)
        anchor = self.canonical(kind, anchor)
        target = self.canonical(FAMILY_TARGET[family], target)
        if family == 'G2C':
            key = ('variant_condition', target, anchor)
        elif family == 'G2D':
            key = ('variant_condition', anchor, target)
        else:
            key = (family, anchor, target)
        return (*key, json.dumps(context, sort_keys=True, separators=(',', ':'))) if context is not None else key

    def _expression_entities(self, expression, subgroup=False):
        entities = set()
        for token in re.findall(r'[A-Za-z_]\w*', str(expression)):
            if token in WORDS:
                continue
            if token not in self.data['variables']:
                raise ValueError(f'Unknown expression variable {token!r}')
            entities.update(tuple(x) for x in self.data['variables'][token])
            if subgroup:
                entities.update(tuple(x) for x in self.data['subgroup_variable_entities'].get(token, []))
        return entities

    def claim_entities(self, claim):
        """Return every named/proxy entity in a typed effect or nested claim.

        Unknown fields in effects are rejected so an unparsed new query dimension
        cannot silently introduce held-out evidence. Nonentity design parameters
        supported here are numeric horizon/window values and fixed adjustment lists.
        """
        if not isinstance(claim, dict):
            raise ValueError('Claim must be a dictionary')
        if 'type' not in claim:
            if set(claim) - {'form', 'E', 'A', 'B', 'E1', 'E2', 'effect', 'effects', 'p'}:
                raise ValueError('Unrecognized claim-level fields')
            parts = [v for k, v in claim.items() if k in {'E', 'A', 'B', 'E1', 'E2', 'effect', 'effects'}]
            if not parts:
                raise ValueError('No typed effect in claim')
            result = set()
            for part in parts:
                for e in (part if isinstance(part, list) else [part]):
                    result.update(self.claim_entities(e))
            return sorted(result)
        expected = {
            'gen_out': {'variant', 'outcome'}, 'gen_bio': {'variant', 'biomarker'},
            'rate': {'high', 'low', 'outcome'}, 'mean': {'high', 'low', 'var'},
            'hr': {'exposure', 'outcome'}, 'drug_bio': {'drug_class', 'biomarker'},
            'drug_out': {'class_a', 'class_b', 'outcome'},
        }
        typ = claim['type']
        if typ not in expected or not expected[typ] <= claim.keys():
            raise ValueError(f'Unknown or incomplete effect type {typ!r}')
        allowed = expected[typ] | {'type', 'where', 'horizon', 'window', 'lag', 'adjust'}
        if set(claim) - allowed:
            raise ValueError(f'Unrecognized effect fields {set(claim) - allowed}')
        entities = set()
        for field, value in claim.items():
            if field in {'type', 'horizon', 'window', 'lag'}:
                continue
            if field == 'variant':
                entities.add(('gene', value))
            elif field == 'outcome':
                entities.add(('cond', value))
            elif field in {'drug_class', 'class_a', 'class_b'}:
                entities.add(('drug', value))
            elif field in {'where', 'high', 'low'}:
                entities.update(self._expression_entities(value, subgroup=True))
            elif field == 'exposure':
                entities.update(self._expression_entities(value))
            elif field in {'biomarker', 'var'}:
                if value in self._known['bio']:
                    entities.add(('bio', value))
                else:
                    entities.update(self._expression_entities(value))
            elif field == 'adjust':
                if not isinstance(value, list):
                    raise ValueError('adjust must be a list')
                for var in value:
                    entities.update(self._expression_entities(var))
        for kind, name in entities:
            self.canonical(kind, name)
        return sorted(entities)

    def allowed_claim(self, claim):
        try:
            return not any(self.blocked(k, n) for k, n in self.claim_entities(claim))
        except (KeyError, TypeError, ValueError):
            return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    ap.add_argument('--frozen', type=Path, default=DEFAULT_FROZEN)
    ap.add_argument('--out', type=Path, default=Path(__file__).parent / 'registry.json')
    args = ap.parse_args()
    data = build_registry(args.source, args.frozen)
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.read_text() != text:
        raise RuntimeError('Existing frozen registry differs; choose a new path')
    args.out.write_text(text)
    summary = {'path': str(args.out.resolve()), 'sha256': hashlib.sha256(text.encode()).hexdigest(),
               'known': {k: len(v) for k, v in data['known'].items()},
               'blocked': {k: len(v) for k, v in data['blocked'].items()},
               'exact_aliases': data['exact_aliases']}
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
