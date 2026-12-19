"""Regression and frozen-artifact integration tests for paired CPT streams."""
import collections
import json
import unittest

import numpy as np

import build_focus_data as b


class PairedStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = b.HERE / 'data'
        cls.manifest = json.loads((cls.data / 'manifest.json').read_text())
        cls.pool = json.loads((cls.data / 'pool.json').read_text())
        cls.streams = {arm: np.load(cls.data / info['path'], allow_pickle=False)
                       for arm, info in cls.manifest['streams'].items()}
        cls.groups = b.pool_groups(cls.pool)

    def test_source_and_frozen_artifact_hashes(self):
        for path, digest in self.manifest['source_sha256'].items():
            self.assertEqual(b.sha(path), digest)
        self.assertEqual(b.sha(b.__file__), self.manifest['builder_sha256'])
        self.assertEqual(b.sha(self.data / 'pool.json'), self.manifest['pool']['sha256'])
        for stream in self.manifest['streams'].values():
            self.assertEqual(b.sha(self.data / stream['path']), stream['sha256'])
        rebuilt_pool, _ = b.load_pool()
        self.assertEqual(rebuilt_pool, self.pool)

    def test_every_step_pairs_cohorts_types_and_mimic_indices(self):
        a, c = self.streams['natural'], self.streams['replay50']
        self.assertEqual(a.shape, (17112, 32))
        self.assertEqual(c.shape, a.shape)
        cohorts = np.array([r['cohort'] for r in self.pool])
        types = np.array([r.get('effect', {}).get('type', 'mimic') for r in self.pool])
        self.assertTrue(np.array_equal(cohorts[a], cohorts[c]))
        self.assertTrue(np.array_equal(types[a], types[c]))
        mask = cohorts[a] == 'mimic'
        self.assertTrue(np.all(mask.sum(axis=1) == 16))
        self.assertTrue(np.array_equal(a[mask], c[mask]))

    def test_all_checkpoint_counts_and_coverage(self):
        all_lookup = np.array([r['cohort'] == 'ukb' and r['effect']['where'] == 'all' for r in self.pool])
        for arm, stream in self.streams.items():
            expected = b.describe_draws(self.pool, stream, self.groups)
            self.assertEqual(expected, self.manifest['actual_cumulative_exposures'][arm])
            for step in b.CHECKPOINTS:
                self.assertEqual(len(np.unique(stream[:step])), 23877)
                if arm == 'replay50':
                    self.assertEqual(int(all_lookup[stream[:step]].sum()), step * 8)
            for indices in b.typed_groups(self.pool).values():
                for step in b.CHECKPOINTS:
                    counts = np.bincount(stream[:step].ravel(), minlength=len(self.pool))[indices]
                    self.assertLessEqual(int(counts.max() - counts.min()), 1)
        for step in b.CHECKPOINTS:
            a = self.manifest['actual_cumulative_exposures']['natural'][str(step)]
            c = self.manifest['actual_cumulative_exposures']['replay50'][str(step)]
            self.assertEqual(a['ukb_by_effect_type_draws'], c['ukb_by_effect_type_draws'])
            self.assertEqual(a['groups']['mimic'], c['groups']['mimic'])

    def test_type_quotas_and_context_probabilities(self):
        type_sizes = collections.Counter(r['effect']['type'] for r in self.pool if r['cohort'] == 'ukb')
        for segment in self.manifest['sampling']['segments']:
            total = segment['ukb_draws']
            target_r = segment['replay_common_nondegenerate_probability_before_integer_rounding']
            self.assertLess(abs(target_r - self.manifest['sampling']['replay_common_nondegenerate_probability_nominal']), .0001)
            for kind, count in segment['type_counts'].items():
                self.assertLessEqual(abs(count - total * type_sizes[kind] / 19546), 1)
                selected_all = segment['replay_all_counts_by_type'][kind]
                if kind == 'drug_out':
                    self.assertEqual(selected_all, count)
                else:
                    self.assertLessEqual(abs(selected_all - target_r * count), 1)

    def test_cyclic_shuffles_never_repeat_within_a_cycle(self):
        candidates = np.arange(23, dtype=np.int32)
        a = b.cyclic_sequence(candidates, 203, 0, 'test-group')
        c = b.cyclic_sequence(candidates, 71, 0, 'test-group')
        self.assertTrue(np.array_equal(a[:71], c))
        for start in range(0, len(a), len(candidates)):
            chunk = a[start:start + len(candidates)]
            self.assertEqual(len(np.unique(chunk)), len(chunk))
        self.assertFalse(np.array_equal(a[:23], a[23:46]))

    def test_complete_stream_rebuild_is_exact(self):
        rebuilt, groups, segments = b.make_streams(self.pool)
        for arm in self.streams:
            self.assertTrue(np.array_equal(self.streams[arm], rebuilt[arm]))
        self.assertEqual(segments, self.manifest['sampling']['segments'])
        self.assertEqual(b.validate_streams(self.pool, rebuilt, groups), self.manifest['validation'])

    def test_audit_rejects_broken_pairing(self):
        corrupt = {key: value.copy() for key, value in self.streams.items()}
        first = corrupt['replay50'][0]
        cohort = [self.pool[int(i)]['cohort'] for i in first]
        ukb_slot, mimic_slot = cohort.index('ukb'), cohort.index('mimic')
        first[ukb_slot], first[mimic_slot] = first[mimic_slot], first[ukb_slot]
        with self.assertRaisesRegex(ValueError, 'Cohort positions'):
            b.validate_streams(self.pool, corrupt, self.groups)


if __name__ == '__main__':
    unittest.main(verbosity=2)
