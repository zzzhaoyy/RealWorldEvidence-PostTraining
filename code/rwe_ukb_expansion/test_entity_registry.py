"""Regression checks for the actual leakage modes and frozen-evaluation contract."""
import json
from pathlib import Path
import unittest

from entity_registry import EntityRegistry, build_registry

HERE = Path(__file__).parent


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = EntityRegistry.load(HERE / 'registry.json')

    def test_every_evaluation_role_protected(self):
        for qid, roles in self.reg.data['evaluation_entity_roles'].items():
            for kind, entity in roles:
                with self.subTest(qid=qid, kind=kind, entity=entity):
                    self.assertTrue(self.reg.blocked(kind, entity))

    def test_af_and_hf_actual_alias_leaks_closed(self):
        for short, long in [('af', 'atrial_fibrillation'), ('hf', 'heart_failure')]:
            self.assertEqual(self.reg.canonical('cond', short), self.reg.canonical('cond', long))
            self.assertTrue(self.reg.blocked('cond', long))
        self.assertFalse(self.reg.allowed_ukb('C_atrial_fibrillation', 'C2B', 'ldl'))

    def test_genetic_duplicate_is_one_association(self):
        self.assertEqual(self.reg.canonical_evidence_key('C_anaemia', 'G2C', 'rs2231142'),
                         self.reg.canonical_evidence_key('G_rs2231142', 'G2D', 'anaemia'))
        # Different population strata remain different estimates.
        self.assertNotEqual(self.reg.canonical_evidence_key('G_rs2231142', 'G2D', 'anaemia', {'where': 'male==1'}),
                            self.reg.canonical_evidence_key('G_rs2231142', 'G2D', 'anaemia', {'where': 'male==0'}))

    def test_conservative_groups_do_not_merge_distinct_entities(self):
        self.assertNotEqual(self.reg.canonical('cond', 'type1_diabetes'),
                            self.reg.canonical('cond', 'type2_diabetes'))
        self.assertNotEqual(self.reg.canonical('drug', 'ace_inhibitor'),
                            self.reg.canonical('drug', 'arb'))

    def test_subgroup_proxies_and_other_roles_are_screened(self):
        effect = {'type': 'mean', 'var': 'crp', 'high': 'h_anaemia==1',
                  'low': 'h_anaemia==0', 'where': 'male==1'}
        self.assertTrue(self.reg.allowed_claim(effect))
        for where in ['dm==1', 'on_statin==1', 'g_rs12916>=1', 'h_atrial_fibrillation==1']:
            with self.subTest(where=where):
                self.assertFalse(self.reg.allowed_claim(dict(effect, where=where)))
        self.assertFalse(self.reg.allowed_claim({'form': 'contrast', 'A': effect,
                                                'B': dict(effect, where='dm==1'), 'p': [1, 0, 0]}))

    def test_shared_biomarkers_remain_usable(self):
        self.assertTrue(self.reg.allowed_claim({'type': 'hr', 'exposure': 'bmi', 'outcome': 'anaemia'}))
        self.assertTrue(self.reg.allowed_claim({'type': 'gen_bio', 'variant': 'rs2231142', 'biomarker': 'hba1c'}))

    def test_unknown_dimensions_fail_closed(self):
        effect = {'type': 'hr', 'exposure': 'bmi', 'outcome': 'anaemia'}
        for modified in [dict(effect, where='unknown_flag==1'), dict(effect, outcome='new_unregistered_disease'),
                         dict(effect, hidden_condition='af'), {'form': 'effect', 'E': effect, 'where': 'dm==1'}]:
            self.assertFalse(self.reg.allowed_claim(modified))
        self.assertFalse(self.reg.allowed_training_row({'id': 'fabricated', 'source_split': 'train'}))

    def test_frozen_registry_matches_current_sources(self):
        self.assertEqual(self.reg.data, build_registry())


if __name__ == '__main__':
    unittest.main()
