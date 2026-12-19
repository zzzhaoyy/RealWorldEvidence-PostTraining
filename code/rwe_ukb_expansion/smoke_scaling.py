#!/usr/bin/env python3
"""Exercise manifest guards and the whole queue with fake trainers/GPU discovery."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


P = module('scaling_plan')
W = module('scaling_worker')

FAKE_STAGE = '''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--stage');a,_=p.parse_known_args();a.out.mkdir(parents=True,exist_ok=True)
if a.stage:
 d=a.out/'adapter';d.mkdir();(d/'adapter_config.json').write_text('{}');(d/'adapter_model.safetensors').write_bytes(b'test-only');(a.out/'status.json').write_text(json.dumps({'status':'complete'}))
else:(a.out/'summary.json').write_text(json.dumps({'status':'complete','groups':{'test-only':{'n':1,'accuracy_percent':100}}}))
'''


class ScalingSmoke(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='rwe-scaling-smoke-')
        self.root = Path(self.temporary.name)
        self.original = self.root / 'original'
        (self.original / 'data').mkdir(parents=True)
        for name in ('train_stage.py', 'evaluate_stage.py'):
            (self.original / name).write_text(FAKE_STAGE)
        self.model = self.root / 'model'
        self.model.mkdir()
        (self.model / 'config.json').write_text('{}')
        self.data = self.root / 'data'
        self.data.mkdir()
        sft = [{'id': 'sft0', 'source_split': 'train', 'messages': [
            {'role': 'system', 'content': 'test'}, {'role': 'user', 'content': 'test'},
            {'role': 'assistant', 'content': 'A'}]}]
        evaluation = [{'id': 'eval0'}]
        self.write(self.data / 'sft_joint.json', sft)
        self.write(self.data / 'eval_questions.json', evaluation)
        self.write(self.original / 'data/eval_questions.json', evaluation)
        self.manifest = {'artifacts': {}, 'levels': {}}
        for name in ('sft_joint.json', 'eval_questions.json'):
            self.manifest['artifacts'][name] = {'path': name, 'sha256': P.sha(self.data / name)}
        for name, unique in [('small', 2), ('medium', 3), ('full', 4)]:
            rows = []
            for c, n in [('mimic', 4), ('ukb', unique)]:
                for i in range(4):
                    rows.append({'id': f'{name}-{c}-{i}', 'evidence_id': f'{c}-{i % n}',
                                 'cohort': c, 'fold': 'D', 'text': f'{c} evidence {i % n}'})
            path = self.data / (name + '.json')
            self.write(path, rows)
            self.manifest['levels'][name] = {'path': path.name, 'sha256': P.sha(path),
                'ukb_unique': unique, 'mimic_unique': 4, 'n_rows': 8, 'ukb_rows': 4, 'mimic_rows': 4}
        self.manifest_path = self.data / 'scaling_manifest.json'
        self.write(self.manifest_path, self.manifest)

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, path, value):
        path.write_text(json.dumps(value))

    def plan(self):
        return P.build_plan(self.manifest_path, self.root / 'scaling_plan.json',
                            sys.executable, self.model, original=self.original, cpt_steps=7)

    def test_complete_queue_and_hash_guard(self):
        plan = self.plan()
        self.assertEqual(len(plan['jobs']), 9)
        self.assertEqual(plan['budget']['cpt_max_steps'], 7)
        W.verify(plan)
        bindir = self.root / 'fake_bin'
        bindir.mkdir()
        nvidia = bindir / 'nvidia-smi'
        nvidia.write_text('#!' + sys.executable + '\nprint("GPU-test-only, 0, 0")\n')
        nvidia.chmod(0o700)
        run = subprocess.run([sys.executable, str(HERE / 'scaling_worker.py'), '--plan',
                              str(self.root / 'scaling_plan.json'), '--run', '--devices', '0,2,3'],
                             env={**os.environ, 'PATH': str(bindir) + os.pathsep + os.environ['PATH']},
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        status = json.loads((self.root / 'SCALING_STATUS.json').read_text())
        self.assertTrue(status['all_complete'])
        results = json.loads((self.root / 'SCALING_RESULTS.json').read_text())
        self.assertEqual(len(results['metrics']), 15)
        (self.data / 'small.json').write_text('[]')
        with self.assertRaisesRegex(ValueError, 'Frozen artifact changed'):
            W.verify(plan)

    def test_mixture_and_nested_guards(self):
        path = self.data / 'small.json'
        rows = json.loads(path.read_text())
        rows[0]['cohort'] = 'ukb'
        self.write(path, rows)
        self.manifest['levels']['small']['sha256'] = P.sha(path)
        self.write(self.manifest_path, self.manifest)
        with self.assertRaisesRegex(ValueError, '50:50'):
            self.plan()

    def test_evaluation_must_stay_frozen(self):
        path = self.data / 'eval_questions.json'
        self.write(path, [{'id': 'changed-test'}])
        self.manifest['artifacts']['eval_questions.json']['sha256'] = P.sha(path)
        self.write(self.manifest_path, self.manifest)
        with self.assertRaisesRegex(ValueError, 'original frozen'):
            self.plan()


if __name__ == '__main__':
    unittest.main(verbosity=2)
