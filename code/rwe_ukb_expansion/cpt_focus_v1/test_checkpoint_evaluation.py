import json
from pathlib import Path
import tempfile
import unittest

from evaluate_checkpoint import check_checkpoint, reuse_loaders, sha


class ReuseTests(unittest.TestCase):
    def test_one_real_load_per_resource_and_restore_after_error(self):
        class Base:
            calls = 0
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                cls.calls += 1
                return object()
        class Tokenizer(Base):
            calls = 0
        class Adapter:
            calls = 0
            @classmethod
            def from_pretrained(cls, model, path, **kwargs):
                cls.calls += 1
                return object()
        with self.assertRaisesRegex(RuntimeError, 'inference failure'):
            with reuse_loaders(Base, Tokenizer, Adapter, '/base', '/adapter') as cache:
                b1 = Base.from_pretrained('/base')
                a1 = Adapter.from_pretrained(b1, '/adapter')
                t1 = Tokenizer.from_pretrained('/base')
                self.assertIs(Base.from_pretrained('/base'), b1)
                self.assertIs(Adapter.from_pretrained(b1, '/adapter'), a1)
                self.assertIs(Tokenizer.from_pretrained('/base'), t1)
                self.assertIs(cache['model'], a1)
                with self.assertRaises(ValueError):
                    Adapter.from_pretrained(b1, '/unexpected')
                raise RuntimeError('inference failure')
        self.assertEqual((Base.calls, Tokenizer.calls, Adapter.calls), (1, 1, 1))
        self.assertIsNot(Base.from_pretrained('/base'), b1)
        self.assertEqual(Base.calls, 2)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        for name in ('adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt',
                     'scheduler.pt', 'rng_state.pth'):
            (self.directory / name).write_bytes(b'fixture bytes')
        (self.directory / 'trainer_state.json').write_text(json.dumps({'global_step': 2139}))
        self.receipt = {'status': 'complete', 'arm': 'natural', 'global_step': 2139,
                        'observed_rows': 2139 * 32, 'manifest_sha256': 'frozen_data',
                        'files': {p.name: sha(p) for p in self.directory.iterdir()}}
        self.receipt_path = self.directory / 'checkpoint_receipt.json'
        self.receipt_path.write_text(json.dumps(self.receipt))
        self.plan = {'arms': ['natural', 'replay50'], 'checkpoint_steps': [2139, 4278],
                     'manifest': {'sha256': 'frozen_data'}, 'checkpoints': {'natural': {
                         '2139': {'path': str(self.directory), 'receipt': str(self.receipt_path)}}}}

    def tearDown(self):
        self.temporary.cleanup()

    def test_committed_checkpoint_and_tamper_rejection(self):
        self.assertEqual(check_checkpoint(self.plan, 'natural', 2139)[0], self.directory)
        (self.directory / 'adapter_model.safetensors').write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            check_checkpoint(self.plan, 'natural', 2139)

    def test_wrong_data_or_step_not_accepted(self):
        self.receipt['manifest_sha256'] = 'different_data'
        self.receipt_path.write_text(json.dumps(self.receipt))
        with self.assertRaises(ValueError):
            check_checkpoint(self.plan, 'natural', 2139)

    def test_full_training_state_required(self):
        del self.receipt['files']['optimizer.pt']
        self.receipt_path.write_text(json.dumps(self.receipt))
        with self.assertRaises(ValueError):
            check_checkpoint(self.plan, 'natural', 2139)


if __name__ == '__main__':
    unittest.main()
