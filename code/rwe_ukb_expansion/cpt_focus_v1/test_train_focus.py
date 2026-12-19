"""CPU-only real Trainer/Accelerate/LoRA integration and full-state resume test."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed

import train_focus as f


class CPUTrainingIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory(prefix='cpt-focus-cpu-')
        cls.root = Path(cls.temp.name)
        backend = Tokenizer(WordLevel({'<pad>': 0, '<eos>': 1, '<unk>': 2,
                                      'positive': 3, 'negative': 4, 'cohort': 5, 'interval': 6}, unk_token='<unk>'))
        backend.pre_tokenizer = Whitespace()
        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='<pad>',
                                               eos_token='<eos>', unk_token='<unk>')
        cls.pool = [{'evidence_id': str(i), 'cohort': 'ukb' if i < 2 else 'mimic', 'fold': 'D',
                     'text': ['positive interval', 'negative cohort interval', 'cohort', 'positive'][i],
                     **({'effect': {'type': 'mean', 'where': 'all'}} if i < 2 else {})} for i in range(4)]
        cls.stream = np.tile(np.arange(32, dtype=np.int32) % 4, (4, 1))
        cls.stream_path = cls.root / 'stream.npy'
        np.save(cls.stream_path, cls.stream)
        cls.tokens, cls.token_audit = f.tokenize_pool(cls.pool, cls.tokenizer)
        cls.dataset = f.make_dataset(cls.tokens, cls.stream_path, cls.root / 'cache')
        cls.configuration = {'arm': 'natural', 'manifest_sha256': 'smoke-manifest',
                             'pool_sha256': f.json_digest(cls.pool), 'stream_sha256': f.digest(cls.stream_path),
                             'trainer_sha256': f.digest(f.__file__)}
        cls.first = cls.make_trainer(cls.root / 'uninterrupted')
        cls.first.train()
        cls.receipt = json.loads((cls.root / 'uninterrupted/checkpoint-2/checkpoint_receipt.json').read_text())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def make_trainer(cls, output):
        set_seed(0)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=8, hidden_size=32,
            intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=128, pad_token_id=0,
            eos_token_id=1, attention_dropout=0))
        args = f.training_config(output, use_cpu=True, max_steps=4, save_steps=2)
        args.disable_tqdm = True
        callback = f.ReceiptCallback(cls.configuration)
        trainer = f.SequentialCPTTrainer(model=model, args=args, train_dataset=cls.dataset,
            processing_class=cls.tokenizer, data_collator=f.PositionCollator(cls.tokenizer.pad_token_id),
            peft_config=f.lora_config(), callbacks=[callback], audit_stream=cls.stream, audit_pool=cls.pool)
        callback.trainer = trainer
        return trainer

    def test_tokenizer_and_collator_full_text_supervision(self):
        collator = f.PositionCollator(self.tokenizer.pad_token_id)
        records = [{'input_ids': ids, 'draw_index': i} for i, ids in enumerate(self.tokens)]
        batch = collator(records)
        mask = batch['attention_mask'].bool()
        self.assertTrue(torch.equal(batch['labels'][mask], batch['input_ids'][mask]))
        self.assertTrue(torch.all(batch['labels'][~mask] == -100))
        for i, ids in enumerate(self.tokens):
            self.assertEqual(ids, self.tokenizer(text=self.pool[i]['text'] + self.tokenizer.eos_token)['input_ids'])
            self.assertEqual(ids[-1], self.tokenizer.eos_token_id)
        self.assertEqual(self.token_audit['truncated_examples'], 0)
        with self.assertRaisesRegex(ValueError, 'No truncation permitted'):
            f.tokenize_pool([{'text': 'positive ' * 200}], self.tokenizer)

    def test_dataset_generator_exact_pool_tokens_and_draw_positions(self):
        self.assertEqual(len(self.dataset), 128)
        for i, row in enumerate(self.dataset):
            self.assertEqual(row['draw_index'], i)
            self.assertEqual(row['input_ids'], self.tokens[int(self.stream.ravel()[i])])

    def test_actual_accelerated_training_order_and_state_save(self):
        receipt = self.first.observation_receipt()
        self.assertEqual(receipt['observed_rows'], 128)
        self.assertEqual(receipt['exposure']['cohort_draws'], {'ukb': 64, 'mimic': 64})
        self.assertEqual(self.first.state.global_step, 4)
        for step in [2, 4]:
            path = self.root / f'uninterrupted/checkpoint-{step}'
            saved = json.loads((path / 'checkpoint_receipt.json').read_text())
            self.assertEqual(saved['observed_rows'], step * 32)
            for name in ['adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt',
                         'scheduler.pt', 'rng_state.pth', 'trainer_state.json']:
                self.assertEqual(f.digest(path / name), saved['files'][name])
            optimizer = torch.load(path / 'optimizer.pt', map_location='cpu', weights_only=True)
            self.assertTrue(optimizer['state'])

    def test_order_instrumentation_rejects_permuted_batch(self):
        trainer = self.make_trainer(self.root / 'invalid-order')
        batch = f.PositionCollator(self.tokenizer.pad_token_id)([self.dataset[i] for i in range(32)])
        batch['_draw_positions'][0], batch['_draw_positions'][1] = 1, 0
        with self.assertRaisesRegex(RuntimeError, 'sequential order'):
            trainer.training_step(trainer.model, batch)
        self.assertEqual(trainer.observed_rows, 0)

    def test_full_state_resume_reproduces_uninterrupted_weights_and_cursor(self):
        resume = self.make_trainer(self.root / 'resumed')
        checkpoint = self.root / 'uninterrupted/checkpoint-2'
        verified = f.validate_resume(checkpoint, self.configuration)
        resume.restore_observation(verified)
        resume.train(resume_from_checkpoint=str(checkpoint))
        self.assertEqual(resume.observation_receipt(), self.first.observation_receipt())
        self.assertEqual(resume.lr_scheduler.state_dict(), self.first.lr_scheduler.state_dict())
        expected = load_file(str(self.root / 'uninterrupted/checkpoint-4/adapter_model.safetensors'))
        actual = load_file(str(self.root / 'resumed/checkpoint-4/adapter_model.safetensors'))
        self.assertEqual(set(expected), set(actual))
        for key in expected:
            self.assertTrue(torch.equal(expected[key], actual[key]), key)


if __name__ == '__main__':
    unittest.main(verbosity=2)
