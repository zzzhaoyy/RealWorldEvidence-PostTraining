#!/usr/bin/env python3
"""CPT-only fixed-horizon LoRA training on an audited sequential paired stream."""
import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch
from datasets import Dataset, Features, Sequence, Value
from peft import LoraConfig
from torch.utils.data import SequentialSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

HERE = Path(__file__).resolve().parent
HORIZON = 17112
BATCH = 32
SAVE_INTERVAL = 2139
PRIMARY_STEPS = {2139, 4278, 8556, 17112}
MAX_LENGTH = 192
TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as handle:
        json.dump(obj, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def load_frozen(manifest_path, arm):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if (manifest['seed'], manifest['steps'], manifest['batch_size']) != (0, HORIZON, BATCH):
        raise ValueError('Only the frozen seed0 /17112-step /batch32 pilot is supported')
    root = manifest_path.parent
    pool_path = root / manifest['pool']['path']
    stream_path = root / manifest['streams'][arm]['path']
    if digest(pool_path) != manifest['pool']['sha256'] or digest(stream_path) != manifest['streams'][arm]['sha256']:
        raise ValueError('Frozen pool or stream hash mismatch')
    for path, expected in manifest['source_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'Frozen source changed: {path}')
    pool = json.loads(pool_path.read_text())
    stream = np.load(stream_path, mmap_mode='r', allow_pickle=False)
    if stream.dtype != np.int32 or stream.shape != (HORIZON, BATCH):
        raise ValueError('Unexpected stream shape or dtype')
    if stream.min() < 0 or stream.max() >= len(pool) or len(pool) != 23877:
        raise ValueError('Unexpected pool size or invalid indices')
    if any(r['fold'] != 'D' or not isinstance(r['text'], str) for r in pool):
        raise ValueError('Expected discovery-fold aggregate text only')
    cohort = np.array([row['cohort'] for row in pool])
    if not np.all((cohort[stream] == 'ukb').sum(axis=1) == 16):
        raise ValueError('Each logical update must contain16 UKB examples')
    return manifest, pool, stream, stream_path


def tokenize_pool(pool, tokenizer):
    """Match old TRL plain-text CPT: append EOS if absent, then tokenizer(text=...)."""
    if not tokenizer.eos_token or tokenizer.pad_token_id is None:
        raise ValueError('Tokenizer must define EOS and padding')
    unique_texts = list(dict.fromkeys(row['text'] for row in pool))
    by_text = {}
    for start in range(0, len(unique_texts), 512):
        texts = unique_texts[start:start+512]
        with_eos = [text if text.endswith(tokenizer.eos_token) else text + tokenizer.eos_token for text in texts]
        encoded = tokenizer(text=with_eos, padding=False, truncation=False)['input_ids']
        for text, ids in zip(texts, encoded, strict=True):
            if not 1 < len(ids) <= MAX_LENGTH:
                raise ValueError(f'No truncation permitted; observed token length {len(ids)}')
            if ids[-1] != tokenizer.eos_token_id:
                raise ValueError('CPT example does not end with the tokenizer EOS')
            by_text[text] = ids
    tokens = [by_text[row['text']] for row in pool]
    lengths = np.asarray([len(ids) for ids in tokens], dtype=np.int32)
    h = hashlib.sha256()
    for ids in tokens:
        h.update(np.asarray([len(ids)], dtype='<i4').tobytes())
        h.update(np.asarray(ids, dtype='<i4').tobytes())
    audit = {'unique_evidence': len(pool), 'unique_texts_tokenized_once': len(by_text),
             'min_tokens_with_eos': int(lengths.min()), 'max_tokens_with_eos': int(lengths.max()),
             'pool_token_ids_sha256': h.hexdigest(), 'truncated_examples': 0,
             'plain_text_eos_rule': 'Append tokenizer.eos_token iff missing; tokenizer(text=..., truncation=False) with default special-token handling. No chat template.'}
    return tokens, audit


def generate_rows(tokenized_pool, stream_path):
    stream = np.load(stream_path, mmap_mode='r', allow_pickle=False).reshape(-1)
    for draw_index, pool_index in enumerate(stream):
        yield {'input_ids': tokenized_pool[int(pool_index)], 'draw_index': draw_index}


def make_dataset(tokenized_pool, stream_path, cache_dir):
    return Dataset.from_generator(generate_rows,
        # Datasets interprets a top-level list gen_kwarg as separate shards.
        # A tuple keeps this shared lookup table intact for every generated row.
        gen_kwargs={'tokenized_pool': tuple(tokenized_pool), 'stream_path': str(Path(stream_path).resolve())},
        features=Features({'input_ids': Sequence(Value('int32')), 'draw_index': Value('int64')}),
        cache_dir=str(cache_dir))


class PositionCollator:
    def __init__(self, pad_token_id):
        self.base = DataCollatorForLanguageModeling(pad_token_id=pad_token_id, padding_free=False)

    def __call__(self, examples):
        positions = torch.tensor([row['draw_index'] for row in examples], dtype=torch.long)
        clean = [{'input_ids': row['input_ids']} for row in examples]
        batch = self.base(clean)
        mask = batch['attention_mask'].bool()
        if not torch.equal(batch['labels'][mask], batch['input_ids'][mask]):
            raise ValueError('CPT must supervise every non-padding token')
        if not torch.all(batch['labels'][~mask] == -100):
            raise ValueError('Padding tokens must be masked from the loss')
        batch['_draw_positions'] = positions
        return batch


def observation_bytes(positions, pool_indices):
    records = np.empty(len(positions), dtype=[('draw', '<i8'), ('pool', '<i4')])
    records['draw'] = positions
    records['pool'] = pool_indices
    return records.tobytes()


class SequentialCPTTrainer(SFTTrainer):
    def __init__(self, *args, audit_stream, audit_pool, **kwargs):
        self.audit_stream = np.asarray(audit_stream).reshape(-1)
        self.audit_pool = audit_pool
        self.observed_rows = 0
        self.observed_tokens = 0
        self.observed_counts = np.zeros(len(audit_pool), dtype=np.int64)
        self.observed_digest = hashlib.sha256()
        super().__init__(*args, **kwargs)
        if self.args.gradient_accumulation_steps != 1 or self.args.world_size != 1:
            raise ValueError('This paired-stream protocol requires accumulation1 and world_size1')
        if self.args.per_device_train_batch_size != BATCH:
            raise ValueError('This paired-stream protocol requires batch32')

    def _get_train_sampler(self, train_dataset=None):
        return SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)

    def training_step(self, model, inputs, num_items_in_batch=None):
        positions = inputs.pop('_draw_positions').detach().cpu().numpy().astype(np.int64)
        start = self.state.global_step * BATCH
        expected = np.arange(start, start + BATCH, dtype=np.int64)
        if self.observed_rows != start or not np.array_equal(positions, expected):
            raise RuntimeError(f'Actual training batch violates sequential order at step {self.state.global_step}')
        pool_indices = self.audit_stream[positions]
        token_count = int(inputs['attention_mask'].sum().item())
        result = super().training_step(model, inputs, num_items_in_batch)
        # Only record batches whose forward/backward completed successfully.
        self.observed_digest.update(observation_bytes(positions, pool_indices))
        np.add.at(self.observed_counts, pool_indices, 1)
        self.observed_rows += len(positions)
        self.observed_tokens += token_count
        return result

    def restore_observation(self, receipt):
        rows = receipt['observed_rows']
        prefix = self.audit_stream[:rows]
        self.observed_rows = rows
        self.observed_tokens = receipt['observed_unmasked_tokens']
        self.observed_counts = np.bincount(prefix, minlength=len(self.audit_pool)).astype(np.int64)
        self.observed_digest = hashlib.sha256(observation_bytes(np.arange(rows), prefix))
        if self.observed_digest.hexdigest() != receipt['observed_stream_digest']:
            raise ValueError('Cannot restore observation digest from the frozen stream')

    def observation_receipt(self):
        rows = self.state.global_step * BATCH
        if rows != self.observed_rows:
            raise RuntimeError('Checkpoint global step disagrees with observed example count')
        expected_counts = np.bincount(self.audit_stream[:rows], minlength=len(self.audit_pool))
        expected_digest = hashlib.sha256(observation_bytes(np.arange(rows), self.audit_stream[:rows])).hexdigest()
        if not np.array_equal(self.observed_counts, expected_counts) or self.observed_digest.hexdigest() != expected_digest:
            raise RuntimeError('Observed data stream differs from the frozen prefix')
        cohort, context, effect = collections.Counter(), collections.Counter(), collections.Counter()
        for index, count in enumerate(self.observed_counts):
            if count:
                row = self.audit_pool[index]
                cohort[row['cohort']] += int(count)
                if row['cohort'] == 'ukb':
                    context[row['effect']['where']] += int(count)
                    effect[row['effect']['type']] += int(count)
        return {'observed_rows': rows, 'observed_unmasked_tokens': self.observed_tokens,
                'observed_stream_digest': self.observed_digest.hexdigest(),
                'observed_counts_sha256': hashlib.sha256(self.observed_counts.astype('<i8').tobytes()).hexdigest(),
                'exposure': {'cohort_draws': dict(cohort), 'ukb_context_draws': dict(context),
                             'ukb_effect_type_draws': dict(effect),
                             'unique_evidence_seen': int(np.count_nonzero(self.observed_counts))},
                'all_observed_positions_match_frozen_stream': True}


class ReceiptCallback(TrainerCallback):
    def __init__(self, configuration, status_path=None, status=None):
        self.configuration = configuration
        self.status_path = status_path
        self.status = status
        self.trainer = None

    def on_save(self, args, state, control, **kwargs):
        checkpoint = Path(args.output_dir) / f'checkpoint-{state.global_step}'
        required = ['adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt',
                    'scheduler.pt', 'rng_state.pth', 'trainer_state.json']
        missing = [name for name in required if not (checkpoint / name).is_file()]
        if missing:
            raise RuntimeError(f'Full-state checkpoint incomplete: {missing}')
        saved_state = json.loads((checkpoint / 'trainer_state.json').read_text())
        if saved_state['global_step'] != state.global_step:
            raise RuntimeError('Saved trainer state has the wrong global step')
        # on_save runs after Transformers closes model/optimizer/RNG/state files.
        # Sync and hash them before publishing the atomic readiness receipt.
        files = {}
        for file in sorted(checkpoint.iterdir()):
            if file.is_file() and file.name not in {'checkpoint_receipt.json', 'checkpoint_receipt.json.tmp'}:
                with file.open('rb') as handle:
                    os.fsync(handle.fileno())
                files[file.name] = digest(file)
        config = self.configuration
        receipt = {'status': 'complete', 'global_step': state.global_step, 'arm': config['arm'],
                   'manifest_sha256': config['manifest_sha256'], 'pool_sha256': config['pool_sha256'],
                   'stream_sha256': config['stream_sha256'], 'trainer_sha256': config['trainer_sha256'],
                   'config_sha256': json_digest(config), 'configuration': config,
                   'primary_eval_checkpoint': state.global_step in PRIMARY_STEPS,
                   'files': files, 'completed_utc': now(), **self.trainer.observation_receipt()}
        atomic_json(checkpoint / 'checkpoint_receipt.json', receipt)
        if self.status_path:
            self.status.update(global_step=state.global_step, last_checkpoint=str(checkpoint.resolve()),
                               last_checkpoint_receipt_sha256=digest(checkpoint / 'checkpoint_receipt.json'))
            atomic_json(self.status_path, self.status)


def training_config(output_dir, use_cpu=False, max_steps=HORIZON, save_steps=SAVE_INTERVAL):
    return SFTConfig(output_dir=str(output_dir), max_steps=max_steps,
        per_device_train_batch_size=BATCH, gradient_accumulation_steps=1,
        learning_rate=1e-4, lr_scheduler_type='cosine', warmup_steps=20,
        bf16=not use_cpu, use_cpu=use_cpu, logging_steps=10, save_strategy='steps',
        save_steps=save_steps, save_only_model=False, save_total_limit=None,
        report_to='none', gradient_checkpointing=True,
        assistant_only_loss=False, completion_only_loss=False,
        max_length=MAX_LENGTH, seed=0, data_seed=0, dataloader_num_workers=0,
        dataloader_drop_last=False, remove_unused_columns=False,
        train_sampling_strategy='sequential', shuffle_dataset=False, packing=False,
        dataset_kwargs={'skip_prepare_dataset': True}, ignore_data_skip=False,
        optim='adamw_torch_fused' if not use_cpu else 'adamw_torch')


def lora_config():
    return LoraConfig(r=32, lora_alpha=64, lora_dropout=.05, target_modules=TARGET_MODULES,
                      task_type='CAUSAL_LM')


def model_provenance(model_path):
    root = Path(model_path).resolve()
    names = ['config.json', 'model.safetensors.index.json', 'tokenizer_config.json',
             'tokenizer.json', 'special_tokens_map.json', 'generation_config.json']
    return {'path': str(root), 'configuration_and_tokenizer_sha256':
            {name: digest(root / name) for name in names if (root / name).is_file()},
            'weight_files': {p.name: {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                             for p in sorted(root.glob('*.safetensors'))},
            'weight_hash_note': 'Weight shards are identified by local path/size/mtime; configuration and tokenizer files are SHA256-bound.'}


def validate_resume(path, configuration):
    path = Path(path).resolve()
    receipt_path = path / 'checkpoint_receipt.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt['status'] != 'complete' or receipt['configuration'] != configuration:
        raise ValueError('Resume receipt/configuration mismatch')
    for name, expected in receipt['files'].items():
        if digest(path / name) != expected:
            raise ValueError(f'Resume checkpoint file changed: {name}')
    if receipt['observed_rows'] != receipt['global_step'] * BATCH:
        raise ValueError('Resume cursor does not match step')
    if not 0 < receipt['global_step'] < HORIZON:
        raise ValueError('Only an unfinished fixed-horizon checkpoint may be resumed')
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, default=HERE / 'data/manifest.json')
    ap.add_argument('--arm', choices=['natural', 'replay50'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', default='/path/to/scratch/models/Qwen2.5-7B-Instruct')
    ap.add_argument('--validate-only', action='store_true')
    ap.add_argument('--resume', type=Path)
    args = ap.parse_args()
    manifest, pool, stream, stream_path = load_frozen(args.manifest, args.arm)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenized, token_audit = tokenize_pool(pool, tokenizer)
    configuration = {'protocol': 'type-matched-fixed-horizon-cpt-seed0-v1', 'arm': args.arm,
        'manifest_path': str(args.manifest.resolve()), 'manifest_sha256': digest(args.manifest),
        'pool_sha256': manifest['pool']['sha256'], 'stream_sha256': manifest['streams'][args.arm]['sha256'],
        'trainer_sha256': digest(__file__), 'model': model_provenance(args.model),
        'seed': 0, 'steps': HORIZON, 'batch_size': BATCH, 'gradient_accumulation': 1,
        'lr': 1e-4, 'lr_schedule': 'cosine with fixed17112-update horizon; warmup20',
        'max_length': MAX_LENGTH, 'full_text_loss': True, 'tokenization': token_audit,
        'lora': {'r': 32, 'alpha': 64, 'dropout': .05, 'target_modules': TARGET_MODULES}}
    if args.validate_only:
        print(json.dumps(configuration, indent=2))
        return
    args.out = args.out.resolve()
    status_path = args.out / 'status.json'
    if args.resume:
        if args.resume.resolve().parent != args.out:
            raise ValueError('Resume checkpoint must be inside the same output run')
        receipt = validate_resume(args.resume, configuration)
        old = json.loads(status_path.read_text())
        if old['configuration'] != configuration or old['status'] == 'complete':
            raise ValueError('Existing run cannot be resumed with this configuration')
        if old.get('status') == 'training' and old.get('pid') != os.getpid():
            try:
                os.kill(int(old['pid']), 0)
            except ProcessLookupError:
                pass
            else:
                raise ValueError('Existing training process is still alive')
        if any(int(p.name.split('-')[-1]) > receipt['global_step'] for p in args.out.glob('checkpoint-*') if p.is_dir()):
            raise ValueError('Newer checkpoints exist; refusing to overwrite their trajectory')
    else:
        receipt = None
        if args.out.exists() and any(args.out.iterdir()):
            raise ValueError('Run directory is nonempty; choose a new directory or explicit full-state --resume')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise RuntimeError('Production CPT requires one visible CUDA device and world_size1')
    args.out.mkdir(parents=True, exist_ok=True)
    status = {'status': 'starting', 'started_utc': now(), 'pid': os.getpid(),
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'configuration': configuration,
              'resumed_from': str(args.resume.resolve()) if args.resume else None}
    atomic_json(status_path, status)
    try:
        set_seed(0)
        dataset = make_dataset(tokenized, stream_path, args.out / 'cache')
        if len(dataset) != HORIZON * BATCH:
            raise ValueError('Materialized dataset row count does not match the fixed trajectory')
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                    device_map={'': 0}, local_files_only=True)
        callback = ReceiptCallback(configuration, status_path, status)
        trainer = SequentialCPTTrainer(model=model, args=training_config(args.out),
            train_dataset=dataset, processing_class=tokenizer, data_collator=PositionCollator(tokenizer.pad_token_id),
            peft_config=lora_config(), callbacks=[callback], audit_stream=stream, audit_pool=pool)
        callback.trainer = trainer
        if receipt:
            trainer.restore_observation(receipt)
        atomic_json(args.out / 'tokenization_audit.json', token_audit)
        status.update(status='training', training_started_utc=now(), device=torch.cuda.get_device_name(0),
                      global_step=receipt['global_step'] if receipt else 0)
        atomic_json(status_path, status)
        print('TRAINING', json.dumps(configuration), flush=True)
        trainer.train(resume_from_checkpoint=str(args.resume.resolve()) if args.resume else None)
        if trainer.state.global_step != HORIZON:
            raise RuntimeError('Training stopped before the registered horizon')
        final_receipt = args.out / f'checkpoint-{HORIZON}/checkpoint_receipt.json'
        if not final_receipt.is_file():
            raise RuntimeError('Final full-state checkpoint lacks its complete receipt')
        atomic_json(args.out / 'log_history.json', trainer.state.log_history)
        atomic_json(args.out / 'final_receipt.json', json.loads(final_receipt.read_text()))
        status.update(status='complete', completed_utc=now(), global_step=HORIZON,
                      final_checkpoint=str(final_receipt.parent), final_receipt_sha256=digest(final_receipt),
                      **trainer.observation_receipt())
        atomic_json(status_path, status)
        print('COMPLETE', args.out, flush=True)
    except BaseException as exc:
        status.update(status='failed', failed_utc=now(), error=repr(exc), traceback=traceback.format_exc())
        atomic_json(status_path, status)
        raise


if __name__ == '__main__':
    main()
