#!/usr/bin/env python3
"""Evaluate a committed CPT checkpoint on validation and learning probes only."""
import argparse
from contextlib import contextmanager
import datetime
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scaling_worker import save, sha, verify


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def reuse_loaders(auto_model, auto_tokenizer, peft_model, model_path, adapter_path):
    """Keep the frozen evaluator unchanged while reusing its single model load."""
    classes = (auto_model, auto_tokenizer, peft_model)
    descriptors = [inspect.getattr_static(cls, 'from_pretrained') for cls in classes]
    originals = [cls.from_pretrained for cls in classes]
    cache = {}

    def get_base(cls, *args, **kwargs):
        if not args or str(args[0]) != str(model_path):
            raise ValueError('Unexpected base model requested')
        if 'base' not in cache:
            cache['base'] = originals[0](*args, **kwargs)
        return cache['base']

    def get_tokenizer(cls, *args, **kwargs):
        if not args or str(args[0]) != str(model_path):
            raise ValueError('Unexpected tokenizer requested')
        if 'tokenizer' not in cache:
            cache['tokenizer'] = originals[1](*args, **kwargs)
        return cache['tokenizer']

    def get_adapter(cls, *args, **kwargs):
        if len(args) < 2 or args[0] is not cache.get('base') or str(args[1]) != str(adapter_path):
            raise ValueError('Unexpected adapter/base requested')
        if 'model' not in cache:
            cache['model'] = originals[2](*args, **kwargs)
        return cache['model']

    try:
        for cls, function in zip(classes, (get_base, get_tokenizer, get_adapter)):
            cls.from_pretrained = classmethod(function)
        yield cache
    finally:
        for cls, descriptor in zip(classes, descriptors):
            cls.from_pretrained = descriptor


def check_checkpoint(plan, arm, step):
    if arm not in plan['arms'] or step not in plan['checkpoint_steps']:
        raise ValueError('Unregistered arm or checkpoint')
    expected = plan['checkpoints'][arm][str(step)]
    checkpoint = Path(expected['path'])
    receipt_path = Path(expected['receipt'])
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get('status') != 'complete' or receipt.get('arm') != arm
            or receipt.get('global_step') != step or receipt.get('observed_rows') != step * 32
            or receipt.get('manifest_sha256') != plan['manifest']['sha256']):
        raise ValueError('Checkpoint receipt has wrong identity or incomplete stream consumption')
    required = {'adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt',
                'scheduler.pt', 'rng_state.pth', 'trainer_state.json'}
    if not required <= set(receipt.get('files', {})):
        raise ValueError('Checkpoint does not certify full optimizer/scheduler/RNG/model state')
    for name, digest in receipt['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or sha(checkpoint / relative) != digest:
            raise ValueError('Checkpoint file differs from commit receipt: ' + name)
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    if state.get('global_step') != step:
        raise ValueError('Trainer state does not match checkpoint step')
    return checkpoint, receipt_path, receipt


def run(plan_path, arm, step, output):
    plan = json.loads(plan_path.read_text())
    verify(plan)
    for entry in plan.get('helpers', {}).values():
        if sha(entry['path']) != entry['sha256']:
            raise ValueError('Frozen focus helper changed')
    inventory_entry = plan['base_inventory']
    if sha(inventory_entry['path']) != inventory_entry['sha256']:
        raise ValueError('Base model inventory changed')
    inventory = json.loads(Path(inventory_entry['path']).read_text())
    if inventory['model'] != plan['model']['path']:
        raise ValueError('Wrong base model inventory')
    for entry in inventory['files']:
        if sha(entry['path']) != entry['sha256']:
            raise ValueError('Base model/tokenizer file changed')
    checkpoint, receipt_path, receipt = check_checkpoint(plan, arm, step)
    if str(output.resolve()) != plan['checkpoints'][arm][str(step)]['eval_output']:
        raise ValueError('Output does not match frozen plan')
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / 'status.json'
    if status_path.exists():
        raise FileExistsError('Existing checkpoint evaluation; no overwrite or automatic retry')
    status = {'status': 'starting', 'started_utc': now(), 'arm': arm, 'step': step,
              'plan_sha256': sha(plan_path), 'checkpoint_receipt_sha256': sha(receipt_path),
              'script_sha256': sha(__file__), 'checkpoint': str(checkpoint)}
    save(status_path, status)
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Checkpoint evaluation requires exactly one assigned GPU')
        validation = json.loads(Path(plan['artifacts']['validation']['path']).read_text())
        if any(q['split'] != 'val' for q in validation):
            raise ValueError('Focus model selection must not contain test/seen questions')
        if {(q['cohort'], q['form']) for q in validation} != {
                ('ukb', 'within'), ('ukb', 'cross'), ('mimic', 'within'), ('mimic', 'cross')}:
            raise ValueError('Expected four validation groups')
        evaluator = load_module('focus_frozen_evaluation', plan['source_scripts']['evaluate']['path'])
        numerical = load_module('focus_numeric_evaluation', HERE / 'numeric_probe/score_numeric.py')
        summaries = {}
        torch.cuda.reset_peak_memory_stats()
        with reuse_loaders(AutoModelForCausalLM, AutoTokenizer, PeftModel,
                          plan['model']['path'], str(checkpoint)) as cache:
            original_argv = sys.argv
            try:
                for name in ('validation', 'probes'):
                    status.update(status='running', current_stage=name, updated_utc=now())
                    save(status_path, status)
                    sys.argv = [plan['source_scripts']['evaluate']['path'],
                                '--data', plan['artifacts'][name]['path'], '--out', str(output / name),
                                '--model', plan['model']['path'], '--adapter', str(checkpoint), '--batch-size', '16']
                    evaluator.main()
                    summaries[name] = json.loads((output / name / 'summary.json').read_text())
                    if summaries[name]['status'] != 'complete':
                        raise RuntimeError('Incomplete frozen evaluation')
                    expected_adapter = {n: receipt['files'][n] for n in ('adapter_config.json', 'adapter_model.safetensors')}
                    if summaries[name]['identity']['adapter_sha256'] != expected_adapter:
                        raise ValueError('Evaluated adapter differs from checkpoint receipt')
            finally:
                sys.argv = original_argv
            status.update(current_stage='numeric', updated_utc=now())
            save(status_path, status)
            summaries['numeric'] = numerical.score_numeric_pairs(
                cache['model'], cache['tokenizer'], plan['artifacts']['numeric_pairs']['path'],
                batch_size=4, outpath=output / 'numeric.json')
        result = {**summaries, 'status': 'complete', 'arm': arm, 'step': step,
                  'plan_sha256': status['plan_sha256'],
                  'checkpoint_receipt_sha256': status['checkpoint_receipt_sha256'],
                  'base_inventory_sha256': inventory_entry['sha256'],
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                  'scope': 'Validation selection and training-fact diagnostics only; no new main-test scores.',
                  'completed_utc': now()}
        save(output / 'summary.json', result)
        status.update(status='complete', current_stage=None, completed_utc=now(),
                      summary_sha256=sha(output / 'summary.json'))
        save(status_path, status)
    except BaseException as exc:
        status.update(status='failed', failed_utc=now(), error=repr(exc), traceback=traceback.format_exc())
        save(status_path, status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--arm', choices=('natural', 'replay50'), required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.plan.resolve(), args.arm, args.step, args.out.resolve())


if __name__ == '__main__':
    main()
