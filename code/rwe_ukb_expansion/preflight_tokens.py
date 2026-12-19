#!/usr/bin/env python3
"""CPU-only, real-tokenizer checks that every training text fits without truncation."""
import argparse
from collections import Counter
from collections.abc import Mapping
import datetime
import json
import math
import os
from pathlib import Path

from scaling_plan import checked_artifact, resolve_artifact, sha, atomic_json

HERE = Path(__file__).resolve().parent


def describe(lengths):
    ordered = sorted(lengths)
    return {'n': len(ordered), 'min': ordered[0], 'max': ordered[-1],
            'p99': ordered[math.ceil(0.99 * len(ordered)) - 1],
            'mean': sum(ordered) / len(ordered), 'total_tokens': sum(ordered)}


def chat_length(tokenizer, messages):
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if isinstance(encoded, Mapping):
        encoded = encoded['input_ids']
    if hasattr(encoded, 'tolist'):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError('Expected a single conversation, received a token batch')
        encoded = encoded[0]
    if not isinstance(encoded, list) or not encoded or not all(isinstance(x, int) for x in encoded):
        raise ValueError('Unexpected chat-template tokenization result')
    return len(encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=HERE / 'data/scaling_manifest.json')
    parser.add_argument('--model', type=Path, default=Path('/path/to/scratch/models/Qwen2.5-7B-Instruct'))
    parser.add_argument('--cpt-max-length', type=int, default=192)
    parser.add_argument('--sft-max-length', type=int, default=640)
    parser.add_argument('--out', type=Path, default=HERE / 'TOKEN_PREFLIGHT.json')
    args = parser.parse_args()
    if min(args.cpt_max_length, args.sft_max_length) < 1:
        parser.error('Maximum lengths must be positive')
    # No model weights or GPU are loaded by this program.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    if not tokenizer.eos_token:
        raise ValueError('Tokenizer needs an explicit EOS token for the CPT check')
    manifest = json.loads(args.manifest.read_text())
    result = {'status': 'checking', 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'manifest': {'path': str(args.manifest.resolve()), 'sha256': sha(args.manifest)},
              'model': str(args.model.resolve()), 'script_sha256': sha(__file__),
              'tokenizer_files': {p.name: sha(p) for p in args.model.iterdir()
                                  if p.name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'config.json', 'chat_template.jinja')},
              'eos_token': tokenizer.eos_token,
              'protocol': 'CPT: plain text with EOS appended when absent, tokenized with truncation=False and add_special_tokens=False. SFT: complete chat template including assistant target, no truncation.',
              'cpt_max_length': args.cpt_max_length, 'sft_max_length': args.sft_max_length,
              'levels': {}, 'issues': []}
    cache = {}
    for name, entry in manifest['levels'].items():
        artifact = checked_artifact(entry, args.manifest.parent)
        rows = json.loads(Path(artifact['path']).read_text())
        texts = [r['text'] for r in rows]
        missing = list(dict.fromkeys(x for x in texts if x not in cache))
        for start in range(0, len(missing), 1024):
            chunk = missing[start:start + 1024]
            raw = tokenizer(chunk, add_special_tokens=False, truncation=False)['input_ids']
            eos_texts = [x if x.endswith(tokenizer.eos_token) else x + tokenizer.eos_token for x in chunk]
            with_eos = tokenizer(eos_texts, add_special_tokens=False, truncation=False)['input_ids']
            for text, ids, completed in zip(chunk, raw, with_eos):
                cache[text] = (len(ids), len(completed))
        raw_lengths = [cache[x][0] for x in texts]
        lengths = [cache[x][1] for x in texts]
        exceeded = [{'id': row['id'], 'tokens_with_eos': length} for row, length in zip(rows, lengths)
                    if length > args.cpt_max_length]
        result['levels'][name] = {**artifact, 'raw_text': describe(raw_lengths),
            'with_eos': describe(lengths), 'unique_texts': len(set(texts)),
            'eos_token_allowance': dict(Counter(b - a for a, b in zip(raw_lengths, lengths))),
            'overflow_count': len(exceeded), 'overflow_examples': exceeded[:10]}
        if exceeded:
            result['issues'].append(f'{name}: {len(exceeded)} CPT rows exceed {args.cpt_max_length}')
    sft = resolve_artifact(manifest, args.manifest.parent, ('sft_joint.json', 'sft', 'sft_corrected.json'))
    rows = json.loads(Path(sft['path']).read_text())
    lengths = [chat_length(tokenizer, r['messages']) for r in rows]
    exceeded = [{'id': r['id'], 'tokens': length} for r, length in zip(rows, lengths)
                if length > args.sft_max_length]
    result['sft'] = {**sft, **describe(lengths), 'overflow_count': len(exceeded), 'overflow_examples': exceeded[:10]}
    if exceeded:
        result['issues'].append(f'{len(exceeded)} SFT rows exceed {args.sft_max_length}')
    result['status'] = 'failed' if result['issues'] else 'complete'
    result['all_fit_without_truncation'] = not result['issues']
    atomic_json(args.out, result)
    print(json.dumps({'status': result['status'], 'all_fit_without_truncation': not result['issues'],
                      'cpt': {k: v['with_eos'] for k, v in result['levels'].items()},
                      'sft': {k: result['sft'][k] for k in ('n', 'max', 'p99')},
                      'issues': result['issues'], 'out': str(args.out.resolve())}, indent=2))
    if result['issues']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
