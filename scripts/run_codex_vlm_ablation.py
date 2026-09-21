#!/usr/bin/env python3
"""Noninteractive, fresh-thread Codex SDK review of frozen stage-2a pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vlm.codex_client import call_worker, decide, image_data_url


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def make_cases(source, steps):
    source_manifest = json.loads((source / 'manifest.json').read_text())
    cases = []
    found = set()
    for relative in source_manifest['snapshots']:
        folder = source / relative
        meta = json.loads((folder / 'metadata.json').read_text())
        if meta['step'] not in steps:
            continue
        found.add(meta['step'])
        for condition in ('no_text', 'class_text'):
            info = meta['conditions'][condition]
            images = [folder / condition / f'F{i}.png' for i in range(info['image_count'])]
            for image in images:
                if sha(image) != info['files_sha256'][image.name]:
                    raise ValueError('Source image hash mismatch')
            if sha(folder / 'prompt.txt') != meta['prompt_sha256']:
                raise ValueError('Source prompt hash mismatch')
            cases.append({'step': meta['step'], 'condition': condition,
                          'num_agents': len(meta['agent_cells']),
                          'frontier_ids': [f['id'] for f in meta['frontiers']],
                          'prompt_file': str((folder / 'prompt.txt').relative_to(source)),
                          'image_files': [str(x.relative_to(source)) for x in images],
                          'input_sha256': {str(x.relative_to(source)): sha(x) for x in [folder / 'prompt.txt', *images]}})
    if found != set(steps):
        raise ValueError('One or more requested snapshot steps do not exist')
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'outputs/semantic_ablation/stage2a_v1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, nargs='+', default=[10])
    parser.add_argument('--max-requests', type=int, default=2)
    parser.add_argument('--order-seed', type=int, default=1)
    parser.add_argument('--model', default=None)
    parser.add_argument('--effort', choices=['low', 'medium', 'high'], default='medium')
    parser.add_argument('--sdk-python', default=None)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    source = args.source.resolve()
    cases = make_cases(source, args.steps)
    if len(cases) > args.max_requests:
        parser.error('Selected paired cases exceed --max-requests; choose fewer steps or explicitly increase the cap')
    random.Random(args.order_seed).shuffle(cases)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'source': str(source.relative_to(ROOT)), 'cases': cases,
                'source_manifest_sha256': sha(source / 'manifest.json'),
                'code_sha256': {f: sha(ROOT / f) for f in ['scripts/run_codex_vlm_ablation.py', 'src/vlm/codex_client.py', 'src/vlm/codex_sdk_worker.py']},
                'model_requested': args.model, 'effort': args.effort,
                'request_count': len(cases), 'order_seed': args.order_seed,
                'status': 'dry_run' if args.dry_run else 'in_progress',
                'fresh_thread_per_request': True, 'assistant_history_supplied': False,
                'sdk_requests_attempted': 0, 'completed_requests': 0,
                'navigation_choices_executed': False}
    write_json(args.output / 'manifest.json', manifest)
    if args.dry_run:
        print('Validated paired inputs; dry run made no SDK/model calls.')
        return
    doctor = call_worker(doctor=True, sdk_python=args.sdk_python, timeout=args.timeout)
    manifest['model_requested'] = args.model or doctor['model_requested']
    manifest['runtime'] = doctor
    write_json(args.output / 'manifest.json', manifest)
    for case in cases:
        request_id = f"step_{case['step']:04d}_{case['condition']}"
        print(f'Starting {request_id}', flush=True)
        manifest['sdk_requests_attempted'] += 1
        write_json(args.output / 'manifest.json', manifest)
        started = time.monotonic()
        try:
            result = decide(prompt=(source / case['prompt_file']).read_text(),
                            images=[image_data_url(source / name) for name in case['image_files']],
                            num_agents=case['num_agents'], frontier_ids=case['frontier_ids'],
                            model=manifest['model_requested'], effort=args.effort,
                            sdk_python=args.sdk_python, timeout=args.timeout)
        except Exception as error:
            manifest['status'] = 'failed'
            write_json(args.output / (request_id + '.error.json'), {'error_type': type(error).__name__, 'error': str(error)})
            write_json(args.output / 'manifest.json', manifest)
            raise
        result.update(step=case['step'], condition=case['condition'], input_sha256=case['input_sha256'],
                      caller_wall_seconds=time.monotonic() - started)
        write_json(args.output / (request_id + '.json'), result)
        manifest['completed_requests'] += 1
        write_json(args.output / 'manifest.json', manifest)
        print(f"Completed {request_id}: {json.dumps(result['decision'], ensure_ascii=False)}", flush=True)
    manifest['status'] = 'completed'
    write_json(args.output / 'manifest.json', manifest)


if __name__ == '__main__':
    main()
