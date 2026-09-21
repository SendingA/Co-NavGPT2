#!/usr/bin/env python3
"""Validate frozen inputs and the pixel-level text-only intervention."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from scripts.build_semantic_text_ablation import sha, write_json
from utils.semantic_ablation import CLASSES, PALETTE


def validate(output):
    manifest = json.loads((output / 'manifest.json').read_text())
    source = ROOT / manifest['source']
    assert sha(source / 'manifest.json') == manifest['source_manifest_sha256']
    for filename, expected in manifest['source_files_sha256'].items():
        assert sha(source / filename) == expected, filename
    for filename, expected in manifest['code_sha256'].items():
        assert sha(ROOT / filename) == expected, filename
    assert manifest['api_calls'] == manifest['new_detector_calls'] == manifest['new_navigation_steps'] == 0
    totals = {'no_text': 0, 'class_text': 0}
    snapshots = []
    for relative in manifest['snapshots']:
        folder, original = output / relative, source / relative
        meta = json.loads((folder / 'metadata.json').read_text())
        src_meta = json.loads((original / 'metadata.json').read_text())
        assert sha(original / 'metadata.json') == meta['source_metadata_sha256']
        assert sha(folder / 'prompt.txt') == sha(original / 'prompt.txt') == meta['prompt_sha256']
        assert meta['frontiers'] == src_meta['frontiers']
        assert meta['agent_cells'] == src_meta['agent_cells']
        assert sha(folder / 'text_support.png') == meta['text_support_sha256']
        mask = np.array(Image.open(folder / 'text_support.png')) > 0
        with np.load(original / 'paired_arrays.npz') as arrays:
            for label in meta['label_plan']['labels']:
                r, c = label['anchor_cell']
                category = CLASSES.index(label['category']) + 1
                assert np.array_equal(arrays['semantic'][r, c], PALETTE[category])
        for arm, info in meta['conditions'].items():
            assert info['image_count'] == len(meta['frontiers'])
            assert info['image_size'] == [720, 540]
            for filename, expected in info['files_sha256'].items():
                assert sha(folder / arm / filename) == expected
            size = sum((folder / arm / f'F{i}.png').stat().st_size for i in range(info['image_count']))
            assert size == info['candidate_png_bytes']
            totals[arm] += size
        changed_counts = []
        for index in range(len(meta['frontiers'])):
            filename = f'F{index}.png'
            assert sha(folder / 'no_text' / filename) == sha(original / 'semantic' / filename)
            a = np.array(Image.open(folder / 'no_text' / filename))
            b = np.array(Image.open(folder / 'class_text' / filename))
            assert a.shape == b.shape == (540, 720, 3)
            changed = np.any(a != b, axis=-1)
            assert not changed[~mask].any()
            assert not mask[:40].any() and not mask[:, 490:].any()
            assert changed.any()
            changed_counts.append(int(changed.sum()))
        snapshots.append({'step': meta['step'], 'candidate_count_per_arm': len(meta['frontiers']),
                          'spatial_labels': len(meta['label_plan']['labels']),
                          'eligible_but_skipped': len(meta['label_plan']['skipped']),
                          'added_text_support_pixels': int(mask.sum()),
                          'changed_pixels_per_candidate': changed_counts})
    result = {'status': 'passed', 'snapshots': snapshots, 'candidate_png_bytes': totals,
              'text_png_increase_percent': round(100 * (totals['class_text'] / totals['no_text'] - 1), 2),
              'checks': ['source input and code hashes', 'byte-identical no-text baseline and prompt',
                         'same frontier IDs and robot cells', 'class anchor agrees with predicted palette',
                         'pixel changes restricted to saved text support', 'unchanged title and legend',
                         'matching image dimensions/counts and encoded file sizes'],
              'interpretation': 'Artifact validation only; no accuracy, latency or privacy-performance claim.'}
    write_json(output / 'validation.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args.output.resolve()), ensure_ascii=False, indent=2))
