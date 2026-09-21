#!/usr/bin/env python3
"""Stage 2a: add spatial class text to frozen stage-1 semantic PNGs, no API."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from utils.semantic_ablation import save_review_sheet
from utils.semantic_text_ablation import add_labels, plan_labels


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def build(source, output):
    manifest = json.loads((source / 'manifest.json').read_text())
    output.mkdir(parents=True, exist_ok=False)
    sources = {}
    snapshots = []
    for relative in manifest['snapshots']:
        src, dest = source / relative, output / relative
        dest.mkdir(parents=True)
        meta = json.loads((src / 'metadata.json').read_text())
        with np.load(src / 'paired_arrays.npz') as arrays:
            plan = plan_labels(arrays['semantic'], meta)
        for name in ('metadata.json', 'paired_arrays.npz', 'prompt.txt'):
            sources[str((src / name).relative_to(source))] = sha(src / name)
        # Baseline files and prompt are reused byte-for-byte, not rerendered.
        shutil.copyfile(src / 'prompt.txt', dest / 'prompt.txt')
        conditions = {}
        text_masks = []
        for arm in ('no_text', 'class_text'):
            folder = dest / arm
            folder.mkdir()
            images, masks = [], []
            for index, filename in enumerate(meta['conditions']['semantic']['candidate_files']):
                original = src / filename
                assert sha(original) == meta['conditions']['semantic']['files_sha256'][original.name]
                sources[str(original.relative_to(source))] = sha(original)
                with Image.open(original) as im:
                    im = im.convert('RGB')
                    if arm == 'no_text':
                        shutil.copyfile(original, folder / original.name)
                        image = im.copy()
                    else:
                        image, mask = add_labels(im, plan)
                        before, after = np.asarray(im), np.asarray(image)
                        assert np.array_equal(before[~mask], after[~mask])
                        assert np.array_equal(before[:40], after[:40])
                        assert np.array_equal(before[:, 490:], after[:, 490:])
                        masks.append(mask)
                        image.save(folder / original.name)
                    images.append(image)
            save_review_sheet(images, folder / 'review_sheet.png')
            conditions[arm] = {'image_count': len(images), 'image_size': [720, 540],
                               'candidate_png_bytes': sum((folder / Path(f).name).stat().st_size for f in meta['conditions']['semantic']['candidate_files']),
                               'files_sha256': {f.name: sha(f) for f in sorted(folder.glob('*.png'))}}
            if masks:
                for mask in masks[1:]:
                    assert np.array_equal(mask, masks[0])
                Image.fromarray(masks[0].astype(np.uint8) * 255).save(dest / 'text_support.png')
        result = {'step': meta['step'], 'frontiers': meta['frontiers'],
                  'agent_cells': meta['agent_cells'], 'label_plan': plan,
                  'prompt_sha256': sha(dest / 'prompt.txt'), 'conditions': conditions,
                  'source_metadata_sha256': sha(src / 'metadata.json'),
                  'text_support_sha256': sha(dest / 'text_support.png')}
        write_json(dest / 'metadata.json', result)
        snapshots.append(relative)
    result = {'stage': '2a_class_text_only', 'source': str(source.relative_to(ROOT)),
              'source_manifest_sha256': sha(source / 'manifest.json'),
              'source_files_sha256': sources,
              'code_sha256': {f: sha(ROOT / f) for f in ['utils/semantic_text_ablation.py', 'scripts/build_semantic_text_ablation.py', 'utils/semantic_ablation.py']},
              'variable': 'spatial class words only; baseline legend unchanged',
              'new_detector_calls': 0, 'api_calls': 0, 'new_navigation_steps': 0,
              'instance_ids_added': False, 'semantic_predictions_changed': False,
              'min_component_cells': 25, 'snapshots': snapshots,
              'review': 'offline, non-blinded conversation assistant; decisions not executed'}
    write_json(output / 'manifest.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.source.resolve(), args.output.resolve())
    print(f"Built {len(result['snapshots'])} paired snapshots; no API or detector calls.")
