#!/usr/bin/env python3
"""Expand ObjectNav goal labels to all native instances with the same taxonomy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    manifest = json.loads((source/'manifest.json').read_text())
    aliases = {}
    for file in sorted(source.glob('*/mapping.json')):
        for value in json.loads(file.read_text()).values():
            name, category = value['raw_name'], value['class_id']
            if name in aliases and aliases[name] != category:
                raise ValueError('Ambiguous native taxonomy')
            aliases[name] = category
    shutil.copytree(source, out)
    changed, mapping = 0, {}
    for scene in manifest['scenes']:
        scene_key = Path(scene['shard']).name.split('.')[0]
        mesh = ROOT/'data/scene_datasets'/scene['scene_id']
        annotations = mesh.with_name(mesh.name.replace('.basis.glb','.semantic.txt'))
        mapping[scene_key] = {int(r[0]):aliases[r[2]] for r in csv.reader(annotations.read_text().splitlines()[1:]) if len(r)>=3 and r[2] in aliases}
    for frame in manifest['frames']:
        gt = np.array(Image.open(source/frame['gt']))
        instances = np.load(source/frame['instances'])['instances']
        labels = np.zeros(gt.shape,np.uint8)
        labels[instances==0] = 255
        for instance,category in mapping[frame['scene']].items():
            labels[instances==instance] = category
        assert np.array_equal(labels[(gt>0)&(gt<255)],gt[(gt>0)&(gt<255)])
        changed += int((gt!=labels).sum())
        Image.fromarray(labels).save(out/frame['gt'])
        frame['gt_sha256'] = hashlib.sha256((out/frame['gt']).read_bytes()).hexdigest()
        frame['gt_pixels'] = {c:int((labels==i+1).sum()) for i,c in enumerate(manifest['categories'])}
        frame['instances_sha256'] = hashlib.sha256((out/frame['instances']).read_bytes()).hexdigest()
    manifest['gt'] = 'Native HM3D instance labels; exact raw-category aliases derived consistently from all 36 ObjectNav shards, then applied to ALL native instances; other categories background; semantic ID 0 ignored'
    manifest['taxonomy_aliases'] = aliases
    manifest['annotation_refinement'] = dict(changed_pixels=changed,
        reason='ObjectNav goal lists omit some visible native chair/plant instances; do not count their correct detection as false positives',
        source_manifest_sha256=hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest())
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'frames':len(manifest['frames']),'changed_pixels':changed,'aliases':len(aliases)}))


if __name__ == '__main__':
    main()
