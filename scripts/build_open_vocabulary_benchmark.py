#!/usr/bin/env python3
"""Relabel frozen native instance renders using the full global HM3D vocabulary."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VOID = 65535
EXCLUDED = {'unknown', 'unknown/remove'}
# Exact architectural surface names; all other labels remain in the object group.
SURFACES = {'wall','floor','ceiling','door frame','window frame','baseboard','beam',
            'column','pillar','stairs','stair','staircase','railing','balustrade','roof',
            'countertop','kitchen countertop','bathroom countertop','shower wall',
            'shower floor','shower ceiling','wall panel','ceiling beam'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source,out=args.source.resolve(),args.output.resolve()
    manifest=json.loads((source/'manifest.json').read_text())
    raw={}
    for scene in manifest['scenes']:
        key=Path(scene['shard']).name.split('.')[0]
        mesh=ROOT/'data/scene_datasets'/scene['scene_id']
        annotation=mesh.with_name(mesh.name.replace('.basis.glb','.semantic.txt'))
        raw[key]={int(r[0]):r[2] for r in csv.reader(annotation.read_text().splitlines()[1:]) if len(r)>=3}
    vocabulary=sorted({name for mapping in raw.values() for name in mapping.values()}-EXCLUDED)
    ids={name:i+1 for i,name in enumerate(vocabulary)}
    assert len(ids)<VOID-1
    out.mkdir(parents=True,exist_ok=False)
    totals=np.zeros(len(ids),np.int64)
    observed_frames=np.zeros(len(ids),np.int64)
    for frame in manifest['frames']:
        for field in ('rgb','instances'):
            src,dst=source/frame[field],out/frame[field]
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
            assert sha(dst)==frame[field+'_sha256']
        instances=np.load(out/frame['instances'])['instances']
        labels=np.full(instances.shape,VOID,np.uint16)
        for instance,name in raw[frame['scene']].items():
            if name not in EXCLUDED:
                labels[instances==instance]=ids[name]
        # All unknown/unmapped geometry is void, never a made-up named class.
        Image.fromarray(labels).save(out/frame['gt'])
        frame['gt_sha256']=sha(out/frame['gt'])
        count=np.bincount(labels[labels!=VOID],minlength=len(ids)+1)[1:]
        frame['gt_pixels']={vocabulary[i]:int(n) for i,n in enumerate(count) if n}
        totals+=count
        observed_frames+=count>0
    manifest.update(schema_version=2,protocol='global_native_open_vocabulary',categories=vocabulary,
        prompts=vocabulary,ignore_index=VOID,num_classes=len(ids),
        gt='Exact full native names; unknown and unknown/remove and semantic ID 0/unmapped IDs are ignored; no task-category collapsing',
        vocabulary_source='Union of native category names in all 36 scenes; identical vocabulary for every image/model, not per-image GT prompts',
        taxonomy_aliases={},annotation_refinement=None,
        source_manifest_sha256=sha(source/'manifest.json'),
        surface_class_ids=[ids[n]-1 for n in sorted(SURFACES&ids.keys())],
        class_gt_pixels=totals.tolist(),class_gt_frame_counts=observed_frames.tolist(),
        observed_classes=int(np.count_nonzero(totals)),
        limitation='Image selection inherited from six-goal experiment; vocabulary includes all scene labels but 144 views do not cover all classes; not a held-out-category generalization benchmark')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'vocabulary':len(ids),'observed_classes':int(np.count_nonzero(totals)),
                      'frames':len(manifest['frames']),'scenes':len(manifest['scenes'])}))


if __name__=='__main__':main()
