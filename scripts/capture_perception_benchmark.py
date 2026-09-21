#!/usr/bin/env python3
"""Freeze RGB/native semantic pairs; no detector or external API sees GT."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MAGNUM_LOG', 'quiet')
os.environ.setdefault('HABITAT_SIM_LOG', 'quiet')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image

CATEGORIES = ['chair', 'bed', 'plant', 'toilet', 'tv_monitor', 'sofa']
PROMPTS = ['chair', 'bed', 'potted plant', 'toilet', 'tv_screen', 'couch', 'person']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit-scenes', type=int, default=36)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    import habitat_sim
    import magnum as mn
    from habitat_sim.utils.common import quat_from_coeffs
    manifest = dict(schema_version=1, prompts=PROMPTS, categories=CATEGORIES,
        selection='Per scene: first and midpoint episode starts, then two category-rotated first-object best goal viewpoints',
        resolution=[640, 480], hfov=79, sensor_height=0.88, seed=1,
        gt='Native HM3D semantic instance IDs mapped by ObjectNav goals_by_category; non-goal objects are background; semantic ID 0 is ignored',
        person_evaluated=False, frames=[], scenes=[])
    shards = sorted((ROOT/'data/datasets/objectnav_hm3d_v2/val/content').glob('*.json.gz'))[:args.limit_scenes]
    for scene_index, shard in enumerate(shards):
        data = json.loads(gzip.decompress(shard.read_bytes()))
        episodes = data['episodes']
        scene = episodes[0]['scene_id']
        mesh = ROOT/'data/scene_datasets'/scene
        annotations = mesh.with_name(mesh.name.replace('.basis.glb', '.semantic.txt'))
        raw_names = {int(r[0]): r[2] for r in csv.reader(annotations.read_text().splitlines()[1:]) if len(r) >= 3}
        id_to_class, goals = {}, {}
        for entries in data['goals_by_category'].values():
            for goal in entries:
                category = goal['object_category']
                class_id = CATEGORIES.index(category) + 1
                object_id = int(goal['object_id'])
                assert object_id in raw_names
                assert object_id not in id_to_class or id_to_class[object_id] == class_id
                id_to_class[object_id] = class_id
                if goal.get('view_points'):
                    goals.setdefault(category, []).append(goal)
        views = []
        for i in (0, len(episodes)//2):
            ep = episodes[i]
            views.append(dict(kind='start', position=ep['start_position'], rotation=ep['start_rotation'], episode_id=ep['episode_id']))
        order = CATEGORIES[scene_index % 6:] + CATEGORIES[:scene_index % 6]
        for category in [c for c in order if c in goals][:2]:
            goal = sorted(goals[category], key=lambda g: int(g['object_id']))[0]
            view = max(goal['view_points'], key=lambda v: v['iou'])
            views.append(dict(kind='goal_view', category=category, object_id=int(goal['object_id']),
                              position=view['agent_state']['position'], rotation=view['agent_state']['rotation']))
        cfg = habitat_sim.SimulatorConfiguration()
        cfg.scene_id = str(mesh)
        cfg.scene_dataset_config_file = str(ROOT/'data/scene_datasets/hm3d_v0.2/hm3d_annotated_basis.scene_dataset_config.json')
        cfg.gpu_device_id = 0
        cfg.enable_physics = False
        agent = habitat_sim.agent.AgentConfiguration()
        sensors = []
        for uuid, sensor_type in [('rgb', habitat_sim.SensorType.COLOR), ('semantic', habitat_sim.SensorType.SEMANTIC)]:
            spec = habitat_sim.CameraSensorSpec()
            spec.uuid, spec.sensor_type = uuid, sensor_type
            spec.resolution, spec.position, spec.hfov = [480, 640], mn.Vector3(0, 0.88, 0), mn.Deg(79)
            sensors.append(spec)
        agent.sensor_specifications = sensors
        sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent]))
        sim.seed(1)
        scene_folder = out/shard.stem.replace('.json', '')
        scene_folder.mkdir()
        mapping = {str(i): {'class_id': c, 'category': CATEGORIES[c-1], 'raw_name': raw_names[i]} for i,c in id_to_class.items()}
        (scene_folder/'mapping.json').write_text(json.dumps(mapping, indent=2)+'\n')
        try:
            for i, view in enumerate(views):
                state = habitat_sim.AgentState()
                state.position, state.rotation = view['position'], quat_from_coeffs(view['rotation'])
                sim.initialize_agent(0, state)
                obs = sim.get_sensor_observations()
                instances = obs['semantic'].astype(np.int32)
                if not np.any(instances > 0):
                    raise RuntimeError('Native semantic sensor returned no annotated instances')
                labels = np.zeros(instances.shape, np.uint8)
                labels[instances == 0] = 255
                for instance_id, class_id in id_to_class.items():
                    labels[instances == instance_id] = class_id
                prefix = scene_folder/f'{i:02d}_{view["kind"]}'
                Image.fromarray(obs['rgb'][..., :3]).save(str(prefix)+'_rgb.png')
                Image.fromarray(labels).save(str(prefix)+'_gt.png')
                np.savez_compressed(str(prefix)+'_instances.npz', instances=instances)
                # Retain invisible goals rather than select easier frames using model results.
                if view['kind'] == 'goal_view':
                    view['target_visible_pixels'] = int((instances == view['object_id']).sum())
                frame = dict(id=f'{scene_folder.name}_{i:02d}', scene=scene_folder.name, view=view,
                    rgb=str(prefix.relative_to(out))+'_rgb.png', gt=str(prefix.relative_to(out))+'_gt.png',
                    instances=str(prefix.relative_to(out))+'_instances.npz',
                    rgb_sha256=sha(str(prefix)+'_rgb.png'), gt_sha256=sha(str(prefix)+'_gt.png'),
                    gt_pixels={c:int((labels == j+1).sum()) for j,c in enumerate(CATEGORIES)})
                manifest['frames'].append(frame)
        finally:
            sim.close()
        manifest['scenes'].append(dict(scene_id=scene, shard=str(shard.relative_to(ROOT)), shard_sha256=sha(shard),
            semantic_annotations_sha256=sha(annotations), goal_instances=len(id_to_class)))
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        print(f'captured {scene_index+1}/{len(shards)} scenes; {len(manifest["frames"])} frames', flush=True)


if __name__ == '__main__':
    main()
