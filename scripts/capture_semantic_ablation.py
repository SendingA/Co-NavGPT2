#!/usr/bin/env python3
"""Capture texture/semantic map pairs from ONE ordinary navigation trace.

The navigation policy remains co_ut + FMM. Conversation-assistant reviews of
these frozen observations are offline decisions, not executed policy actions.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import open3d as o3d
from PIL import Image

from utils.semantic_ablation import (
    CLASSES, PALETTE, array_hash, common_crop, detection_labels, point_labels,
    render_candidate, save_review_sheet, snapped_palette_map,
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_episode(source, episode_id, category, output):
    with gzip.open(source, "rt") as stream:
        data = json.load(stream)
    episodes = [e for e in data["episodes"]
                if str(e["episode_id"]) == episode_id and e["object_category"] == category]
    if len(episodes) != 1:
        raise ValueError("select exactly one episode by ID and category")
    data["episodes"] = episodes
    data.pop("content_scenes_path", None)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Canonical gzip avoids encoding creation time or the local output path.
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    output.write_bytes(gzip.compress(payload, mtime=0))
    return episodes[0]


class Capture:
    def __init__(self, output, args, every, original_map):
        self.output, self.args, self.every = output, args, every
        self.semantic_mapper = original_map(args)
        self.agents = {}
        self.frames = {}
        self.trace = []
        self.snapshots = []
        self.map_count = 0
        self.detector_calls = 0
        self.last_step = None

    def record_agent(self, agent, observations):
        labels = detection_labels(agent.review_detections, observations["rgb"].shape[:2])
        original = agent.latest_point_sum
        ids = point_labels(original.points, agent.review_transform, agent.camera_K, labels)
        semantic = copy.deepcopy(original)
        semantic.colors = o3d.utility.Vector3dVector(PALETTE[ids].astype(float) / 255.0)
        np.testing.assert_array_equal(original.points, semantic.points)
        self.frames[agent.agent_id] = {
            "semantic": semantic, "labels": labels,
            "rgb": observations["rgb"].copy(),
            "points_hash": array_hash(np.asarray(original.points)),
        }
        self.agents[agent.agent_id] = agent

    def record_map(self, mapper, point_sum, height, result):
        obstacle, explored, texture = result
        agents = [self.agents[i] for i in sorted(self.agents)]
        if len(agents) != self.args.num_agents:
            raise RuntimeError("capture requires all agent observations before team mapping")
        step = int(agents[0].l_step)
        semantic_cloud = o3d.geometry.PointCloud()
        for i in sorted(self.frames):
            semantic_cloud += self.frames[i]["semantic"]
        np.testing.assert_array_equal(point_sum.points, semantic_cloud.points)
        sem_obstacle, sem_explored, colors = self.semantic_mapper.Map_Extraction(semantic_cloud, height)
        np.testing.assert_array_equal(obstacle, sem_obstacle)
        np.testing.assert_array_equal(explored, sem_explored)
        np.testing.assert_array_equal(mapper.z_buffer, self.semantic_mapper.z_buffer)
        geometry_hash = array_hash(np.asarray(point_sum.points))
        self.trace.append({
            "step": step, "point_geometry_sha256": geometry_hash,
            "obstacle_sha256": array_hash(obstacle), "explored_sha256": array_hash(explored),
            "agent_cells": [a.current_grid_pose for a in agents],
            "detector_calls": self.detector_calls,
        })
        if step % self.every:
            return
        scores, edges, frontiers = mapper.Frontier_Det(threshold_point=8)
        if not frontiers:
            return
        semantic = snapped_palette_map(colors, np.isfinite(mapper.z_buffer))
        crop = common_crop(explored)
        cells = [list(map(int, a.current_grid_pose)) for a in agents]
        headings = [float(np.arctan2(a.review_transform[2, 2], a.review_transform[0, 2])) for a in agents]
        folder = self.output / "snapshots" / f"step_{step:04d}"
        folder.mkdir(parents=True)
        prompt = (
            f"Two robots are searching for {agents[0].goal_name}. "
            "Choose one of the shown frontier IDs for each robot using only the maps. "
            "Prefer useful unexplored regions and avoid redundant assignments when possible. "
            "Both conditions have the same category-colored outlines and legend. "
            "The legend describes category colors; gray in the semantic view means observed but unlabeled geometry, "
            "not free space. Colors in the texture condition are appearance colors, not class IDs. "
            "Do not infer a category for unknown geometry. You have no target location, "
            "future observations, ground-truth semantic labels or shortest paths. "
            'Return {"robot_0":"F0", "robot_1":"F1"} with brief observable evidence '
            "and uncertainty. This is a frozen-observation review; choices are not executed."
        )
        (folder / "prompt.txt").write_text(prompt + "\n")
        condition_data = {}
        for name, base in (("texture", texture), ("semantic", semantic)):
            dest = folder / name
            dest.mkdir()
            Image.fromarray(base).save(dest / "base_map.png")
            images = []
            for i in range(len(frontiers)):
                image = render_candidate(base, obstacle, edges, frontiers, cells, headings, i, crop, agents[0].goal_name, semantic_categories=semantic)
                image.save(dest / f"F{i}.png")
                images.append(image)
            save_review_sheet(images, dest / "review_sheet.png")
            condition_data[name] = {
                "candidate_image_count": len(images), "image_size": [720, 540],
                "candidate_files": [f"{name}/F{i}.png" for i in range(len(images))],
                "encoded_png_bytes": sum((dest / f"F{i}.png").stat().st_size for i in range(len(images))),
                "base_map_sha256": array_hash(base),
                "files_sha256": {p.name: sha256(p) for p in sorted(dest.glob("*.png"))},
            }
        # These diagnostic views are excluded from reviewer inputs.
        diagnostics = folder / "diagnostics_not_for_reviewer"
        diagnostics.mkdir()
        for i, frame in self.frames.items():
            Image.fromarray(frame["rgb"]).save(diagnostics / f"agent_{i}_rgb.png")
            Image.fromarray(PALETTE[frame["labels"]]).save(diagnostics / f"agent_{i}_semantic.png")
        np.savez_compressed(folder / "paired_arrays.npz", obstacle=obstacle, explored=explored,
                            edges=edges, texture=texture, semantic=semantic)
        known = np.any(semantic != PALETTE[0], axis=-1) & np.isfinite(mapper.z_buffer)
        metadata = {
            "step": step, "goal_category": agents[0].goal_name,
            "frontiers": [{"id": f"F{i}", "cell": p, "component_cells": float(scores[i])}
                          for i, p in enumerate(frontiers)],
            "agent_cells": cells, "headings_radians": headings, "crop": crop, "classes": CLASSES,
            "palette_rgb": PALETTE.tolist(), "detector_calls": self.detector_calls,
            "point_geometry_sha256": geometry_hash,
            "obstacle_sha256": array_hash(obstacle), "explored_sha256": array_hash(explored),
            "frontier_sha256": array_hash(edges), "prompt_sha256": sha256(folder / "prompt.txt"),
            "geometry_equal": True, "obstacle_equal": True, "explored_equal": True,
            "z_buffer_equal": True, "known_semantic_cells": int(known.sum()),
            "observed_surface_cells": int(np.isfinite(mapper.z_buffer).sum()),
            "conditions": condition_data,
        }
        write_json(folder / "metadata.json", metadata)
        self.snapshots.append(str(folder.relative_to(self.output)))
        print(f"[paired-capture] step={step} frontiers={len(frontiers)} known_cells={known.sum()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-shard", type=Path, required=True)
    parser.add_argument("--episode-id", default="4")
    parser.add_argument("--category", default="chair")
    parser.add_argument("--steps", type=int, default=31)
    parser.add_argument("--capture-every", type=int, default=10)
    cli = parser.parse_args()
    if cli.steps < 1 or cli.capture_every < 1:
        parser.error("steps and capture-every must be positive")
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "frozen_dataset" / "val.json.gz"
    episode = select_episode(cli.source_shard, cli.episode_id, cli.category, dataset)
    from arguments import get_args
    import main as navigation
    from multiprocessing import Queue

    command_args = ["main.py", "--num_agents", "2", "--max_episodes", "1",
                    "--max_episode_steps", str(cli.steps), "--dataset_path", str(dataset),
                    "--seed", "1", "--nav_mode", "co_ut", "--local_planner", "fmm",
                    "--dump_location", str(output / "navigation")]
    with patch.object(sys, "argv", command_args):
        args = get_args()
    original_agent, original_map = navigation.VLM_Agent, navigation.Global_Map_Proc
    capture = Capture(output, args, cli.capture_every, original_map)

    class RecordingAgent(original_agent):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if tuple(self.classes) != CLASSES:
                raise ValueError("the frozen detector vocabulary changed")
            detect = self.obj_det_seg.detect

            def record_detect(image):
                result = detect(image)
                capture.detector_calls += 1
                self.review_detections = result
                return result

            self.obj_det_seg.detect = record_detect

        def get_transform_matrix(self, state):
            transform = super().get_transform_matrix(state)
            self.review_transform = transform.copy()
            return transform

        def mapping(self, observations, state):
            super().mapping(observations, state)
            capture.record_agent(self, observations)

    class RecordingMap(original_map):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.primary = capture.map_count == 0
            capture.map_count += 1

        def reset(self):
            super().reset()
            if getattr(self, "primary", False):
                capture.semantic_mapper.reset()

        def Map_Extraction(self, point_sum, height, *a, **kw):
            result = super().Map_Extraction(point_sum, height, *a, **kw)
            if self.primary:
                capture.record_map(self, point_sum, height, result)
            return result

    source_files = ["main.py", "arguments.py", "agents/vlm_agents.py",
                    "utils/explored_map_utils.py", "utils/semantic_ablation.py",
                    "utils/detection_segmentation.py", "scripts/capture_semantic_ablation.py",
                    "configs/multi_objectnav_hm3d.yaml"]
    manifest = {
        "schema_version": 1, "stage": "1_frozen_observation_representation_only",
        "variable": "point color: original RGB versus predicted category palette",
        "collector_policy": "co_ut + FMM; assistant decisions do not drive this trace",
        "source_sha256": {p: sha256(ROOT / p) for p in source_files},
        "weights_sha256": {p: sha256(ROOT / p) for p in ("mobile_sam.pt", "yolov8l-world.pt")},
        "dataset_sha256": sha256(dataset), "source_shard_sha256": sha256(cli.source_shard),
        "episode_id": cli.episode_id, "goal_category": cli.category,
        "scene_id": episode["scene_id"], "seed": 1, "num_agents": 2,
        "max_episode_steps": cli.steps, "capture_every": cli.capture_every,
        "image_size": [720, 540], "detector_vocabulary": CLASSES,
        "same_prompt_and_marks": True, "same_image_count_per_pair": True,
        "same_semantic_outlines": True,
        "texture_condition": "original RGB plus the same semantic boundaries and legend",
        "class_labels_added": False, "extra_detector_passes": 0,
        "geometry_policy": "identical retained cloud points and z-buffer winners",
        "label_projection": "nearest pixel from predicted masks onto retained voxel cloud",
        "model_review": "conversation assistant; qualitative and not blinded",
        "api_calls": 0, "benchmark_claims": False,
    }
    write_json(output / "manifest.json", manifest)
    started = time.monotonic()
    with patch.object(navigation, "VLM_Agent", RecordingAgent), patch.object(navigation, "Global_Map_Proc", RecordingMap):
        metrics = navigation.main(args, Queue(), Queue())
    if "utils.chat_utils" in sys.modules:
        raise AssertionError("unexpected API chat path was loaded")
    manifest.update(snapshots=capture.snapshots, frames=len(capture.trace),
                    detector_calls=capture.detector_calls, collector_metrics=metrics,
                    collector_wall_seconds=time.monotonic() - started,
                    api_chat_module_loaded=False)
    if not capture.snapshots:
        raise RuntimeError("no frontier snapshots captured")
    assert capture.detector_calls == 2 * len(capture.trace)
    write_json(output / "manifest.json", manifest)
    write_json(output / "trace.json", capture.trace)
    print(f"Completed {len(capture.snapshots)} paired snapshots; no API calls.")


if __name__ == "__main__":
    main()
