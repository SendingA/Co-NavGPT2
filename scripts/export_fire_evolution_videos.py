#!/usr/bin/env python3
"""Export one continuous fixed-camera MP4 for each paper fire template.

The four scenarios are the staged plans used by the paper's "Evolution of
Fire Scenarios" figure.  Each video samples the FireWorld timeline
continuously, renders flame and smoke through the RGB camera with Torch CUDA,
and writes H.264 directly through ffmpeg without retaining individual frames.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.capture_fire_type_gallery import (  # noqa: E402
    DEFAULT_SCENARIOS,
    FIRE_TYPE_LABELS,
    Scenario,
    _extract_visual_observation,
    _load_config,
    _load_plan,
    _make_suite,
    _metric_depth,
    _search_sequence_pose,
    _yaw_quaternion_facing,
    active_ignitions,
)


VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
PREFERRED_VIEW_INDEX = {"multi_origin": 1}


def sampled_fire_times(
    *, start_s: float, end_s: float, fps: int, video_duration_s: float
) -> np.ndarray:
    """Return one deterministic FireWorld time for every encoded frame."""

    if fps <= 0:
        raise ValueError("fps must be positive")
    if video_duration_s <= 0:
        raise ValueError("video_duration_s must be positive")
    if end_s <= start_s:
        raise ValueError("end_s must be greater than start_s")
    frame_count = max(2, int(round(float(fps) * float(video_duration_s))))
    return np.linspace(float(start_s), float(end_s), frame_count, dtype=np.float64)


def _phase_name(plan: Mapping[str, Any], fire_time_s: float) -> str:
    authored = plan.get("paper_spread_sequence_times_s")
    if isinstance(authored, list) and len(authored) == 3:
        early, middle, late = [float(value) for value in authored]
    else:
        shown_end = min(float(plan.get("duration_s", 180.0)), 180.0)
        early, middle, late = (0.0, shown_end / 2.0, shown_end)
    if fire_time_s < (early + middle) / 2.0:
        return "EARLY"
    if fire_time_s < (middle + late) / 2.0:
        return "MIDDLE"
    return "LATE"


def compose_video_frame(
    rgb_fire_smoke: np.ndarray,
    *,
    scenario: Scenario,
    plan: Mapping[str, Any],
    fire_time_s: float,
    frame_index: int,
    frame_count: int,
) -> np.ndarray:
    """Letterbox a 4:3 RGB observation into a labelled 16:9 BGR frame."""

    rgb = np.asarray(rgb_fire_smoke)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("rgb_fire_smoke must be an HxWx3 image")
    scale = min(VIDEO_WIDTH / rgb.shape[1], VIDEO_HEIGHT / rgb.shape[0])
    width = max(2, int(round(rgb.shape[1] * scale)))
    height = max(2, int(round(rgb.shape[0] * scale)))
    image = cv2.resize(
        cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2BGR),
        (width, height),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((VIDEO_HEIGHT, VIDEO_WIDTH, 3), 12, dtype=np.uint8)
    x0 = (VIDEO_WIDTH - width) // 2
    y0 = (VIDEO_HEIGHT - height) // 2
    canvas[y0 : y0 + height, x0 : x0 + width] = image

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (VIDEO_WIDTH, 86), (0, 0, 0), -1)
    cv2.rectangle(
        overlay, (0, VIDEO_HEIGHT - 58), (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0), -1
    )
    canvas = cv2.addWeighted(overlay, 0.74, canvas, 0.26, 0.0)

    label = FIRE_TYPE_LABELS[scenario.fire_type]
    cv2.putText(
        canvas,
        f"Evolution of Fire Scenarios | {label}",
        (30, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.88,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    active = active_ignitions(plan, fire_time_s)
    cv2.putText(
        canvas,
        (
            f"{_phase_name(plan, fire_time_s)}   Fire time {fire_time_s:6.1f} s"
            f"   Active sources {len(active)}/{len(plan['ignitions'])}"
        ),
        (31, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.61,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Scene {scenario.scene_id} | {plan.get('intensity', 'unknown').title()} intensity",
        (30, VIDEO_HEIGHT - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (215, 215, 215),
        1,
        cv2.LINE_AA,
    )
    progress = float(frame_index + 1) / float(frame_count)
    cv2.rectangle(
        canvas,
        (0, VIDEO_HEIGHT - 7),
        (int(round(VIDEO_WIDTH * progress)), VIDEO_HEIGHT - 1),
        (38, 132, 255),
        -1,
    )
    return canvas


def _open_ffmpeg(path: Path, *, fps: int) -> subprocess.Popen:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s:v",
        f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_scenario(args: argparse.Namespace, scenario: Scenario, order: int) -> Path:
    import habitat
    from habitat import Env

    from utils.fire_world.runtime import FireWorld
    from utils.fire_world.scene import FireClock, FireScene
    from utils.general_utils import get_camera_K

    scenes_root = Path(args.scenes_root).resolve()
    fire_root = Path(args.fire_world_root).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    plan = _load_plan(scenario, scenes_root)
    timeline = fire_root / scenario.scene_id / scenario.plan_id / "timeline.npz"
    if not timeline.exists():
        raise FileNotFoundError(f"missing staged timeline: {timeline}")

    config = _load_config(args)
    env = Env(config=config)
    try:
        matching = [
            episode
            for episode in env.episodes
            if scenario.scene_id in str(episode.scene_id)
        ]
        if not matching:
            raise RuntimeError(
                f"configured dataset has no episode for scene {scenario.scene_id}"
            )
        env.current_episode = matching[0]
        env.reset()
        main_agent = config.habitat.simulator.agents_order[0]
        sensors = config.habitat.simulator.agents[main_agent].sim_sensors
        rgb_cfg = sensors.rgb_sensor
        depth_cfg = sensors.depth_sensor
        camera_k = get_camera_K(
            int(rgb_cfg.width), int(rgb_cfg.height), float(rgb_cfg.hfov)
        )
        max_depth_m = float(depth_cfg.max_depth)

        fw = FireWorld.load(scenario.scene_id, scenario.plan_id, out_root=fire_root)
        fire_scene = FireScene(fw=fw, clock=FireClock(mode="step"))
        search_dir = output_root / "pose_search" / f"{order:02d}_{scenario.fire_type}"
        search_dir.mkdir(parents=True, exist_ok=True)
        position, target, source, sequence_times, search_metrics = _search_sequence_pose(
            sim=env.sim,
            scene=fire_scene,
            plan=plan,
            camera_k=camera_k,
            output_dir=search_dir,
            seed=args.seed + order,
            max_depth_m=max_depth_m,
            hfov_deg=float(rgb_cfg.hfov),
            device=args.device,
            preview_steps=args.preview_steps,
            preview_scale=args.preview_scale,
        )
        rotation = _yaw_quaternion_facing(position, target)
        if env.sim.set_agent_state(position, rotation, agent_id=0) is False:
            raise RuntimeError(f"simulator rejected selected camera pose {position}")
        observation = _extract_visual_observation(env.sim)
        rgb_clean = np.asarray(observation["rgb"])[..., :3]
        if rgb_clean.dtype != np.uint8:
            rgb_clean = np.clip(rgb_clean, 0, 255).astype(np.uint8)
        depth_m = _metric_depth(observation, max_depth_m)
        agent_state = env.sim.get_agent_state(0)

        suite = _make_suite(
            scene=fire_scene,
            camera_k=camera_k,
            output_dir=output_root,
            seed=args.seed + 100 + order,
            max_depth_m=max_depth_m,
            hfov_deg=float(rgb_cfg.hfov),
            n_steps=args.n_steps,
            render_scale=args.render_scale,
            device=args.device,
            procedural=True,
        )
        end_fire_s = min(
            float(fw.times[-1]),
            float(sequence_times[-1]) + float(args.end_padding_s),
        )
        fire_times = sampled_fire_times(
            start_s=args.start_fire_s,
            end_s=end_fire_s,
            fps=args.fps,
            video_duration_s=args.video_duration_s,
        )
        stem = f"{order:02d}_{scenario.fire_type}_evolution"
        partial_path = output_root / f".{stem}.partial.mp4"
        final_path = output_root / f"{stem}.mp4"
        encoder = _open_ffmpeg(partial_path, fps=args.fps)
        renderer = None
        rendered_indices = []
        try:
            assert encoder.stdin is not None
            for frame_index, fire_time_s in enumerate(fire_times):
                outputs = suite.process(
                    rgb_clean,
                    depth_m,
                    obs=observation,
                    agent_state=agent_state,
                    robot_step=frame_index,
                    t_sim_s=float(fire_time_s),
                    diagnostics=False,
                )
                backend = str(outputs.get("fire_render_backend", "unknown"))
                device = str(outputs.get("fire_render_device", "unknown"))
                if backend != "torch" or not device.startswith("cuda"):
                    raise RuntimeError(
                        f"video render fell back to {backend}/{device}; CUDA is required"
                    )
                renderer = {"backend": backend, "device": device}
                rendered_indices.append(int(outputs["fire_render_frame_index"]))
                frame = compose_video_frame(
                    outputs["rgb_smoke"],
                    scenario=scenario,
                    plan=plan,
                    fire_time_s=float(fire_time_s),
                    frame_index=frame_index,
                    frame_count=len(fire_times),
                )
                encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
                if frame_index == 0 or (frame_index + 1) % args.progress_every == 0:
                    print(
                        f"[fire-video] {scenario.fire_type} "
                        f"frame {frame_index + 1}/{len(fire_times)} "
                        f"fire_t={fire_time_s:.1f}s",
                        flush=True,
                    )
            encoder.stdin.close()
            return_code = encoder.wait()
            if return_code != 0:
                raise RuntimeError(f"ffmpeg exited with return code {return_code}")
        except BaseException:
            if encoder.stdin is not None and not encoder.stdin.closed:
                encoder.stdin.close()
            encoder.wait()
            raise
        partial_path.replace(final_path)

        record: Dict[str, Any] = {
            "schema_version": 1,
            "created_at": datetime.now().astimezone().isoformat(),
            "artifact_kind": "simulated_fire_evolution_video",
            "scenario": asdict(scenario),
            "display_name": FIRE_TYPE_LABELS[scenario.fire_type],
            "intensity": plan.get("intensity"),
            "template_version": plan.get("template_version"),
            "sequence_times_s": sequence_times,
            "fire_time_range_s": [float(fire_times[0]), float(fire_times[-1])],
            "video_duration_s": float(len(fire_times) / args.fps),
            "fps": int(args.fps),
            "frame_count": int(len(fire_times)),
            "resolution": [VIDEO_WIDTH, VIDEO_HEIGHT],
            "codec": "H.264/yuv420p",
            "renderer": renderer,
            "camera_position": [float(value) for value in position],
            "camera_rotation_xyzw": [float(value) for value in rotation],
            "view_target_position": [float(value) for value in target],
            "selected_visible_source": source,
            "pose_search_metrics": search_metrics,
            "rendered_timeline_frame_range": [
                min(rendered_indices),
                max(rendered_indices),
            ],
            "video_file": final_path.name,
            "video_size_bytes": final_path.stat().st_size,
            "video_sha256": _sha256(final_path),
            "spread_disclosure": plan.get("paper_spread_disclosure"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        (output_root / f"{stem}.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[fire-video] complete: {final_path}", flush=True)
        return final_path
    finally:
        env.close()


def _gallery_source(
    gallery_root: Path, fire_type: str
) -> Tuple[Scenario, Mapping[str, Any], Path]:
    manifests = sorted((gallery_root / fire_type).glob("*/manifest.json"))
    if len(manifests) != 1:
        raise RuntimeError(
            f"expected one prior gallery manifest for {fire_type}, found {len(manifests)}"
        )
    manifest_path = manifests[0]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenario = Scenario(
        fire_type=str(manifest["fire_type"]),
        scene_id=str(manifest["scene_id"]),
        plan_id=str(manifest["plan_id"]),
    )
    if scenario.fire_type != fire_type:
        raise ValueError(f"fire type mismatch in {manifest_path}")
    return scenario, manifest, manifest_path.parent


def _camera_intrinsics(width: int, height: int, hfov_deg: float) -> SimpleNamespace:
    focal = (float(width) / 2.0) / np.tan(np.deg2rad(float(hfov_deg) / 2.0))
    return SimpleNamespace(
        cx=(float(width) - 1.0) / 2.0,
        cy=(float(height) - 1.0) / 2.0,
        fx=float(focal),
        fy=float(focal),
    )


def export_prior_gallery_scenario(
    args: argparse.Namespace, fire_type: str, order: int
) -> Path:
    """Re-render a prior paper-gallery camera without creating an EGL context."""

    from utils.fire_world.runtime import FireWorld
    from utils.fire_world.scene import FireClock, FireScene

    gallery_root = Path(args.source_gallery_dir).resolve()
    scenes_root = Path(args.scenes_root).resolve()
    fire_root = Path(args.fire_world_root).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    scenario, gallery_manifest, scenario_dir = _gallery_source(
        gallery_root, fire_type
    )
    plan = _load_plan(scenario, scenes_root)
    timeline = fire_root / scenario.scene_id / scenario.plan_id / "timeline.npz"
    if not timeline.exists():
        raise FileNotFoundError(f"missing prior-gallery timeline: {timeline}")

    views = list(gallery_manifest.get("views", ()))
    if not views:
        raise ValueError(f"gallery manifest has no camera view: {scenario_dir}")
    preferred_view_index = int(PREFERRED_VIEW_INDEX.get(fire_type, 0))
    matching_views = [
        item
        for item in views
        if int(item.get("view_index", -1)) == preferred_view_index
    ]
    if len(matching_views) != 1:
        raise ValueError(
            f"gallery has no unique preferred view {preferred_view_index} for {fire_type}"
        )
    view = matching_views[0]
    camera = view["camera"]
    sensor_dir = scenario_dir / "sensors" / "ep_0000" / "agent_0"
    arrays_path = sensor_dir / f"step_{preferred_view_index:05d}_arrays.npz"
    if not arrays_path.exists():
        raise FileNotFoundError(arrays_path)
    with np.load(arrays_path, allow_pickle=False) as arrays:
        rgb_clean = np.asarray(arrays["rgb"], dtype=np.uint8)
        depth_m = np.asarray(arrays["depth_clean"], dtype=np.float32)
    if depth_m.ndim == 3:
        depth_m = depth_m[..., 0]
    input_width = int(args.input_width)
    input_height = int(round(input_width * rgb_clean.shape[0] / rgb_clean.shape[1]))
    rgb_clean = cv2.resize(
        rgb_clean, (input_width, input_height), interpolation=cv2.INTER_AREA
    )
    depth_m = cv2.resize(
        depth_m, (input_width, input_height), interpolation=cv2.INTER_NEAREST
    )

    render_profile = gallery_manifest["render_profile"]
    hfov_deg = float(render_profile["hfov_deg"])
    camera_k = _camera_intrinsics(input_width, input_height, hfov_deg)
    recorded_position = np.asarray(camera["position"], dtype=np.float64)
    camera_position = recorded_position.copy()
    camera_position[1] += float(args.sensor_height_m)
    rotation_xyzw = np.asarray(camera["rotation"], dtype=np.float64)
    rotation_wxyz = rotation_xyzw[[3, 0, 1, 2]]
    agent_state = SimpleNamespace(
        position=camera_position,
        rotation=rotation_wxyz,
        sensor_states={},
    )

    fw = FireWorld.load(scenario.scene_id, scenario.plan_id, out_root=fire_root)
    fire_scene = FireScene(fw=fw, clock=FireClock(mode="step"))
    suite = _make_suite(
        scene=fire_scene,
        camera_k=camera_k,
        output_dir=output_root,
        seed=args.seed + 100 + order,
        max_depth_m=float(args.max_depth_m),
        hfov_deg=hfov_deg,
        n_steps=args.n_steps,
        render_scale=args.render_scale,
        device=args.device,
        procedural=True,
    )
    end_fire_s = min(float(fw.times[-1]), float(args.end_fire_s))
    fire_times = sampled_fire_times(
        start_s=args.start_fire_s,
        end_s=end_fire_s,
        fps=args.fps,
        video_duration_s=args.video_duration_s,
    )
    stem = f"{order:02d}_{scenario.fire_type}_evolution"
    partial_path = output_root / f".{stem}.partial.mp4"
    final_path = output_root / f"{stem}.mp4"
    encoder = _open_ffmpeg(partial_path, fps=args.fps)
    renderer = None
    rendered_indices = []
    try:
        assert encoder.stdin is not None
        for frame_index, fire_time_s in enumerate(fire_times):
            outputs = suite.process(
                rgb_clean,
                depth_m,
                agent_state=agent_state,
                robot_step=frame_index,
                t_sim_s=float(fire_time_s),
                diagnostics=False,
            )
            backend = str(outputs.get("fire_render_backend", "unknown"))
            device = str(outputs.get("fire_render_device", "unknown"))
            if backend != "torch" or not device.startswith("cuda"):
                raise RuntimeError(
                    f"video render fell back to {backend}/{device}; CUDA is required"
                )
            renderer = {"backend": backend, "device": device}
            rendered_indices.append(int(outputs["fire_render_frame_index"]))
            frame = compose_video_frame(
                outputs["rgb_smoke"],
                scenario=scenario,
                plan=plan,
                fire_time_s=float(fire_time_s),
                frame_index=frame_index,
                frame_count=len(fire_times),
            )
            encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
            if frame_index == 0 or (frame_index + 1) % args.progress_every == 0:
                print(
                    f"[fire-video] {scenario.fire_type} "
                    f"frame {frame_index + 1}/{len(fire_times)} "
                    f"fire_t={fire_time_s:.1f}s",
                    flush=True,
                )
        encoder.stdin.close()
        return_code = encoder.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg exited with return code {return_code}")
    except BaseException:
        if encoder.stdin is not None and not encoder.stdin.closed:
            encoder.stdin.close()
        encoder.wait()
        raise
    partial_path.replace(final_path)

    record: Dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "artifact_kind": "simulated_fire_evolution_video",
        "scenario": asdict(scenario),
        "display_name": FIRE_TYPE_LABELS[scenario.fire_type],
        "intensity": plan.get("intensity"),
        "template_version": plan.get("template_version"),
        "source_gallery_manifest": str(
            (scenario_dir / "manifest.json").relative_to(ROOT)
        ),
        "source_view_index": int(view.get("view_index", 0)),
        "source_categories": view.get("source_categories", []),
        "fire_time_range_s": [float(fire_times[0]), float(fire_times[-1])],
        "video_duration_s": float(len(fire_times) / args.fps),
        "fps": int(args.fps),
        "frame_count": int(len(fire_times)),
        "resolution": [VIDEO_WIDTH, VIDEO_HEIGHT],
        "render_input_resolution": [input_width, input_height],
        "codec": "H.264/yuv420p",
        "renderer": renderer,
        "recorded_agent_position": [float(value) for value in recorded_position],
        "camera_sensor_position": [float(value) for value in camera_position],
        "camera_rotation_xyzw": [float(value) for value in rotation_xyzw],
        "camera_aim": camera.get("aim"),
        "rendered_timeline_frame_range": [
            min(rendered_indices),
            max(rendered_indices),
        ],
        "video_file": final_path.name,
        "video_size_bytes": final_path.stat().st_size,
        "video_sha256": _sha256(final_path),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    (output_root / f"{stem}.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[fire-video] complete: {final_path}", flush=True)
    return final_path


def write_index(output_dir: Path) -> Path:
    manifests = []
    for path in sorted(output_dir.glob("[0-9][0-9]_*_evolution.json")):
        manifests.append(json.loads(path.read_text(encoding="utf-8")))
    if len(manifests) != 4:
        raise RuntimeError(f"expected four completed videos, found {len(manifests)}")
    index = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "title": "Evolution of Fire Scenarios",
        "artifact_kind": "simulated_fire_evolution_video_collection",
        "video_count": 4,
        "scenarios": manifests,
    }
    path = output_dir / "manifest.json"
    path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-config", default="multi_objectnav_hm3d.yaml")
    parser.add_argument("--scenes-root", default="scenes")
    parser.add_argument("--fire-world-root", default="outputs/fire_world_paper")
    parser.add_argument(
        "--source-gallery-dir",
        default="outputs/paper/fire_type_gallery_20260819",
    )
    parser.add_argument(
        "--output-dir", default="outputs/fire_evolution_videos_20260907"
    )
    parser.add_argument("--scenario-index", type=int, choices=range(1, 5))
    parser.add_argument(
        "--staged-plans",
        action="store_true",
        help="render the later staged publication plans through Habitat instead",
    )
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--video-duration-s", type=float, default=12.0)
    parser.add_argument("--start-fire-s", type=float, default=0.0)
    parser.add_argument("--end-fire-s", type=float, default=180.0)
    parser.add_argument("--end-padding-s", type=float, default=15.0)
    parser.add_argument("--n-steps", type=int, default=48)
    parser.add_argument("--render-scale", type=float, default=1.0)
    parser.add_argument("--preview-steps", type=int, default=10)
    parser.add_argument("--preview-scale", type=float, default=0.25)
    parser.add_argument("--progress-every", type=int, default=12)
    parser.add_argument("--input-width", type=int, default=640)
    parser.add_argument("--sensor-height-m", type=float, default=0.88)
    parser.add_argument("--max-depth-m", type=float, default=5.0)
    args = parser.parse_args(argv)
    if args.index_only:
        return args
    if args.scenario_index is None:
        parser.error("--scenario-index is required unless --index-only is used")
    if args.n_steps < 16:
        parser.error("--n-steps must be at least 16")
    if not 0.05 <= args.render_scale <= 1.0:
        parser.error("--render-scale must be in [0.05, 1.0]")
    if args.preview_steps < 2:
        parser.error("--preview-steps must be at least 2")
    if args.progress_every < 1:
        parser.error("--progress-every must be positive")
    if args.input_width < 320:
        parser.error("--input-width must be at least 320")
    sampled_fire_times(
        start_s=args.start_fire_s,
        end_s=args.end_fire_s,
        fps=args.fps,
        video_duration_s=args.video_duration_s,
    )
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    output_dir = Path(args.output_dir).resolve()
    if args.index_only:
        print(f"[fire-video] index: {write_index(output_dir)}")
        return
    order = int(args.scenario_index)
    if args.staged_plans:
        export_scenario(args, DEFAULT_SCENARIOS[order - 1], order)
    else:
        export_prior_gallery_scenario(
            args, DEFAULT_SCENARIOS[order - 1].fire_type, order
        )


if __name__ == "__main__":
    main()
