"""CLI for main.py / main_vec.py under Habitat-Lab 0.3.3.

The flag surface stayed almost identical to the Habitat 0.2.1 version so
users' existing shell scripts keep working; the migration is contained in
:func:`load_config` which now returns an ``omegaconf.DictConfig`` composed
by Hydra rather than the old YACS ``CfgNode``.

Three new groups were added in the 2026-07 migration:

* ``--num_humans`` and the humanoid data paths for the pedestrians spawned
  by :class:`envs.random_humanoid.RandomHumanoidWalker`.
* ``--robot_models_enabled`` / ``--robot_profiles`` for the visible robot
  URDF models loaded by :class:`envs.robot_models.RobotModelManager`.
* Explicit dataset / scene-dataset overrides so the same task_config can
  target an HM3D v2 installation or local demo assets.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import torch
from omegaconf import OmegaConf

from habitat.config.default import get_config as habitat_get_config
from habitat.config.read_write import read_write


PROJECT_ROOT = Path(__file__).resolve().parent


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-Agent-Semantic-Exploration")

    # ------------------------------------------------------------------
    # General
    # ------------------------------------------------------------------
    parser.add_argument("--seed", type=int, default=1,
                        help="random seed (default: 1)")
    parser.add_argument("-d", "--dump_location", type=str, default="./tmp",
                        help="where main.py writes logs / dumps. "
                             "output goes to <dump_location>/logs/<nav_mode>/"
                             " and <dump_location>/dump/<nav_mode>/")
    parser.add_argument("-v", "--visualize", type=int, default=0,
                        help="1: render observations + predicted semantic "
                             "map; opens an Open3D GUI in main.py")
    parser.add_argument("--print_images", type=int, default=0,
                        help="1: persist visualization frames to disk")
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=0,
        help=(
            "maximum dataset episodes evaluated by main.py; 0 keeps the "
            "current all-episodes behavior"
        ),
    )
    parser.add_argument(
        "--start_episode",
        type=int,
        default=1,
        help=(
            "one-based first dataset episode to evaluate; values above 1 "
            "require --resume_metrics_path"
        ),
    )
    parser.add_argument(
        "--resume_metrics_path",
        type=str,
        default=None,
        help=(
            "exact resume_state.json or legacy aggregate.json used to seed "
            "cumulative metrics when --start_episode is above 1"
        ),
    )

    # ------------------------------------------------------------------
    # Camera + scene config
    # ------------------------------------------------------------------
    parser.add_argument("-fw", "--frame_width", type=int, default=640)
    parser.add_argument("-fh", "--frame_height", type=int, default=480)
    parser.add_argument("--task_config", type=str,
                        default="multi_objectnav_hm3d.yaml",
                        help="path to config yaml under configs/. Passed to "
                             "habitat.config.default.get_config as a Hydra "
                             "config file.")
    parser.add_argument("--config", type=str, default=None,
                        help="Optional absolute/relative path to a Hydra "
                             "config file, overrides --task_config.")
    parser.add_argument("--hfov", type=float, default=79.0,
                        help="horizontal field of view in degrees")
    parser.add_argument("--dataset_path", type=str, default=None,
                        help="override habitat.dataset.data_path (e.g. "
                             "data/datasets/objectnav_hm3d_v2/{split}/{split}.json.gz)")
    parser.add_argument("--scenes_dir", type=str, default=None,
                        help="override habitat.dataset.scenes_dir")
    parser.add_argument("--scene_dataset", type=str, default=None,
                        help="override habitat.simulator.scene_dataset "
                             "(scene_dataset_config.json)")

    # ------------------------------------------------------------------
    # Multi-agent / parallel run
    # ------------------------------------------------------------------
    parser.add_argument("--num_local_steps", type=int, default=25,
                        help="steps between two global re-plans")
    parser.add_argument("-n", "--num_processes", type=int, default=1,
                        help="only honored by main_vec.py")
    parser.add_argument("--rank", type=int, default=0,
                        help="set automatically by main_vec.py per worker; "
                             "main.py keeps the default 0")
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="Habitat-sim GPU device id")
    parser.add_argument("--num_agents", type=int, default=2,
                        help="number of robot agents in the simulator")
    parser.add_argument("--self_exclusion_radius", type=float, default=0.45,
                        help="metres: discard depth points within this XZ "
                             "radius of the camera during mapping so the "
                             "agent never treats its own visible robot URDF "
                             "(or the floor right under itself when looking "
                             "down) as an obstacle. 0 disables the filter.")

    # Habitat 3 humanoid pedestrians
    parser.add_argument("--num_humans", type=int, default=None,
                        help="number of kinematic humanoid pedestrians to "
                             "spawn alongside the robots. If omitted, use "
                             "firenav.num_humans from the task config.")

    # Habitat 3 visible robot URDF models (Fetch / Spot / ...) rendered on
    # top of the classic ObjectNav navigation agents.
    parser.add_argument("--robot_models_enabled", type=int, default=0,
                        help="1: load Habitat3 articulated robot URDFs as "
                             "kinematic visual models synchronized to the "
                             "nav agents.")
    parser.add_argument("--robot_profiles", type=str, default=None,
                        help="Comma-separated robot profile names for the "
                             "visible URDFs: fetch, fetch_no_wheels, "
                             "fetch_suction, spot, stretch. Cycles through "
                             "the list if num_agents > len(profiles).")
    parser.add_argument("--robot_urdfs", type=str, default=None,
                        help="Optional comma-separated URDF path overrides; "
                             "kept parallel to --robot_profiles for asset "
                             "swapping without changing the robot class.")

    # ------------------------------------------------------------------
    # Mapping / perception
    # ------------------------------------------------------------------
    parser.add_argument("--map_resolution", type=int, default=5,
                        help="cm per occupancy grid cell")
    parser.add_argument("--map_size_cm", type=int, default=2400,
                        help="occupancy map side length (cm)")
    parser.add_argument("--map_height_cm", type=int, default=130,
                        help="top-down map slice height (cm)")
    parser.add_argument("--sem_threshold", type=float, default=0.85,
                        help="semantic detection confidence above which "
                             "the goal is considered found")
    # ------------------------------------------------------------------
    # Global planner
    # ------------------------------------------------------------------
    parser.add_argument("--nav_mode", type=str, default="gpt",
                        choices=["nearest", "co_ut", "fill", "random", "gpt"],
                        help="global frontier policy. nearest=closest, "
                             "co_ut=frontier size minus lambda times robot "
                             "distance, fill=highest frontier score, "
                             "random=reproducible random long-term map goal, "
                             "gpt=GPT-4o decision.")
    parser.add_argument(
        "--cost_utility_lambda",
        type=float,
        default=0.5,
        help=(
            "distance coefficient in co_ut: frontier_size - lambda * "
            "robot_distance (distance is measured in map cells)"
        ),
    )
    parser.add_argument(
        "--random_goal_min_distance_m",
        type=float,
        default=1.0,
        help=(
            "preferred minimum robot-to-goal distance for nav_mode=random; "
            "sampling falls back to any reachable free cell when needed"
        ),
    )
    parser.add_argument(
        "--local_planner",
        type=str,
        default="fmm",
        choices=["fmm", "astar", "rl", "pointnav"],
        help=(
            "local navigation baseline. fmm preserves the current "
            "navmesh-first/FMM-fallback implementation exactly; astar and rl "
            "select grid-planner backends; pointnav runs a pretrained "
            "Habitat PointNav policy through the frontier-goal adapter"
        ),
    )
    parser.add_argument(
        "--fmm_backend",
        type=str,
        default="auto",
        choices=["auto", "navmesh", "grid"],
        help=(
            "FMM execution backend. auto keeps navmesh-first execution for "
            "normal navigation but uses grid FMM for every fire-risk ablation, "
            "including risk_source=none, so none/oracle stay paired"
        ),
    )
    parser.add_argument(
        "--rl_local_checkpoint",
        type=str,
        default=None,
        help="metadata-bearing PPO checkpoint required by --local_planner=rl",
    )
    parser.add_argument(
        "--rl_local_device",
        type=str,
        default="cpu",
        help="PyTorch device for RL local-planner inference",
    )
    parser.add_argument(
        "--rl_local_deterministic",
        type=int,
        default=1,
        help="1 uses argmax actions for reproducible RL evaluation",
    )
    parser.add_argument(
        "--rl_local_crop_size",
        type=int,
        default=31,
        help="odd egocentric grid crop size encoded by the RL checkpoint",
    )
    parser.add_argument(
        "--rl_local_rollout_steps",
        type=int,
        default=5,
        help="learned grid moves rolled out to form one short-term goal",
    )
    parser.add_argument(
        "--pointnav_checkpoint",
        type=str,
        default="data/ddppo-models/gibson-2plus-resnet50.pth",
        help=(
            "Habitat pretrained PointNav weights (default: official "
            "Gibson 2+ depth ResNet50 DD-PPO model)"
        ),
    )
    parser.add_argument(
        "--pointnav_config",
        type=str,
        default=None,
        help=(
            "exact Habitat-Baselines training config; omitted for known "
            "official DD-PPO models, which use packaged ddppo_pointnav.yaml"
        ),
    )
    parser.add_argument(
        "--pointnav_observation_mode",
        type=str,
        default="auto",
        choices=["auto", "depth", "rgb", "rgbd", "blind"],
        help=(
            "checkpoint visual schema; auto recognizes Habitat official "
            "model filenames or uses an embedded checkpoint config"
        ),
    )
    parser.add_argument(
        "--pointnav_device",
        type=str,
        default="cpu",
        help="PyTorch device for pretrained PointNav inference",
    )
    parser.add_argument(
        "--pointnav_deterministic",
        type=int,
        default=0,
        help=(
            "0 samples actions as in Habitat's published DD-PPO evaluation; "
            "1 uses the modal action"
        ),
    )
    parser.add_argument(
        "--pointnav_goal_tolerance",
        type=float,
        default=0.05,
        help=(
            "metres: world-goal change above this value resets that robot's "
            "PointNav recurrent state"
        ),
    )
    parser.add_argument("--fill_mode", type=int, default=0,
                        help="1: when an agent revisits the same frontier, "
                             "mark its area as obstacle and re-detect")
    parser.add_argument("--gpt_type", type=int, default=2,
                        help="legacy compatibility option; select the VLM "
                             "with CONAV_VLM_MODEL (default: gpt-4o)")

    # ------------------------------------------------------------------
    # Fire-scene observation suite (voxel RGB + Thermal + noisy depth +
    # radar / lidar). The suite is constructed automatically when
    # --fire_world=1.
    # ------------------------------------------------------------------
    parser.add_argument("--fire_apply_to_obs", type=int, default=1)
    parser.add_argument("--smoke_density", type=float, default=0.6)
    parser.add_argument("--fire_dump_dir", type=str,
                        default="./outputs/fire_sensors")
    parser.add_argument(
        "--fire_save_every",
        type=int,
        default=1,
        help="save fire-sensor frames every N steps; 0 disables all frame writes",
    )
    parser.add_argument("--fire_save_npz", type=int, default=0)
    parser.add_argument("--fire_show_window", type=int, default=0)
    parser.add_argument(
        "--fire_render_static_person_thermal",
        type=int,
        default=0,
        help=(
            "1: include the fixed PersonNav humanoid in thermal fire-sensor "
            "outputs. The existing depth-silhouette gate rejects off-screen "
            "or occluded targets. Disabled by default so standard PersonNav "
            "runs retain their current RGB-only target perception."
        ),
    )
    parser.add_argument("--lidar_360", type=int, default=0)
    parser.add_argument("--lidar_resolution", type=int, default=320)

    # Smoke-scene perception switches
    parser.add_argument("--depth_use_clean", type=int, default=-1,
                        help="Which depth is written back into observations "
                             "FOR MAPPING. -1 (default) = auto: use clean "
                             "depth whenever a FireWorld scene is active, "
                             "because the smoke-degraded depth clips distant "
                             "walls/floors to the smoke layer (Jin "
                             "visibility) and the mapper would then bake the "
                             "whole flame region as an obstacle wall. Set 1 "
                             "to force clean depth, 0 to force the "
                             "smoke-degraded depth (only if you WANT smoke to "
                             "occlude the map). NOTE: this flag no longer "
                             "affects the RGB/thermal fire render or the "
                             "dashboard — those always ray-march against the "
                             "pristine geometric depth, so flame/smoke look "
                             "identical for 0 and 1.")
    parser.add_argument("--use_thermal_perception", type=int, default=1)

    # FireWorld runtime
    parser.add_argument("--fire_world", type=int, default=0)
    parser.add_argument(
        "--fire_world_plan_id",
        type=str,
        default=None,
        help=(
            "explicit semantic plan ID; omit it (or pass 'auto') to select "
            "a runnable plan for each episode scene"
        ),
    )
    parser.add_argument(
        "--fire_world_intensity",
        type=str,
        default="medium",
        choices=["light", "medium", "severe"],
        help="intensity used by automatic FireWorld plan selection",
    )
    parser.add_argument(
        "--fire_world_fire_type",
        type=str,
        default="auto",
        choices=[
            "auto",
            "multi_origin",
            "kitchen_grease_fire",
            "bedroom_textile",
            "living_room_electric",
        ],
        help=(
            "fire type used by automatic plan selection; auto uses a stable "
            "multi-origin-first priority"
        ),
    )
    parser.add_argument("--fire_world_scenes_root", type=str, default="scenes")
    parser.add_argument("--fire_world_out_root", type=str,
                        default="outputs/fire_world")
    from utils.fire_world.backend import BACKEND_TAGS, DEFAULT_CATALOG_ROOTS, uses_backend_catalog
    parser.add_argument("--fire_sim_backend", choices=list(BACKEND_TAGS), default="fireworld",
                        help="Physics used to bake the active --fire_world 1 timeline.")
    parser.add_argument("--fire_backend_root", help="Backend-tagged scene/plan timeline catalog; "
                        f"defaults: {DEFAULT_CATALOG_ROOTS}. Unset for historical FireWorld plans.")
    parser.add_argument("--fire_backend_scene", help="Optional single HM3D scene in the backend catalog.")
    parser.add_argument("--fire_clock_mode", type=str, default="wallclock",
                        choices=["wallclock", "step"])
    parser.add_argument("--fire_speedup", type=float, default=1.0)
    parser.add_argument("--fire_steps_per_unit", type=int, default=5)
    parser.add_argument("--fire_seconds_per_unit", type=float, default=2.0)
    parser.add_argument("--fire_world_smoke_k_ext", type=float, default=4.0)
    parser.add_argument("--fire_world_n_steps", type=int, default=24)
    parser.add_argument("--fire_world_render_scale", type=float, default=0.5)
    parser.add_argument("--fire_fast", type=int, default=1,
                        help="1 (default): navigation-speed fire rendering "
                             "- disables the procedural flame flicker/wisp "
                             "noise and lowers ray-march steps + render "
                             "scale for a ~5-15x speedup. Set 0 for the "
                             "pretty teleop-demo look (much slower).")
    parser.add_argument("--fire_flame_noise", type=float, default=None,
                        help="Override flame procedural-noise strength "
                             "[0..1.5]. None = decided by --fire_fast "
                             "(0 when fast, 0.75 otherwise).")
    parser.add_argument(
        "--fire_render_backend",
        type=str,
        default="auto",
        choices=["auto", "numpy", "torch"],
        help="FireWorld voxel renderer: auto uses Torch on CUDA when "
             "available and otherwise falls back to NumPy.",
    )
    parser.add_argument(
        "--fire_render_device",
        type=str,
        default="auto",
        help="Torch FireWorld render device (auto, cpu, cuda, cuda:N). "
             "Independent from Habitat-Sim --gpu_id.",
    )
    parser.add_argument(
        "--fire_render_dtype",
        type=str,
        default="float16",
        choices=["float16", "float32"],
        help="FireWorld device-volume dtype; CPU Torch rendering always "
             "uses float32 because 3D grid sampling does not support "
             "float16 on CPU.",
    )
    parser.add_argument(
        "--fire_render_max_sample_points",
        type=int,
        default=2_000_000,
        help="Maximum ray sample points per Torch render tile; lower this "
             "to reduce peak GPU memory.",
    )

    # ------------------------------------------------------------------
    # Dynamic risk assessment.  Thresholds below define a normalized
    # simulator hazard index for navigation experiments; they are not a
    # physiological survival model.  ``risk_enabled=0`` is intentionally the
    # default so existing ObjectNav runs keep their original behavior.
    # ------------------------------------------------------------------
    parser.add_argument("--risk_enabled", type=int, default=0,
                        help="1: enable dynamic fire/smoke/temperature risk "
                             "assessment and hazard-aware planning")
    parser.add_argument("--risk_source", type=str, default="sensed",
                        choices=["none", "oracle", "sensed"],
                        help="planner risk source. sensed is the benchmark "
                             "setting; oracle is a privileged upper bound")
    parser.add_argument("--risk_weight_temperature", type=float, default=0.60)
    parser.add_argument("--risk_weight_smoke", type=float, default=0.40)
    parser.add_argument("--risk_temperature_ambient_c", type=float,
                        default=25.0,
                        help="ambient temperature retained in physical "
                             "sensor/evaluator outputs (deg C)")
    parser.add_argument("--risk_temperature_reference_c", type=float,
                        default=35.0,
                        help="temperature at which normalized heat risk "
                             "starts to rise (deg C)")
    parser.add_argument("--risk_temperature_hazard_c", type=float,
                        default=150.0,
                        help="temperature mapped to normalized heat risk 1 "
                             "(deg C; benchmark calibration, not a medical "
                             "survival threshold)")
    parser.add_argument("--risk_temperature_hard_c", type=float,
                        default=250.0,
                        help="temperature threshold used only when "
                             "--risk_temperature_hard_enabled=1 (deg C)")
    parser.add_argument("--risk_temperature_hard_enabled", type=int,
                        default=0, choices=[0, 1],
                        help="opt-in legacy temperature hard blocking; the "
                             "default keeps heat as continuous soft risk")
    parser.add_argument("--risk_flame_hard_threshold", type=float,
                        default=0.80,
                        help="high-intensity flame core threshold")
    parser.add_argument("--risk_flame_safety_distance_m", type=float,
                        default=0.0,
                        help="optional hard-core dilation around flame cells "
                             "(m); 0 keeps only the flame core hard")
    parser.add_argument("--risk_danger_threshold", type=float, default=0.55)
    parser.add_argument("--risk_critical_threshold", type=float, default=0.80)
    parser.add_argument(
        "--risk_early_stop_enabled",
        type=int,
        default=1,
        choices=[0, 1],
        help=(
            "1 ends a fire-risk episode as a team failure immediately after "
            "any agent's GT post-action composite risk reaches the early-stop "
            "threshold"
        ),
    )
    parser.add_argument(
        "--risk_early_stop_threshold",
        type=float,
        default=None,
        help=(
            "normalized GT risk threshold in [0,1] for safety early-stop; "
            "the default inherits --risk_critical_threshold"
        ),
    )
    parser.add_argument("--risk_decay_tau_s", type=float, default=20.0,
                        help="time constant for stale sensed hazard evidence")
    parser.add_argument("--risk_confidence_decay_tau_s", type=float,
                        default=30.0)
    parser.add_argument("--risk_unknown_risk_prior", type=float, default=0.25,
                        help="planner cost assigned to unobserved cells")
    parser.add_argument("--risk_uncertainty_weight", type=float, default=0.25)
    parser.add_argument("--risk_sensor_stride", type=int, default=4,
                        help="pixel stride for sensed risk back-projection")
    parser.add_argument("--risk_floor_min_offset_m", type=float, default=0.0)
    parser.add_argument("--risk_floor_max_offset_m", type=float, default=1.50)
    parser.add_argument("--risk_smoke_source", type=str,
                        default="appearance_depth",
                        choices=["appearance_depth", "privileged_transmittance"],
                        help="smoke evidence source; transmittance is an "
                             "explicit privileged ablation")
    parser.add_argument("--risk_geometry_depth_source", type=str,
                        default="clean",
                        choices=["clean", "smoke"],
                        help="depth used to place thermal/smoke evidence: "
                             "clean is the smoke-robust radar/depth geometry "
                             "surrogate used by main; smoke is the degraded "
                             "vision-depth ablation")
    parser.add_argument("--risk_alpha", type=float, default=1.0,
                        help="hazard strength in FMM speed=1/(1+alpha*risk)")
    parser.add_argument(
        "--risk_hard_constraints_enabled",
        type=int,
        choices=(0, 1),
        default=0,
        help=(
            "1 filters hard-blocked global candidates and supplies the "
            "hard hazard mask to FMM/A*; 0 preserves soft-risk-only behavior"
        ),
    )
    parser.add_argument(
        "--risk_frontier_weight",
        type=float,
        default=0.5,
        help=(
            "legacy compatibility parameter retained in risk metadata; "
            "value-first global assignment now uses "
            "--risk_frontier_value_tolerance instead"
        ),
    )
    parser.add_argument(
        "--risk_frontier_value_tolerance",
        type=float,
        default=0.10,
        help=(
            "relative base-utility regret allowed before classical global "
            "planners prefer the lower-risk frontier; 0 uses risk only for "
            "exact base-utility ties"
        ),
    )
    parser.add_argument("--risk_hard_frontier_threshold", type=float,
                        default=0.80)
    parser.add_argument("--risk_dump_dir", type=str,
                        default="./outputs/risk_assessment")
    parser.add_argument("--risk_save_every", type=int, default=10,
                        help="save one risk-map snapshot every N navigation "
                             "steps; 0 disables step images")
    parser.add_argument(
        "--risk_save_traces",
        type=int,
        choices=(0, 1),
        default=1,
        help=(
            "1 persists per-step risk/action JSONL and action_list.json; "
            "0 keeps only final risk summaries"
        ),
    )
    parser.add_argument(
        "--save_intermediate_results",
        type=int,
        choices=(0, 1),
        default=1,
        help=(
            "write per-step/per-episode diagnostic artifacts; 0 suppresses "
            "them and intermediate metric rows while keeping lightweight "
            "resume checkpoints"
        ),
    )
    parser.add_argument(
        "--save_resume_checkpoints",
        type=int,
        choices=(0, 1),
        default=1,
        help=(
            "atomically save aggregate metric state after each completed "
            "episode so interrupted evaluations can resume"
        ),
    )
    parser.add_argument(
        "--save_episode_metrics",
        type=int,
        choices=(0, 1),
        default=0,
        help=(
            "append one compact exact JSON record per completed episode; "
            "intended for paired diagnostics without images/action traces"
        ),
    )
    parser.add_argument("--risk_max_floor_deviation_m", type=float,
                        default=0.75,
                        help="fail fast if any robot leaves the current-floor "
                             "risk-map band; multi-floor risk maps are not "
                             "silently collapsed")
    parser.add_argument("--risk_run_id", type=str, default="default",
                        help="subdirectory used to isolate risk artifacts")
    parser.add_argument("--risk_rank", type=int, default=0,
                        help="artifact rank id for parallel launchers")

    args = parser.parse_args()
    if (args.fire_sim_backend != "fireworld" or args.fire_backend_root) and not args.fire_world:
        parser.error("--fire_sim_backend/--fire_backend_root require --fire_world 1 for playback")
    if args.fire_backend_scene and not uses_backend_catalog(args):
        parser.error("--fire_backend_scene requires a backend catalog")
    args.cuda = torch.cuda.is_available()

    # ``args.turn_angle`` was populated from the YACS config in the H2
    # code path. Migration keeps it as a Python attribute so downstream
    # planners (VLM_Agent, ffm_act, ShortestPathFollowerCompat) don't
    # need to reach into the DictConfig.  Populated by :func:`load_config`.
    args.turn_angle = 30

    return args


# ---------------------------------------------------------------------------
# Hydra config loading
# ---------------------------------------------------------------------------
def load_config(args: argparse.Namespace):
    """Compose the Habitat 3.3 Hydra config and apply CLI overrides.

    * Reads ``configs/<task_config>`` (or ``--config`` if given).
    * Injects ``habitat.simulator.habitat_sim_v0.gpu_device_id`` from
      ``args.gpu_id``.
    * Replicates the first agent template into ``args.num_agents``
      entries under ``habitat.simulator.agents`` and rewrites
      ``agents_order`` to match. The default agent stays ``main_agent``.
    * Adds a ``firenav`` DictConfig group holding humanoid and robot-model
      knobs so envs/random_humanoid.py + envs/robot_models.py can pull
      everything from a single object.
    """
    pointnav_spec = None
    if str(getattr(args, "local_planner", "fmm")).lower() == "pointnav":
        from utils.local_planners.pointnav import load_pointnav_runtime_spec

        pointnav_spec = load_pointnav_runtime_spec(
            getattr(args, "pointnav_checkpoint", None),
            getattr(args, "pointnav_config", None),
            getattr(args, "pointnav_observation_mode", "auto"),
        )

    overrides: List[str] = [
        f"habitat.simulator.habitat_sim_v0.gpu_device_id={args.gpu_id}",
    ]
    if args.dataset_path is not None:
        overrides.append(
            f"habitat.dataset.data_path={_project_path(args.dataset_path)}"
        )
    if args.scenes_dir is not None:
        overrides.append(
            f"habitat.dataset.scenes_dir={_project_path(args.scenes_dir)}"
        )
    if args.scene_dataset is not None:
        overrides.append(
            f"habitat.simulator.scene_dataset={_project_path(args.scene_dataset)}"
        )

    config_path = args.config
    if config_path is None:
        config_path = str(PROJECT_ROOT / "configs" / args.task_config)
    config_path = str(Path(config_path).expanduser())

    config = habitat_get_config(config_path, overrides=overrides)

    with read_write(config):
        config.habitat.seed = args.seed
        _apply_camera_geometry(config, args)
        _set_num_robot_agents(config, args.num_agents)
        if pointnav_spec is not None:
            from utils.local_planners.pointnav import (
                apply_pointnav_simulator_schema,
            )

            apply_pointnav_simulator_schema(config, args, pointnav_spec)

        _apply_firenav_overrides(config, args)
        _resolve_firenav_paths(config)
        _resolve_dataset_paths(config)

    # Propagate turn angle back to the CLI namespace so the planners can
    # read it without touching DictConfig again.
    args.turn_angle = float(config.habitat.simulator.turn_angle)
    return config


def voxel_smoke_kwargs(args) -> dict:
    """Return kwargs for utils.fire_sensors.config.VoxelSmokeConfig that
    honour --fire_fast / --fire_flame_noise.

    Fast mode (default) trades the procedural flame flicker/wisp noise
    and high ray-march resolution for a large speedup — the noise is
    pure eye-candy that does nothing for navigation. Pretty mode
    (``--fire_fast 0``) restores the teleop-demo defaults.
    """
    fast = bool(int(getattr(args, "fire_fast", 1)))

    if fast:
        n_steps = min(int(args.fire_world_n_steps), 10)
        render_scale = min(float(args.fire_world_render_scale), 0.35)
        default_noise = 0.0
    else:
        n_steps = int(args.fire_world_n_steps)
        render_scale = float(args.fire_world_render_scale)
        default_noise = 0.75

    noise = getattr(args, "fire_flame_noise", None)
    noise = default_noise if noise is None else float(noise)
    # When noise is off, kill all three noise terms; when on, use the
    # canonical teleop ratios (edge_break/color_jitter/smoke scale with it).
    if noise <= 0.0:
        flame_noise = edge_break = color_jitter = smoke_noise = 0.0
    else:
        flame_noise = noise
        edge_break = 1.05 * (noise / 0.75)
        color_jitter = 0.32 * (noise / 0.75)
        smoke_noise = 0.24 * (noise / 0.75)

    return {
        "n_steps": n_steps,
        "smoke_k_ext": float(args.fire_world_smoke_k_ext),
        "render_scale": render_scale,
        "render_backend": str(
            getattr(args, "fire_render_backend", "auto")
        ),
        "render_device": str(
            getattr(args, "fire_render_device", "auto")
        ),
        "render_dtype": str(
            getattr(args, "fire_render_dtype", "float16")
        ),
        "max_sample_points": max(
            1,
            int(getattr(args, "fire_render_max_sample_points", 2_000_000)),
        ),
        "thermal_color_blend": 0.85,
        "flame_noise_strength": flame_noise,
        "flame_edge_break": edge_break,
        "flame_color_jitter": color_jitter,
        "smoke_noise_strength": smoke_noise,
    }


def humanoid_kwargs(config, seed: int) -> dict:
    """Bundle up kwargs for :class:`envs.random_humanoid.RandomHumanoidWalker`."""
    return {
        "num_humans": int(config.firenav.num_humans),
        "urdf_path": (
            config.firenav.human_urdfs
            if "human_urdfs" in config.firenav
            else config.firenav.human_urdf
        ),
        "motion_data_path": (
            config.firenav.human_motion_data_paths
            if "human_motion_data_paths" in config.firenav
            else config.firenav.human_motion_data
        ),
        "seed": seed,
        "walk_speed": float(config.firenav.human_walk_speed),
        "turn_speed": float(config.firenav.human_turn_speed),
        "goal_radius": float(config.firenav.human_goal_radius),
        "target_radius": float(config.firenav.human_target_radius),
        "min_spawn_distance": float(config.firenav.min_spawn_distance),
        "motion_dt": float(config.firenav.human_motion_dt),
        "use_controller_root_motion": bool(
            config.firenav.human_use_controller_root_motion
        ),
    }


def robot_model_kwargs(config, num_agents: int) -> dict:
    """Bundle up kwargs for :class:`envs.robot_models.RobotModelManager`."""
    robot_model_urdfs = (
        config.firenav.robot_model_urdfs
        if "robot_model_urdfs" in config.firenav
        and len(config.firenav.robot_model_urdfs) > 0
        else None
    )
    return {
        "num_robots": num_agents,
        "profiles": (
            config.firenav.robot_model_profiles
            if "robot_model_profiles" in config.firenav
            else "fetch"
        ),
        "urdf_paths": robot_model_urdfs,
        "enabled": bool(config.firenav.get("robot_models_enabled", False)),
    }


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------
def _apply_camera_geometry(config, args: argparse.Namespace) -> None:
    sim_cfg = config.habitat.simulator
    hfov = int(round(float(args.hfov)))  # H3.3 typing: hfov is int
    for agent_cfg in sim_cfg.agents.values():
        for sensor_cfg in agent_cfg.sim_sensors.values():
            if hasattr(sensor_cfg, "width"):
                sensor_cfg.width = int(args.frame_width)
            if hasattr(sensor_cfg, "height"):
                sensor_cfg.height = int(args.frame_height)
            if hasattr(sensor_cfg, "hfov"):
                sensor_cfg.hfov = hfov


def _set_num_robot_agents(config, num_robots: int) -> None:
    if num_robots <= 0:
        raise ValueError("num_agents must be positive.")

    sim_cfg = config.habitat.simulator
    template_name = sim_cfg.agents_order[0]
    template = OmegaConf.to_container(sim_cfg.agents[template_name], resolve=True)

    sim_cfg.agents.clear()
    sim_cfg.agents_order.clear()
    for idx in range(num_robots):
        name = "main_agent" if idx == 0 else f"agent_{idx}"
        sim_cfg.agents[name] = OmegaConf.create(template)
        sim_cfg.agents_order.append(name)
    sim_cfg.default_agent_id = 0


def _apply_firenav_overrides(config, args: argparse.Namespace) -> None:
    """CLI values win over firenav.* defaults from the yaml."""
    firenav = config.firenav
    firenav.num_robots = int(args.num_agents)
    if args.num_humans is not None:
        firenav.num_humans = int(args.num_humans)

    if args.robot_models_enabled:
        firenav.robot_models_enabled = bool(args.robot_models_enabled)
    if args.robot_profiles is not None:
        firenav.robot_model_profiles = _csv_items(args.robot_profiles)
    if args.robot_urdfs is not None:
        firenav.robot_model_urdfs = _csv_items(args.robot_urdfs)


def _resolve_firenav_paths(config) -> None:
    firenav = config.firenav
    if "human_urdfs" in firenav:
        firenav.human_urdfs = _project_paths(firenav.human_urdfs)
    elif "human_urdf" in firenav:
        firenav.human_urdf = _project_path(firenav.human_urdf)

    if "human_motion_data_paths" in firenav:
        firenav.human_motion_data_paths = _project_paths(
            firenav.human_motion_data_paths
        )
    elif "human_motion_data" in firenav:
        firenav.human_motion_data = _project_path(firenav.human_motion_data)

    if (
        "robot_model_urdfs" in firenav
        and len(firenav.robot_model_urdfs) > 0
    ):
        firenav.robot_model_urdfs = _project_paths(firenav.robot_model_urdfs)


def _resolve_dataset_paths(config) -> None:
    config.habitat.dataset.data_path = _project_path(
        config.habitat.dataset.data_path
    )
    config.habitat.dataset.scenes_dir = _project_path(
        config.habitat.dataset.scenes_dir
    )
    if "scene_dataset" in config.habitat.simulator:
        config.habitat.simulator.scene_dataset = _project_path(
            config.habitat.simulator.scene_dataset
        )


def _project_path(path_value) -> str:
    path = Path(str(path_value))
    if path.is_absolute():
        return str(path)
    return str((PROJECT_ROOT / path).resolve())


def _project_paths(value):
    if isinstance(value, str):
        return _project_path(value)
    return [_project_path(str(item)) for item in value]


def _csv_items(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]
