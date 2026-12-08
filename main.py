from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional
import os
import logging
import time
import threading
from multiprocessing import Queue

import torch
import numpy as np

# Habitat-Lab 0.3.3
import habitat
from habitat import Env

# FireNav modules
from utils.shortest_path_follower import ShortestPathFollowerCompat
from utils.explored_map_utils import Global_Map_Proc
from utils.global_planners import (
    AgentFrontierMap,
    GlobalPlannerContext,
    RiskPlanningContext,
    conservative_team_risk_context,
    create_global_planner,
    merge_agent_frontier_maps,
)
from utils.evaluation_resume import (
    advance_episode_iterator,
    episode_identity,
    load_metric_resume,
    restore_keyed_episode_iterator,
    write_metric_resume,
)
from utils.episode_metrics import (
    append_episode_metric,
    prepare_episode_metrics,
)

from agents.vlm_agents import VLM_Agent
import utils.visualization as vu
from arguments import get_args, load_config, humanoid_kwargs, robot_model_kwargs
from envs import RandomHumanoidWalker, RobotModelManager
from utils.fire_sensors import FireSensorSuite, FireSensorConfig, FireSensorViewer
from utils.person_objectnav import (
    objectnav_goal_debug_info,
    person_goal_positions,
    refresh_simulator_observations,
)
from utils.multi_agent_start import apply_episode_agent_starts
from utils.multi_agent_start import (
    episode_agent_goal_positions,
    episode_target_agent_ids,
)
from utils.local_planners import world_to_frontier_grid
from utils.risk.metrics import flatten_benchmark_metrics

import open3d as o3d
import open3d.visualization.gui as gui

from utils.vis_gui import ReconstructionWindow

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.functional")


def transform_rgb_bgr(image):
    return image[:, :, [2, 1, 0]]


def _dataset_content_scene_ids(config) -> Optional[set]:
    """Return explicit shard ids when the active dataset is sharded."""

    dataset = config.habitat.dataset
    split = str(getattr(dataset, "split", "val"))
    data_path = Path(str(dataset.data_path).format(split=split))
    content_dir = data_path.parent / "content"
    if not content_dir.is_dir():
        return None
    return {
        path.name.removesuffix(".json.gz")
        for path in content_dir.glob("*.json.gz")
    }


def _flatten_risk_metrics(summary: Dict) -> Dict[str, float]:
    """Expose the v4 risk metrics intended for benchmark aggregation."""
    return flatten_benchmark_metrics(summary)


def _find_scene_for_fire_plan(args):
    """Return the scene short-id that owns args.fire_world_plan_id.

    We look under ``scenes/<scene>/plans/<plan_id>.json`` — that's the
    layout the fire propagator writes. The scene short-id is used by
    the habitat dataset (``content_scenes: [<scene>]``) to restrict
    the episode iterator to matching scenes.
    """
    from utils.fire_world.plan_selection import find_scene_for_plan

    plan_id = getattr(args, "fire_world_plan_id", None)
    if not plan_id:
        return None
    return find_scene_for_plan(
        plan_id,
        scenes_root=getattr(args, "fire_world_scenes_root", "scenes"),
    )


def main(args, send_queue, receive_queue):
    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    save_intermediate_results = bool(int(getattr(
        args, "save_intermediate_results", 1
    )))
    save_resume_checkpoints = bool(int(getattr(
        args, "save_resume_checkpoints", 1
    )))
    log_dir = "{}/logs/{}/".format(args.dump_location, args.nav_mode)
    dump_dir = "{}/dump/{}/".format(args.dump_location, args.nav_mode)
    if save_intermediate_results:
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(dump_dir, exist_ok=True)
        logging.basicConfig(filename=log_dir + "output.log", level=logging.INFO)
        print("Dumping at {}".format(log_dir))
        logging.info(args)
    else:
        checkpoint_status = "enabled" if save_resume_checkpoints else "disabled"
        print(
            "[output] intermediate results disabled; final stdout only; "
            f"resume checkpoints {checkpoint_status}"
        )

    agg_metrics: Dict = defaultdict(float)

    # ------------------------------------------------------------------
    # Config (Hydra / DictConfig, Habitat-Lab 0.3.3)
    # ------------------------------------------------------------------
    config = load_config(args)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from utils.risk.config import RiskConfig
    from utils.local_planners import (
        resolve_fmm_backend,
        validate_local_planner_config,
    )

    risk_config = RiskConfig.from_namespace(args)
    local_risk_awareness = validate_local_planner_config(args)
    if risk_config.enabled and not int(getattr(args, "fire_world", 0)):
        raise ValueError(
            "--risk_enabled=1 requires --fire_world=1 and a runnable "
            "FireWorld plan/timeline"
        )
    if risk_config.enabled:
        print(
            "[risk] enabled "
            f"planner_source={risk_config.effective_source} "
            f"clock={args.fire_clock_mode} "
            f"weights=(T={risk_config.weights.temperature:.2f}, "
            f"S={risk_config.weights.smoke:.2f})"
        )
        if str(args.fire_clock_mode) != "step":
            print(
                "[risk] wallclock mode is a latency stress test; use "
                "--fire_clock_mode step for reproducible benchmark tables"
            )
    local_planner_message = (
        "[local_planner] "
        f"name={args.local_planner} risk_aware={local_risk_awareness}"
    )
    if str(args.local_planner).lower() == "fmm":
        local_planner_message += (
            f" fmm_backend={resolve_fmm_backend(args)}"
        )
    print(local_planner_message)

    # Optional 360° LIDAR — installs 4 yaw-rotated depth sensors on every
    # navigation agent so utils.fire_sensors can stitch a 360° cloud.
    if int(getattr(args, "lidar_360", 0)) and int(getattr(args, "fire_world", 0)):
        from utils.fire_sensors.lidar_360 import (
            install_lidar_depth_sensors,
            LIDAR_DEPTH_UUIDS,
        )
        with habitat.config.read_write(config):
            install_lidar_depth_sensors(
                config,
                resolution=int(args.lidar_resolution),
                num_agents=args.num_agents,
            )
        print(f"[lidar_360] installed sensors: {LIDAR_DEPTH_UUIDS}")

    # FireWorld can only play scenes with a baked timeline. Explicit mode
    # keeps the historical one-plan/one-scene behavior. Auto mode discovers
    # every scene that has a runnable plan matching the requested defaults and
    # filters Habitat before Env creation, so a long run cannot fail midway on
    # a scene whose timeline is missing.
    if int(getattr(args, "fire_world", 0)):
        from utils.fire_world.plan_selection import (
            discover_runnable_fire_scenes,
            is_auto_plan_id,
            select_fire_plan,
        )

        from utils.fire_world.backend import backend_catalog, uses_backend_catalog
        if uses_backend_catalog(args):
            ready = set(backend_catalog(args))
            dataset_ids = _dataset_content_scene_ids(config)
            if dataset_ids is not None:
                ready.intersection_update(dataset_ids)
            if not ready:
                raise FileNotFoundError("No scene with the requested backend in this episode dataset.")
            with habitat.config.read_write(config):
                config.habitat.dataset.content_scenes = sorted(ready)
            print(f"[{args.fire_sim_backend}] restricting dataset to baked scenes {sorted(ready)}")
        elif is_auto_plan_id(getattr(args, "fire_world_plan_id", None)):
            _fire_selections = discover_runnable_fire_scenes(
                intensity=args.fire_world_intensity,
                fire_type=args.fire_world_fire_type,
                scenes_root=args.fire_world_scenes_root,
                out_root=args.fire_world_out_root,
            )
            if not _fire_selections:
                raise FileNotFoundError(
                    "No runnable FireWorld scenes match "
                    f"fire_type={args.fire_world_fire_type}, "
                    f"intensity={args.fire_world_intensity}. Generate the "
                    "matching timeline.npz assets before navigation."
                )
            _fire_scene_ids = sorted(_fire_selections)
            _dataset_scene_ids = _dataset_content_scene_ids(config)
            if _dataset_scene_ids is not None:
                _fire_scene_ids = sorted(
                    set(_fire_scene_ids) & _dataset_scene_ids
                )
                if not _fire_scene_ids:
                    raise FileNotFoundError(
                        "No runnable FireWorld scene is present in the "
                        "active dataset content directory"
                    )
            with habitat.config.read_write(config):
                config.habitat.dataset.content_scenes = _fire_scene_ids
            print(
                "[fire_world] automatic plan selection "
                f"fire_type={args.fire_world_fire_type} "
                f"intensity={args.fire_world_intensity} "
                f"ready_scenes={len(_fire_scene_ids)}"
            )
            for _scene_id in _fire_scene_ids[:5]:
                print(
                    "[fire_world] ready "
                    f"scene={_scene_id} "
                    f"plan={_fire_selections[_scene_id].plan_id}"
                )
            if len(_fire_scene_ids) > 5:
                print(
                    "[fire_world] "
                    f"{len(_fire_scene_ids) - 5} additional ready scenes"
                )
        else:
            _target_scene = _find_scene_for_fire_plan(args)
            if _target_scene is None:
                raise FileNotFoundError(
                    "Explicit FireWorld plan was not found under "
                    f"{args.fire_world_scenes_root}: "
                    f"{args.fire_world_plan_id}"
                )
            # Fail before the expensive Habitat environment is created if the
            # matching timeline is absent or the plan metadata is malformed.
            select_fire_plan(
                _target_scene,
                plan_id=args.fire_world_plan_id,
                scenes_root=args.fire_world_scenes_root,
                out_root=args.fire_world_out_root,
            )
            with habitat.config.read_write(config):
                config.habitat.dataset.content_scenes = [_target_scene]
            print(f"[fire_world] restricting dataset to scene {_target_scene}")

    # ------------------------------------------------------------------
    # Environment + agents (robot navigation policies)
    # ------------------------------------------------------------------
    env = Env(config=config)
    available_episodes = int(env.number_of_episodes)
    episode_limit = int(getattr(args, "max_episodes", 0))
    if episode_limit < 0:
        raise ValueError("--max_episodes must be non-negative")
    num_episodes = (
        min(available_episodes, episode_limit)
        if episode_limit > 0
        else available_episodes
    )
    assert num_episodes > 0, "num_episodes should be greater than 0"
    start_episode = int(getattr(args, "start_episode", 1))
    if start_episode < 1 or start_episode > num_episodes:
        raise ValueError(
            "--start_episode must be between 1 and the planned episode count"
        )
    completed_before = start_episode - 1
    metric_precision = "exact"
    metric_contract = (
        "fireworld-risk-v4" if risk_config.enabled else "habitat-native"
    )
    if int(getattr(args, "fire_world", 0)) and uses_backend_catalog(args):
        metric_contract += ":" + args.fire_sim_backend + "-baked"
    resume_state = None
    if completed_before:
        resume_path = getattr(args, "resume_metrics_path", None)
        if not resume_path:
            raise ValueError(
                "--start_episode above 1 requires --resume_metrics_path"
            )
        resume_state = load_metric_resume(resume_path)
        if resume_state.episodes_completed != completed_before:
            raise ValueError(
                "resume metrics completed count does not match "
                "--start_episode"
            )
        if resume_state.episodes_planned != num_episodes:
            raise ValueError(
                "resume metrics planned count does not match "
                "--max_episodes"
            )
        if (
            (risk_config.enabled or metric_contract.endswith("-baked")
             or str(resume_state.metric_contract).endswith("-baked"))
            and resume_state.metric_contract != metric_contract
        ):
            raise ValueError(
                "metric contract mismatch: this run uses "
                f"{metric_contract}, but the resume state reports "
                f"{resume_state.metric_contract!r}. Start a new study/run "
                "instead of mixing the v4 metrics with a v2/v3 resume."
            )
        agg_metrics.update(resume_state.metric_sums)
        metric_precision = resume_state.precision
    episode_metrics_path = None
    resumed_keys = None
    if bool(int(getattr(args, "save_episode_metrics", 0))):
        episode_metrics_path = Path(
            args.dump_location
        ) / "metrics" / "episode_metrics.jsonl"
        print(f"[output] compact episode metrics: {episode_metrics_path}")
    print(
        "[evaluation] "
        f"episodes={num_episodes}/{available_episodes} "
        f"(max_episodes={episode_limit}, start_episode={start_episode})"
    )
    if completed_before:
        if episode_metrics_path is not None:
            last_completed_episode, resumed_keys, rotations = restore_keyed_episode_iterator(
                env, episode_metrics_path, resume_state
            )
            print(f"[evaluation] verified {len(resumed_keys)} archived episode keys and their step counts; "
                  f"reconciled {rotations} historical scene rotation decisions")
        else:
            last_completed_episode = advance_episode_iterator(env, completed_before)
        if (
            resume_state.last_episode_id is not None
            and str(last_completed_episode.episode_id)
            != resume_state.last_episode_id
        ):
            raise ValueError(
                "resume episode order does not match the current dataset"
            )
        if (resume_state.last_scene_id is not None and
                str(last_completed_episode.scene_id) != resume_state.last_scene_id):
            raise ValueError("resume scene does not match the current dataset")
        print(
            "[evaluation] resuming after "
            f"{completed_before} episodes from "
            f"{args.resume_metrics_path} "
            f"(precision={metric_precision})"
        )
    # Do not rewrite/truncate a metrics file before its committed prefix is verified.
    if episode_metrics_path is not None:
        prepare_episode_metrics(episode_metrics_path, episodes_completed=completed_before)

    num_agents = int(config.firenav.num_robots)
    agent = []
    for i in range(num_agents):
        follower = ShortestPathFollowerCompat(env.sim, 0.1, False, i)
        agent.append(VLM_Agent(args, i, follower, receive_queue))

    map_process = Global_Map_Proc(args)
    global_planner = create_global_planner(
        args.nav_mode,
        cost_utility_lambda=args.cost_utility_lambda,
        random_seed=args.seed,
        random_goal_min_distance_m=args.random_goal_min_distance_m,
        map_resolution_cm=args.map_resolution,
    )
    individual_map_processes = (
        []
        if global_planner.uses_shared_frontier_map
        else [Global_Map_Proc(args) for _ in range(num_agents)]
    )

    # ------------------------------------------------------------------
    # Humanoid pedestrians + visible robot URDF models (Habitat 3 only)
    # ------------------------------------------------------------------
    walker = RandomHumanoidWalker(
        sim=env.sim,
        **humanoid_kwargs(config, args.seed),
    )
    robot_models = RobotModelManager(
        sim=env.sim,
        **robot_model_kwargs(config, num_agents),
    )

    # ------------------------------------------------------------------
    # Fire scene + sensor suite (optional). The FireScene / FireSensorSuite
    # references ``config.habitat.simulator.scene``, which is only set to
    # the real episode scene AFTER ``env.reset()`` runs and calls
    # ``sim.reconfigure``. Env(config=...) initialises it to whatever the
    # dataset iterator's first episode is (often a different scene), so
    # we defer construction to the first iteration of the episode loop.
    # ------------------------------------------------------------------
    fire_scene = None
    fire_suites = None
    fire_viewers = None
    fire_renderer_reported = False
    risk_runtime = None
    from utils.fire_pipeline import step_fire_observation  # noqa: E402

    def _build_fire_scene_and_suites():
        """Build/reuse assets after reset for the active episode scene."""
        nonlocal fire_scene, fire_suites, fire_viewers
        if not int(getattr(args, "fire_world", 0)):
            return

        from utils.fire_world.scene import FireScene
        from utils.fire_world.plan_selection import scene_id_from_config

        current_scene_id = scene_id_from_config(config)
        if (
            fire_scene is not None
            and fire_suites is not None
            and fire_scene.scene_id == current_scene_id
        ):
            args.fire_world_active_plan_id = fire_scene.plan_id
            args.fire_world_active_scene_id = fire_scene.scene_id
            return

        fire_scene = FireScene.from_args(args, config)
        print(f"[fire_world] {fire_scene.describe()}")

        from utils.general_utils import get_camera_K
        from utils.fire_sensors.config import VoxelSmokeConfig

        main_agent_name = config.habitat.simulator.agents_order[0]
        depth_cfg = (
            config.habitat.simulator.agents[main_agent_name]
            .sim_sensors.depth_sensor
        )

        from arguments import voxel_smoke_kwargs
        fire_cfg = FireSensorConfig(
            max_depth_m=float(depth_cfg.max_depth),
            hfov_deg=float(depth_cfg.hfov),
            smoke_density=float(args.smoke_density),
            save_npz=bool(args.fire_save_npz),
            voxel=VoxelSmokeConfig(**voxel_smoke_kwargs(args)),
        )
        K = get_camera_K(args.frame_width, args.frame_height, args.hfov)
        fire_suites = [
            FireSensorSuite(
                cfg=fire_cfg,
                dump_dir=os.path.join(args.fire_dump_dir, f"agent_{i}"),
                save_every=int(args.fire_save_every),
                seed=args.seed + i,
                scene=fire_scene,
                camera_K=K,
            )
            for i in range(num_agents)
        ]
        if (
            int(getattr(args, "fire_show_window", 0))
            and fire_viewers is None
        ):
            fire_viewers = [
                FireSensorViewer.start(
                    window_name=f"Fire Sensors - agent {i}",
                    fps=10.0,
                    fallback_path=os.path.join(
                        args.fire_dump_dir, f"agent_{i}", "live.png"
                    ),
                )
                for i in range(num_agents)
            ]
        print(f"[fire_sensors] enabled (voxel RGB + Thermal), "
              f"density={args.smoke_density}, dump_dir={args.fire_dump_dir}")

    # ------------------------------------------------------------------
    # Episode loop
    # ------------------------------------------------------------------
    count_episodes = completed_before
    goal_points = []
    target_edge_map = None
    target_score = None
    log_start = time.time()
    static_person_goal = bool(config.firenav.get("static_person_goal", False))

    while count_episodes < num_episodes:
        observations = env.reset()
        if resumed_keys is not None:
            key = episode_identity(env.current_episode)
            if key in resumed_keys:
                raise ValueError(f"resumed iterator returned an already evaluated scene/episode: {key}")
            resumed_keys.add(key)

        curated_start_states = apply_episode_agent_starts(
            env.sim, env.current_episode, num_agents
        )
        curated_goal_positions = episode_agent_goal_positions(
            env.current_episode, num_agents
        )
        target_agent_ids = episode_target_agent_ids(
            env.current_episode, num_agents
        )
        if curated_start_states:
            positions = [state["position"] for state in curated_start_states]
            print(f"[multi_agent_start] applied positions={positions}")
        if curated_goal_positions:
            print(
                "[route_contrast] controlled agent goals="
                f"{curated_goal_positions}"
            )
        if target_agent_ids:
            print(
                "[route_contrast] target-search agents="
                f"{target_agent_ids}"
            )

        # Fire construction is deferred until we know the real scene id.
        _build_fire_scene_and_suites()

        # Follow the original Habitat humanoid lifecycle: reset the task,
        # create/repose the articulated object, then render it. Static person
        # episodes only replace the random spawn point with the dataset goal.
        if static_person_goal:
            fixed_person_positions = person_goal_positions(
                env.current_episode
            )
            if not fixed_person_positions:
                raise RuntimeError(
                    "static_person_goal is enabled, but the current episode "
                    "has no valid person ObjectGoal positions"
                )
            walker.reset(fixed_person_positions, static=True)
        else:
            walker.reset()
        robot_models.reset()

        # This is the ObjectNav-safe equivalent of the original
        # ``env.sim.step(None)`` refresh: re-render RGB/depth after placement,
        # but merge them into env.reset() output so objectgoal/GPS/compass are
        # preserved and no task action is consumed.
        observations = refresh_simulator_observations(
            env.sim, observations, num_agents
        )

        map_process.reset()
        for individual_map_process in individual_map_processes:
            individual_map_process.reset()
        if fire_scene is not None:
            fire_scene.clock.start()

        reset_agent_states = [
            env.sim.get_agent_state(i) for i in range(num_agents)
        ]
        # Every mapper must use one common world reference frame.  With
        # curated separate starts, resetting each mapper around its own start
        # would make point clouds and the oracle risk grid incomparable.
        mapper_reset_states = (
            [reset_agent_states[0] for _ in range(num_agents)]
            if curated_start_states
            else reset_agent_states
        )
        actions = []
        for i in range(num_agents):
            agent[i].reset(observations[i], mapper_reset_states[i])
            agent[i].set_goal_detection_enabled(
                not target_agent_ids or i in target_agent_ids
            )
            actions.append(0)
        # A detected object makes the frontier branch intentionally skip on
        # the first frame.  Keep a valid placeholder so act() never indexes an
        # empty/stale list; object-goal navigation replaces it internally.
        goal_points = [
            [int(a.map_size // 2), int(a.map_size // 2)] for a in agent
        ]

        risk_runtime = None
        risk_frontier_reports = []
        risk_frontier_report_agent_ids = []
        risk_frontier_computed_step = None
        if risk_config.enabled:
            from utils.risk.runtime import RiskRuntime
            risk_runtime = RiskRuntime(
                fire_scene=fire_scene,
                reference_agent=agent[0],
                args=args,
                episode_id=count_episodes,
            )
            initial_risk_t = risk_runtime.shared_time(agent[0].l_step)
            initial_agent_states = [
                env.sim.get_agent_state(i) for i in range(num_agents)
            ]
            risk_runtime.prime_exposure(
                initial_risk_t,
                initial_agent_states,
            )

        count_step = 0
        point_sum = o3d.geometry.PointCloud()
        while not env.episode_over:
            start = time.time()
            visited_vis = []
            pose_pred = []
            point_sum.clear()
            found_goal = False
            agent_states = [
                env.sim.get_agent_state(i) for i in range(num_agents)
            ]
            fire_sensor_outputs: List[Optional[dict]] = [None] * num_agents
            shared_risk_t = (
                risk_runtime.shared_time(agent[0].l_step)
                if risk_runtime is not None
                else None
            )
            navigation_step = int(agent[0].l_step)
            risk_layers = None
            planning_risk = None
            risk_layers_by_agent = []
            planning_risks_by_agent = []
            visualization_risk = None
            visualization_hard_unsafe = None
            hazard_display_label = None

            # ---------- Fire-scene perception ----------
            if fire_suites is not None:
                for i in range(num_agents):
                    sensors = step_fire_observation(
                        observations=observations[i],
                        suite=fire_suites[i],
                        agent_state=agent_states[i],
                        robot_step=int(getattr(agent[i], "l_step", 0)),
                        config=config,
                        args=args,
                        # Static-person ObjectNav must use the same visual
                        # perception chain as chair/bed/etc. Projecting the
                        # known goal position into thermal created an oracle
                        # person:0.95 box even when a wall occluded the model.
                        walker=(
                            walker
                            if (
                                not static_person_goal
                                or bool(
                                    int(getattr(
                                        args,
                                        "fire_render_static_person_thermal",
                                        0,
                                    ))
                                )
                            )
                            else None
                        ),
                        t_sim_s=shared_risk_t,
                    )
                    fire_sensor_outputs[i] = sensors
                    if sensors is not None:
                        if not fire_renderer_reported:
                            print(
                                "[fire_render] "
                                f"backend={sensors.get('fire_render_backend')} "
                                f"device={sensors.get('fire_render_device')}"
                            )
                            fire_renderer_reported = True
                        fire_suites[i].save_step(
                            sensors,
                            episode=count_episodes,
                            step=int(getattr(agent[i], "l_step", 0)),
                            agent_id=i,
                        )
                        if fire_viewers is not None:
                            fire_viewers[i].update(sensors.get("dashboard"))

            # ---------- Per-agent mapping ----------
            for i in range(num_agents):
                agent[i].mapping(observations[i], agent_states[i])
                point_sum += agent[i].latest_point_sum
                visited_vis.append(agent[i].visited_vis)
                pose_pred.append([
                    agent[i].current_grid_pose[1],
                    int(agent[i].map_size) - agent[i].current_grid_pose[0],
                    np.deg2rad(agent[i].relative_angle),
                ])
                if agent[i].found_goal:
                    found_goal = True

            obstacle_map, explored_map, top_view_map = map_process.Map_Extraction(
                point_sum, agent[0].camera_position[1]
            )
            individual_map_views = []
            for robot_id, individual_map_process in enumerate(
                individual_map_processes
            ):
                individual_map_views.append(
                    individual_map_process.Map_Extraction(
                        agent[robot_id].latest_point_sum,
                        agent[robot_id].camera_position[1],
                    )
                )

            # ---------- Dynamic shared risk assessment ----------
            if risk_runtime is not None:
                if risk_runtime.source == "sensed":
                    risk_runtime.update_sensed(
                        timestamp_s=shared_risk_t,
                        sensor_outputs=fire_sensor_outputs,
                        agent_states=agent_states,
                        camera_k=agent[0].camera_K,
                    )
                (
                    risk_layers_by_agent,
                    planning_risks_by_agent,
                ) = risk_runtime.planner_states_for_agents(
                    shared_risk_t,
                    agent_states,
                )
                # Snapshot/dashboard artifacts remain one 2-D panel.  Use
                # Agent 0's current-floor oracle view as the labelled
                # representative; every planner below receives its own view.
                risk_layers = risk_layers_by_agent[0]
                planning_risk = planning_risks_by_agent[0]
                if args.visualize or args.print_images:
                    if risk_runtime.source == "none":
                        display_layers = (
                            risk_runtime.evaluator_visualization_state(
                                shared_risk_t,
                                floor_y_m=float(agent_states[0].position[1]),
                            )
                        )
                        visualization_risk = display_layers.physical_risk
                        visualization_hard_unsafe = (
                            display_layers.hard_unsafe
                        )
                        hazard_display_label = "GT display only"
                    else:
                        visualization_risk = planning_risk
                        visualization_hard_unsafe = risk_layers.hard_unsafe
                        if risk_runtime.source == "oracle":
                            hazard_display_label = "Oracle Agent 0 floor"
                for i in range(num_agents):
                    agent[i].set_risk_map(
                        planning_risks_by_agent[i],
                        risk_layers_by_agent[i].hard_unsafe,
                        risk_alpha=float(args.risk_alpha),
                        enabled=local_risk_awareness,
                    )

            # ---------- Global planner (frontier assignment) ----------
            pointnav_replan_requested = any(
                bool(getattr(a, "pointnav_replan_requested", False))
                for a in agent
            )
            if (
                agent[0].l_step % args.num_local_steps
                == args.num_local_steps - 1
                or agent[0].l_step == 0
                or pointnav_replan_requested
            ) and not found_goal:
                goal_points.clear()
                agent_frontier_maps = None
                if global_planner.uses_shared_frontier_map:
                    target_score, target_edge_map, target_point_list = (
                        map_process.Frontier_Det(threshold_point=8)
                    )
                else:
                    agent_frontier_maps = []
                    for robot_id, individual_map_process in enumerate(
                        individual_map_processes
                    ):
                        scores, edge_map, points = (
                            individual_map_process.Frontier_Det(
                                threshold_point=8
                            )
                        )
                        own_obstacle, own_explored, own_top_view = (
                            individual_map_views[robot_id]
                        )
                        agent_frontier_maps.append(
                            AgentFrontierMap(
                                target_score=scores,
                                target_edge_map=edge_map,
                                target_points=points,
                                obstacle_map=own_obstacle,
                                explored_map=own_explored,
                                top_view_map=own_top_view,
                            )
                        )
                    (
                        target_score,
                        target_edge_map,
                        target_point_list,
                    ) = merge_agent_frontier_maps(agent_frontier_maps)

                planner_risk = None
                planner_risk_by_agent = None
                if (
                    risk_runtime is not None
                    and risk_runtime.planning_enabled
                    and risk_layers_by_agent
                    and planning_risks_by_agent
                ):
                    planner_risk_by_agent = [
                        RiskPlanningContext(
                            planning_risk=agent_planning_risk,
                            confidence=agent_layers.confidence,
                            hard_unsafe=agent_layers.hard_unsafe,
                            danger_threshold=float(
                                risk_config.danger_threshold
                            ),
                            hard_frontier_threshold=float(
                                args.risk_hard_frontier_threshold
                            ),
                            frontier_weight=float(
                                args.risk_frontier_weight
                            ),
                            frontier_value_tolerance=float(
                                args.risk_frontier_value_tolerance
                            ),
                            map_resolution_cm=float(args.map_resolution),
                            route_risk_alpha=float(args.risk_alpha),
                            hard_constraints_enabled=bool(int(
                                args.risk_hard_constraints_enabled
                            )),
                        )
                        for agent_layers, agent_planning_risk in zip(
                            risk_layers_by_agent,
                            planning_risks_by_agent,
                        )
                    ]
                    planner_risk = (
                        conservative_team_risk_context(
                            planner_risk_by_agent
                        )
                        if global_planner.uses_shared_frontier_map
                        else planner_risk_by_agent[0]
                    )

                planner_context = GlobalPlannerContext(
                    target_score=target_score,
                    target_edge_map=target_edge_map,
                    target_points=target_point_list,
                    poses=pose_pred,
                    agent_cells=[
                        [
                            int(a.current_grid_pose[0]),
                            int(a.current_grid_pose[1]),
                        ]
                        for a in agent
                    ],
                    obstacle_map=obstacle_map,
                    explored_map=explored_map,
                    top_view_map=top_view_map,
                    goal_name=agent[0].goal_name,
                    local_step=int(agent[0].l_step),
                    navigation_step=navigation_step,
                    num_agents=num_agents,
                    risk=planner_risk,
                    risk_by_agent=planner_risk_by_agent,
                    episode_index=count_episodes,
                )
                planner_result = (
                    global_planner.plan(planner_context)
                    if agent_frontier_maps is None
                    else global_planner.plan_individual_maps(
                        planner_context,
                        agent_frontier_maps,
                    )
                )
                goal_points.extend(planner_result.goal_points)
                risk_frontier_reports = planner_result.frontier_reports
                risk_frontier_report_agent_ids = (
                    planner_result.frontier_report_agent_ids
                )
                risk_frontier_computed_step = (
                    planner_result.frontier_computed_step
                )

                if pointnav_replan_requested:
                    for navigation_agent in agent:
                        navigation_agent.acknowledge_pointnav_replan()

            # Controlled route-contrast episodes may expose a known target
            # waypoint to selected agents.  This bypasses frontier selection,
            # not local collision/risk planning or Habitat's native STOP and
            # Success measurements. Unknown-target agents remain untouched.
            if curated_goal_positions:
                for robot_id, world_goal in enumerate(curated_goal_positions):
                    if world_goal is None:
                        continue
                    cell = world_to_frontier_grid(
                        world_goal,
                        origins_grid=agent[robot_id].origins_grid,
                        map_resolution_cm=args.map_resolution,
                        initial_agent_position=(
                            agent[robot_id].init_agent_position
                        ),
                        initial_sensor_rotation=(
                            agent[robot_id].init_sim_rotation
                        ),
                    )
                    goal_points[robot_id] = [
                        int(np.clip(
                            round(float(cell[0])),
                            1,
                            agent[robot_id].map_size - 2,
                        )),
                        int(np.clip(
                            round(float(cell[1])),
                            1,
                            agent[robot_id].map_size - 2,
                        )),
                    ]

            if risk_runtime is not None:
                frontier_report_payloads = []
                for report_index, report in enumerate(
                    risk_frontier_reports
                ):
                    payload = report.to_dict()
                    if report_index < len(
                        risk_frontier_report_agent_ids
                    ):
                        payload["agent_id"] = int(
                            risk_frontier_report_agent_ids[report_index]
                        )
                    frontier_report_payloads.append(payload)
                risk_runtime.save_step(
                    step=navigation_step,
                    timestamp_s=shared_risk_t,
                    layers=risk_layers,
                    planning_risk=planning_risk,
                    obstacle_map=obstacle_map,
                    agent_cells=[a.current_grid_pose for a in agent],
                    frontier_points=[
                        report.point for report in risk_frontier_reports
                    ],
                    frontier_reports=frontier_report_payloads,
                    frontier_computed_step=risk_frontier_computed_step,
                )

            # ---------- Per-agent policy step ----------
            goal_map = []
            for i in range(num_agents):
                agent[i].obstacle_map = obstacle_map
                agent[i].explored_map = explored_map
                actions[i] = agent[i].act(goal_points[i])
                goal_map.append(agent[i].goal_map)

            if args.visualize or args.print_images:
                vu.Visualize(
                    args, agent[0].l_step,
                    pose_pred,
                    obstacle_map,
                    explored_map,
                    agent[0].goal_id,
                    visited_vis,
                    target_edge_map,
                    goal_map,
                    transform_rgb_bgr(top_view_map),
                    agent[0].episode_n,
                    planning_risk=visualization_risk,
                    hard_unsafe_mask=visualization_hard_unsafe,
                    hazard_display_label=hazard_display_label,
                )

            # ---------- Advance humanoids + env ----------
            walker.step()
            observations = env.step(actions)
            robot_models.step()
            if not isinstance(observations, list):
                observations = [observations]

            if risk_runtime is not None:
                post_step_states = [
                    env.sim.get_agent_state(i) for i in range(num_agents)
                ]
                post_step_t = risk_runtime.shared_time(agent[0].l_step)
                decision_wall_time_s = time.time() - start
                risk_runtime.record_exposure(
                    post_step_t,
                    post_step_states,
                    step=navigation_step,
                    planner_statuses=[
                        getattr(a, "_risk_escape_reason", None) for a in agent
                    ],
                    actions=actions,
                    wall_time_s=decision_wall_time_s,
                )
                if risk_runtime.early_stop_triggered:
                    event = risk_runtime.early_stop_event or {}
                    print(
                        "[risk] early stop: "
                        f"step={event.get('step')} "
                        f"agents={event.get('agent_ids')} "
                        f"max_risk={float(event.get('max_risk', 0.0)):.3f} "
                        f"threshold={float(event.get('threshold', 0.0)):.3f}"
                    )
                    break

            step_end = time.time()

        count_episodes += 1
        count_step += agent[0].l_step

        # ---------- Logging ----------
        log_end = time.time()
        time_elapsed = time.gmtime(log_end - log_start)
        log = " ".join([
            "Time: {0:0=2d}d".format(time_elapsed.tm_mday - 1),
            "{},".format(time.strftime("%Hh %Mm %Ss", time_elapsed)),
            "num timesteps {},".format(count_step),
            "FPS {},".format(int(count_step / max(1.0, log_end - log_start))),
        ]) + "\n"

        metrics = dict(env.get_metrics())
        if risk_runtime is not None:
            metrics = risk_runtime.apply_early_stop_metric_overrides(metrics)
            risk_summary = risk_runtime.summary(
                habitat_success=float(metrics.get("success", 0.0))
            )
            risk_runtime.save_summary(risk_summary)
            metrics.update(_flatten_risk_metrics(risk_summary))
            risk_team = risk_summary["team"]
            log += (
                "[risk] "
                f"source={risk_summary['planner_source']}  "
                f"CHE/step={risk_team['CHE_per_step']:.3f}  "
                f"samples={risk_team['exposure_samples']}  "
                f"critical_steps={risk_team['critical_steps']}  "
                f"safe_refusal={risk_team['safe_refusal_steps']}  "
                f"escape={risk_team['emergency_escape_steps']}  "
                f"safe_success={risk_summary['safe_success']:.3f}\n"
            )

        # --- Debug: show why an episode was marked failed.
        try:
            ep = env.current_episode
            debug_info = objectnav_goal_debug_info(
                env.sim,
                ep,
                num_agents,
            )
            agent_position_fields = "  ".join(
                f"agent{agent_id}_xyz="
                f"{np.round(position, 2).tolist()}"
                for agent_id, position in enumerate(
                    debug_info["agent_positions"]
                )
            )
            log += (
                f"[dbg] target_class={getattr(agent[0], 'goal_name', '?')}  "
                f"{agent_position_fields}  "
                f"goal_index={debug_info['goal_index']}  "
                f"goal_xyz="
                f"{np.round(debug_info['goal_position'], 2).tolist()}  "
                f"nearest_agent={debug_info['nearest_agent_id']}  "
                f"nearest_goal_l2="
                f"{debug_info['nearest_goal_l2']:.3f}m  "
                f"success_thr={config.habitat.task.measurements.success.success_distance}m\n"
            )
        except Exception:
            logging.exception("failed to build ObjectNav episode debug info")

        episode_metric_values = {}
        for m, v in metrics.items():
            if isinstance(v, dict):
                for sub_m, sub_v in v.items():
                    key = m + "/" + str(sub_m)
                    numeric = float(sub_v)
                    agg_metrics[key] += numeric
                    episode_metric_values[key] = numeric
            else:
                numeric = float(v)
                agg_metrics[m] += numeric
                episode_metric_values[m] = numeric

        log += (
            ", ".join(
                k + ": {:.3f}".format(v / count_episodes)
                for k, v in agg_metrics.items()
            )
            + " ---({:.0f}/{:.0f})".format(count_episodes, num_episodes)
        )
        current_episode = env.current_episode
        if episode_metrics_path is not None:
            diagnostic = {}
            if risk_runtime is not None:
                diagnostic = {
                    "early_stop": bool(
                        risk_summary["early_stop"]["triggered"]
                    ),
                    **{
                        key: int(risk_summary["team"].get(key, 0))
                        for key in (
                            "critical_steps",
                            "safe_refusal_steps",
                            "emergency_escape_steps",
                            "trapped_steps",
                        )
                    },
                }
            append_episode_metric(
                episode_metrics_path,
                {
                    "episode_number": count_episodes,
                    "episode_id": getattr(
                        current_episode, "episode_id", None
                    ),
                    "scene_id": getattr(current_episode, "scene_id", None),
                    "risk_source": (
                        None if risk_runtime is None else risk_runtime.source
                    ),
                    "fire_plan_id": (
                        None
                        if risk_runtime is None
                        else risk_summary.get("fire_plan_id")
                    ),
                    "metrics": episode_metric_values,
                    "diagnostic": diagnostic,
                },
            )
        if save_resume_checkpoints:
            write_metric_resume(
                os.path.join(
                    args.dump_location,
                    "metrics",
                    "resume_state.json",
                ),
                episodes_completed=count_episodes,
                episodes_planned=num_episodes,
                metric_sums=agg_metrics,
                precision=metric_precision,
                metric_contract=metric_contract,
                last_episode_id=getattr(current_episode, "episode_id", None),
                last_scene_id=getattr(current_episode, "scene_id", None),
            )
        if save_intermediate_results or count_episodes == num_episodes:
            print(log)
        if save_intermediate_results:
            logging.info(log)

    avg_metrics = {k: v / count_episodes for k, v in agg_metrics.items()}

    if fire_viewers is not None:
        for v in fire_viewers:
            v.stop()

    env.close()
    return avg_metrics


def visualization_thread(send_queue, receive_queue):
    app = gui.Application.instance
    app.initialize()
    mono = app.add_font(gui.FontDescription(gui.FontDescription.MONOSPACE))
    args = get_args()
    _ = ReconstructionWindow(args, mono, send_queue, receive_queue)
    app.run()


if __name__ == "__main__":
    args = get_args()

    send_queue = Queue()
    receive_queue = Queue()

    if args.visualize:
        visualization = threading.Thread(
            target=visualization_thread,
            args=(send_queue, receive_queue),
        )
        visualization.start()

    main(args, send_queue, receive_queue)
