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
    from src.vlm.compatible_api import ENDPOINTS, load_vlm_settings
    vlm_settings = load_vlm_settings()
    parser = argparse.ArgumentParser(description='Multi-Agent-Semantic-Exploration')
    parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('-d', '--dump_location', type=str, default='./outputs/navigation', help='where main.py writes logs / dumps. output goes to <dump_location>/logs/<nav_mode>/ and <dump_location>/dump/<nav_mode>/')
    parser.add_argument('-v', '--visualize', type=int, default=0, help='1: render observations + predicted semantic map; opens an Open3D GUI in main.py')
    parser.add_argument('--print_images', type=int, default=0, help='1: persist visualization frames to disk')
    parser.add_argument('--max_episode_steps', type=int, default=None, help='optional positive per-episode Habitat step limit')
    parser.add_argument('--max_episodes', type=int, default=0, help='maximum dataset episodes evaluated by main.py; 0 keeps the current all-episodes behavior')
    parser.add_argument('--start_episode', type=int, default=1, help='one-based first dataset episode to evaluate; values above 1 require --resume_metrics_path')
    parser.add_argument('--resume_metrics_path', type=str, default=None, help='exact resume_state.json or legacy aggregate.json used to seed cumulative metrics when --start_episode is above 1')
    parser.add_argument('-fw', '--frame_width', type=int, default=640)
    parser.add_argument('-fh', '--frame_height', type=int, default=480)
    parser.add_argument('--task_config', type=str, default='multi_objectnav_hm3d.yaml', help='path to config yaml under configs/. Passed to habitat.config.default.get_config as a Hydra config file.')
    parser.add_argument('--config', type=str, default=None, help='Optional absolute/relative path to a Hydra config file, overrides --task_config.')
    parser.add_argument('--hfov', type=float, default=79.0, help='horizontal field of view in degrees')
    parser.add_argument('--dataset_path', type=str, default=None, help='override habitat.dataset.data_path (e.g. data/datasets/objectnav_hm3d_v2/{split}/{split}.json.gz)')
    parser.add_argument('--scenes_dir', type=str, default=None, help='override habitat.dataset.scenes_dir')
    parser.add_argument('--scene_dataset', type=str, default=None, help='override habitat.simulator.scene_dataset (scene_dataset_config.json)')
    parser.add_argument('--num_local_steps', type=int, default=25, help='steps between two global re-plans')
    parser.add_argument('-n', '--num_processes', type=int, default=1, help='only honored by main_vec.py')
    parser.add_argument('--rank', type=int, default=0, help='set automatically by main_vec.py per worker; main.py keeps the default 0')
    parser.add_argument('--gpu_id', type=int, default=0, help='Habitat-sim GPU device id')
    parser.add_argument('--num_agents', type=int, default=2, help='number of robot agents in the simulator')
    parser.add_argument('--self_exclusion_radius', type=float, default=0.45, help='metres: discard depth points within this XZ radius of the camera during mapping so the agent never treats its own visible robot URDF (or the floor right under itself when looking down) as an obstacle. 0 disables the filter.')
    parser.add_argument('--num_humans', type=int, default=None, help='number of kinematic humanoid pedestrians to spawn alongside the robots. If omitted, use firenav.num_humans from the task config.')
    parser.add_argument('--robot_models_enabled', type=int, default=0, help='1: load Habitat3 articulated robot URDFs as kinematic visual models synchronized to the nav agents.')
    parser.add_argument('--robot_profiles', type=str, default=None, help='Comma-separated robot profile names for the visible URDFs: fetch, fetch_no_wheels, fetch_suction, spot, stretch. Cycles through the list if num_agents > len(profiles).')
    parser.add_argument('--robot_urdfs', type=str, default=None, help='Optional comma-separated URDF path overrides; kept parallel to --robot_profiles for asset swapping without changing the robot class.')
    parser.add_argument('--map_resolution', type=int, default=5, help='cm per occupancy grid cell')
    parser.add_argument('--map_size_cm', type=int, default=2400, help='occupancy map side length (cm)')
    parser.add_argument('--map_height_cm', type=int, default=130, help='top-down map slice height (cm)')
    parser.add_argument('--sem_threshold', type=float, default=0.85, help='semantic detection confidence above which the goal is considered found')
    parser.add_argument('--nav_mode', type=str, default='co_ut', choices=['nearest', 'co_ut', 'fill', 'random', 'gpt'], help='global frontier policy. nearest=closest, co_ut=frontier size minus lambda times robot distance, fill=highest frontier score, random=reproducible random long-term map goal, gpt=GPT-4o decision.')
    parser.add_argument('--cost_utility_lambda', type=float, default=0.5, help='distance coefficient in co_ut: frontier_size - lambda * robot_distance (distance is measured in map cells)')
    parser.add_argument('--random_goal_min_distance_m', type=float, default=1.0, help='preferred minimum robot-to-goal distance for nav_mode=random; sampling falls back to any reachable free cell when needed')
    parser.add_argument('--local_planner', type=str, default='fmm', choices=['fmm', 'astar', 'rl', 'pointnav'], help='local navigation baseline. fmm preserves the current navmesh-first/FMM-fallback implementation exactly; astar and rl select grid-planner backends; pointnav runs a pretrained Habitat PointNav policy through the frontier-goal adapter')
    parser.add_argument('--fmm_backend', type=str, default='auto', choices=['auto', 'navmesh', 'grid'], help='FMM execution backend. auto keeps navmesh-first execution for normal navigation; grid forces occupancy-grid planning. ')
    parser.add_argument('--rl_local_checkpoint', type=str, default=None, help='metadata-bearing PPO checkpoint required by --local_planner=rl')
    parser.add_argument('--rl_local_device', type=str, default='cpu', help='PyTorch device for RL local-planner inference')
    parser.add_argument('--rl_local_deterministic', type=int, default=1, help='1 uses argmax actions for reproducible RL evaluation')
    parser.add_argument('--rl_local_crop_size', type=int, default=31, help='odd egocentric grid crop size encoded by the RL checkpoint')
    parser.add_argument('--rl_local_rollout_steps', type=int, default=5, help='learned grid moves rolled out to form one short-term goal')
    parser.add_argument('--pointnav_checkpoint', type=str, default='data/ddppo-models/gibson-2plus-resnet50.pth', help='Habitat pretrained PointNav weights (default: official Gibson 2+ depth ResNet50 DD-PPO model)')
    parser.add_argument('--pointnav_config', type=str, default=None, help='exact Habitat-Baselines training config; omitted for known official DD-PPO models, which use packaged ddppo_pointnav.yaml')
    parser.add_argument('--pointnav_observation_mode', type=str, default='auto', choices=['auto', 'depth', 'rgb', 'rgbd', 'blind'], help='checkpoint visual schema; auto recognizes Habitat official model filenames or uses an embedded checkpoint config')
    parser.add_argument('--pointnav_device', type=str, default='cpu', help='PyTorch device for pretrained PointNav inference')
    parser.add_argument('--pointnav_deterministic', type=int, default=0, help="0 samples actions as in Habitat's published DD-PPO evaluation; 1 uses the modal action")
    parser.add_argument('--pointnav_goal_tolerance', type=float, default=0.05, help="metres: world-goal change above this value resets that robot's PointNav recurrent state")
    parser.add_argument('--fill_mode', type=int, default=0, help='1: when an agent revisits the same frontier, mark its area as obstacle and re-detect')
    parser.add_argument('--gpt_type', type=int, default=2, help='1: gpt-3.5-turbo  2: gpt-4o (default)  3: gpt-4o-mini  (only used when nav_mode=gpt)')
    parser.add_argument('--vlm_backend', choices=['openai', 'codex', 'compatible', 'codex_api'], default=vlm_settings['backend'], help='backend used only with nav_mode=gpt; defaults from configs/vlm.json')
    parser.add_argument('--vlm_reasoning_effort', choices=['low', 'medium', 'high'], default=vlm_settings['reasoning_effort'])
    parser.add_argument('--vlm_endpoint', choices=list(ENDPOINTS), default=vlm_settings['endpoint'])
    parser.add_argument('--vlm_base_url', default=None, help='override configs/vlm.json API base URL')
    parser.add_argument('--vlm_model', default=vlm_settings['model'], help='override configs/vlm.json model')
    parser.add_argument('--vlm_api_key_env', default=vlm_settings['key_env'], help='name of environment variable containing the third-party key; never put the key itself here')
    parser.add_argument('--vlm_api_mode', choices=['responses', 'chat_completions'], default=vlm_settings['api_mode'])
    parser.add_argument('--vlm_response_format', choices=['json_schema', 'json_object', 'text'], default=vlm_settings['response_format'])
    parser.add_argument('--vlm_timeout', type=float, default=vlm_settings['timeout'])
    parser.add_argument('--vlm_max_tokens', type=int, default=vlm_settings['max_tokens'])
    parser.add_argument('--codex_sdk_python', default=None, help='Python executable for the isolated Codex SDK; default .venv/codex-sdk/bin/python')
    parser.add_argument('--codex_model', default=None, help='Codex model ID; omitted selects the account default and records it')
    parser.add_argument('--codex_effort', choices=['low', 'medium', 'high'], default='medium')
    parser.add_argument('--codex_timeout', type=float, default=180, help='maximum seconds per SDK request, including startup')
    args = parser.parse_args()
    args.vlm_base_url = args.vlm_base_url or vlm_settings['base_url'] or ENDPOINTS[args.vlm_endpoint]
    args.cuda = torch.cuda.is_available()
    args.turn_angle = 30
    return args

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
    if str(getattr(args, 'local_planner', 'fmm')).lower() == 'pointnav':
        from utils.local_planners.pointnav import load_pointnav_runtime_spec
        pointnav_spec = load_pointnav_runtime_spec(getattr(args, 'pointnav_checkpoint', None), getattr(args, 'pointnav_config', None), getattr(args, 'pointnav_observation_mode', 'auto'))
    overrides: List[str] = [f'habitat.simulator.habitat_sim_v0.gpu_device_id={args.gpu_id}']
    if args.dataset_path is not None:
        overrides.append(f'habitat.dataset.data_path={_project_path(args.dataset_path)}')
    if args.scenes_dir is not None:
        overrides.append(f'habitat.dataset.scenes_dir={_project_path(args.scenes_dir)}')
    if args.scene_dataset is not None:
        overrides.append(f'habitat.simulator.scene_dataset={_project_path(args.scene_dataset)}')
    config_path = args.config
    if config_path is None:
        config_path = str(PROJECT_ROOT / 'configs' / args.task_config)
    config_path = str(Path(config_path).expanduser())
    config = habitat_get_config(config_path, overrides=overrides)
    with read_write(config):
        if args.max_episode_steps is not None:
            if args.max_episode_steps < 1:
                raise ValueError('--max_episode_steps must be positive')
            config.habitat.environment.max_episode_steps = args.max_episode_steps
        config.habitat.seed = args.seed
        _apply_camera_geometry(config, args)
        _set_num_robot_agents(config, args.num_agents)
        if pointnav_spec is not None:
            from utils.local_planners.pointnav import apply_pointnav_simulator_schema
            apply_pointnav_simulator_schema(config, args, pointnav_spec)
        _apply_firenav_overrides(config, args)
        _resolve_firenav_paths(config)
        _resolve_dataset_paths(config)
    args.turn_angle = float(config.habitat.simulator.turn_angle)
    return config

def humanoid_kwargs(config, seed: int) -> dict:
    """Bundle up kwargs for :class:`envs.random_humanoid.RandomHumanoidWalker`."""
    return {'num_humans': int(config.firenav.num_humans), 'urdf_path': config.firenav.human_urdfs if 'human_urdfs' in config.firenav else config.firenav.human_urdf, 'motion_data_path': config.firenav.human_motion_data_paths if 'human_motion_data_paths' in config.firenav else config.firenav.human_motion_data, 'seed': seed, 'walk_speed': float(config.firenav.human_walk_speed), 'turn_speed': float(config.firenav.human_turn_speed), 'goal_radius': float(config.firenav.human_goal_radius), 'target_radius': float(config.firenav.human_target_radius), 'min_spawn_distance': float(config.firenav.min_spawn_distance), 'motion_dt': float(config.firenav.human_motion_dt), 'use_controller_root_motion': bool(config.firenav.human_use_controller_root_motion)}

def robot_model_kwargs(config, num_agents: int) -> dict:
    """Bundle up kwargs for :class:`envs.robot_models.RobotModelManager`."""
    robot_model_urdfs = config.firenav.robot_model_urdfs if 'robot_model_urdfs' in config.firenav and len(config.firenav.robot_model_urdfs) > 0 else None
    return {'num_robots': num_agents, 'profiles': config.firenav.robot_model_profiles if 'robot_model_profiles' in config.firenav else 'fetch', 'urdf_paths': robot_model_urdfs, 'enabled': bool(config.firenav.get('robot_models_enabled', False))}

def _apply_camera_geometry(config, args: argparse.Namespace) -> None:
    sim_cfg = config.habitat.simulator
    hfov = int(round(float(args.hfov)))
    for agent_cfg in sim_cfg.agents.values():
        for sensor_cfg in agent_cfg.sim_sensors.values():
            if hasattr(sensor_cfg, 'width'):
                sensor_cfg.width = int(args.frame_width)
            if hasattr(sensor_cfg, 'height'):
                sensor_cfg.height = int(args.frame_height)
            if hasattr(sensor_cfg, 'hfov'):
                sensor_cfg.hfov = hfov

def _set_num_robot_agents(config, num_robots: int) -> None:
    if num_robots <= 0:
        raise ValueError('num_agents must be positive.')
    sim_cfg = config.habitat.simulator
    template_name = sim_cfg.agents_order[0]
    template = OmegaConf.to_container(sim_cfg.agents[template_name], resolve=True)
    sim_cfg.agents.clear()
    sim_cfg.agents_order.clear()
    for idx in range(num_robots):
        name = 'main_agent' if idx == 0 else f'agent_{idx}'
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
    if 'human_urdfs' in firenav:
        firenav.human_urdfs = _project_paths(firenav.human_urdfs)
    elif 'human_urdf' in firenav:
        firenav.human_urdf = _project_path(firenav.human_urdf)
    if 'human_motion_data_paths' in firenav:
        firenav.human_motion_data_paths = _project_paths(firenav.human_motion_data_paths)
    elif 'human_motion_data' in firenav:
        firenav.human_motion_data = _project_path(firenav.human_motion_data)
    if 'robot_model_urdfs' in firenav and len(firenav.robot_model_urdfs) > 0:
        firenav.robot_model_urdfs = _project_paths(firenav.robot_model_urdfs)

def _resolve_dataset_paths(config) -> None:
    config.habitat.dataset.data_path = _project_path(config.habitat.dataset.data_path)
    config.habitat.dataset.scenes_dir = _project_path(config.habitat.dataset.scenes_dir)
    if 'scene_dataset' in config.habitat.simulator:
        config.habitat.simulator.scene_dataset = _project_path(config.habitat.simulator.scene_dataset)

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
    return [item.strip() for item in value.split(',') if item.strip()]
