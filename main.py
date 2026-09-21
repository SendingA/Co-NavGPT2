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
import habitat
from habitat import Env
from utils.shortest_path_follower import ShortestPathFollowerCompat
from utils.explored_map_utils import Global_Map_Proc
from utils.global_planners import AgentFrontierMap, GlobalPlannerContext, create_global_planner, merge_agent_frontier_maps
from utils.evaluation_resume import advance_episode_iterator, load_metric_resume, write_metric_resume
from agents.vlm_agents import VLM_Agent
import utils.visualization as vu
from arguments import get_args, load_config, humanoid_kwargs, robot_model_kwargs
from envs import RandomHumanoidWalker, RobotModelManager
from utils.person_objectnav import objectnav_goal_debug_info, person_goal_positions, refresh_simulator_observations
from utils.multi_agent_start import apply_episode_agent_starts
from utils.multi_agent_start import episode_agent_goal_positions, episode_target_agent_ids
from utils.local_planners import world_to_frontier_grid
import open3d as o3d
import open3d.visualization.gui as gui
from utils.vis_gui import ReconstructionWindow
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='torch.nn.functional')

def transform_rgb_bgr(image):
    return image[:, :, [2, 1, 0]]

def main(args, send_queue, receive_queue):
    log_dir = '{}/logs/{}/'.format(args.dump_location, args.nav_mode)
    dump_dir = '{}/dump/{}/'.format(args.dump_location, args.nav_mode)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(dump_dir, exist_ok=True)
    logging.basicConfig(filename=log_dir + 'output.log', level=logging.INFO)
    print('Dumping at {}'.format(log_dir))
    logging.info(args)
    agg_metrics: Dict = defaultdict(float)
    config = load_config(args)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    from utils.local_planners import resolve_fmm_backend, validate_local_planner_config
    validate_local_planner_config(args)
    local_planner_message = f'[local_planner] name={args.local_planner}'
    if str(args.local_planner).lower() == 'fmm':
        local_planner_message += f' fmm_backend={resolve_fmm_backend(args)}'
    print(local_planner_message)
    env = Env(config=config)
    available_episodes = int(env.number_of_episodes)
    episode_limit = int(getattr(args, 'max_episodes', 0))
    if episode_limit < 0:
        raise ValueError('--max_episodes must be non-negative')
    num_episodes = min(available_episodes, episode_limit) if episode_limit > 0 else available_episodes
    assert num_episodes > 0, 'num_episodes should be greater than 0'
    start_episode = int(getattr(args, 'start_episode', 1))
    if start_episode < 1 or start_episode > num_episodes:
        raise ValueError('--start_episode must be between 1 and the planned episode count')
    completed_before = start_episode - 1
    metric_precision = 'exact'
    metric_contract = 'habitat-native'
    resume_state = None
    if completed_before:
        resume_path = getattr(args, 'resume_metrics_path', None)
        if not resume_path:
            raise ValueError('--start_episode above 1 requires --resume_metrics_path')
        resume_state = load_metric_resume(resume_path)
        if resume_state.episodes_completed != completed_before:
            raise ValueError('resume metrics completed count does not match --start_episode')
        if resume_state.episodes_planned != num_episodes:
            raise ValueError('resume metrics planned count does not match --max_episodes')
        if resume_state.metric_contract != metric_contract:
            raise ValueError('resume metrics must use the habitat-native contract')
        agg_metrics.update(resume_state.metric_sums)
        metric_precision = resume_state.precision
    print(f'[evaluation] episodes={num_episodes}/{available_episodes} (max_episodes={episode_limit}, start_episode={start_episode})')
    if completed_before:
        last_completed_episode = advance_episode_iterator(env, completed_before)
        if resume_state.last_episode_id is not None and str(last_completed_episode.episode_id) != resume_state.last_episode_id:
            raise ValueError('resume episode order does not match the current dataset')
        print(f'[evaluation] resuming after {completed_before} episodes from {args.resume_metrics_path} (precision={metric_precision})')
    num_agents = int(config.firenav.num_robots)
    agent = []
    for i in range(num_agents):
        follower = ShortestPathFollowerCompat(env.sim, 0.1, False, i)
        agent.append(VLM_Agent(args, i, follower, receive_queue))
    map_process = Global_Map_Proc(args)
    global_planner = create_global_planner(args.nav_mode, cost_utility_lambda=args.cost_utility_lambda, random_seed=args.seed, random_goal_min_distance_m=args.random_goal_min_distance_m, map_resolution_cm=args.map_resolution)
    individual_map_processes = [] if global_planner.uses_shared_frontier_map else [Global_Map_Proc(args) for _ in range(num_agents)]
    walker = RandomHumanoidWalker(sim=env.sim, **humanoid_kwargs(config, args.seed))
    robot_models = RobotModelManager(sim=env.sim, **robot_model_kwargs(config, num_agents))
    count_episodes = completed_before
    goal_points = []
    target_edge_map = None
    target_score = None
    log_start = time.time()
    static_person_goal = bool(config.firenav.get('static_person_goal', False))
    while count_episodes < num_episodes:
        observations = env.reset()
        curated_start_states = apply_episode_agent_starts(env.sim, env.current_episode, num_agents)
        curated_goal_positions = episode_agent_goal_positions(env.current_episode, num_agents)
        target_agent_ids = episode_target_agent_ids(env.current_episode, num_agents)
        if curated_start_states:
            positions = [state['position'] for state in curated_start_states]
            print(f'[multi_agent_start] applied positions={positions}')
        if curated_goal_positions:
            print(f'[route_contrast] controlled agent goals={curated_goal_positions}')
        if target_agent_ids:
            print(f'[route_contrast] target-search agents={target_agent_ids}')
        if static_person_goal:
            fixed_person_positions = person_goal_positions(env.current_episode)
            if not fixed_person_positions:
                raise RuntimeError('static_person_goal is enabled, but the current episode has no valid person ObjectGoal positions')
            walker.reset(fixed_person_positions, static=True)
        else:
            walker.reset()
        robot_models.reset()
        observations = refresh_simulator_observations(env.sim, observations, num_agents)
        map_process.reset()
        for individual_map_process in individual_map_processes:
            individual_map_process.reset()
        reset_agent_states = [env.sim.get_agent_state(i) for i in range(num_agents)]
        mapper_reset_states = [reset_agent_states[0] for _ in range(num_agents)] if curated_start_states else reset_agent_states
        actions = []
        for i in range(num_agents):
            agent[i].reset(observations[i], mapper_reset_states[i])
            agent[i].set_goal_detection_enabled(not target_agent_ids or i in target_agent_ids)
            actions.append(0)
        goal_points = [[int(a.map_size // 2), int(a.map_size // 2)] for a in agent]
        count_step = 0
        point_sum = o3d.geometry.PointCloud()
        while not env.episode_over:
            start = time.time()
            visited_vis = []
            pose_pred = []
            point_sum.clear()
            found_goal = False
            agent_states = [env.sim.get_agent_state(i) for i in range(num_agents)]
            navigation_step = int(agent[0].l_step)
            for i in range(num_agents):
                agent[i].mapping(observations[i], agent_states[i])
                point_sum += agent[i].latest_point_sum
                visited_vis.append(agent[i].visited_vis)
                pose_pred.append([agent[i].current_grid_pose[1], int(agent[i].map_size) - agent[i].current_grid_pose[0], np.deg2rad(agent[i].relative_angle)])
                if agent[i].found_goal:
                    found_goal = True
            obstacle_map, explored_map, top_view_map = map_process.Map_Extraction(point_sum, agent[0].camera_position[1])
            individual_map_views = []
            for robot_id, individual_map_process in enumerate(individual_map_processes):
                individual_map_views.append(individual_map_process.Map_Extraction(agent[robot_id].latest_point_sum, agent[robot_id].camera_position[1]))
            pointnav_replan_requested = any((bool(getattr(a, 'pointnav_replan_requested', False)) for a in agent))
            if (agent[0].l_step % args.num_local_steps == args.num_local_steps - 1 or agent[0].l_step == 0 or pointnav_replan_requested) and (not found_goal):
                goal_points.clear()
                agent_frontier_maps = None
                if global_planner.uses_shared_frontier_map:
                    target_score, target_edge_map, target_point_list = map_process.Frontier_Det(threshold_point=8)
                else:
                    agent_frontier_maps = []
                    for robot_id, individual_map_process in enumerate(individual_map_processes):
                        scores, edge_map, points = individual_map_process.Frontier_Det(threshold_point=8)
                        own_obstacle, own_explored, own_top_view = individual_map_views[robot_id]
                        agent_frontier_maps.append(AgentFrontierMap(target_score=scores, target_edge_map=edge_map, target_points=points, obstacle_map=own_obstacle, explored_map=own_explored, top_view_map=own_top_view))
                    target_score, target_edge_map, target_point_list = merge_agent_frontier_maps(agent_frontier_maps)
                planner_context = GlobalPlannerContext(target_score=target_score, target_edge_map=target_edge_map, target_points=target_point_list, poses=pose_pred, agent_cells=[[int(a.current_grid_pose[0]), int(a.current_grid_pose[1])] for a in agent], obstacle_map=obstacle_map, explored_map=explored_map, top_view_map=top_view_map, goal_name=agent[0].goal_name, local_step=int(agent[0].l_step), navigation_step=navigation_step, num_agents=num_agents, episode_index=count_episodes)
                planner_result = global_planner.plan(planner_context) if agent_frontier_maps is None else global_planner.plan_individual_maps(planner_context, agent_frontier_maps)
                goal_points.extend(planner_result.goal_points)
                if pointnav_replan_requested:
                    for navigation_agent in agent:
                        navigation_agent.acknowledge_pointnav_replan()
            if curated_goal_positions:
                for robot_id, world_goal in enumerate(curated_goal_positions):
                    if world_goal is None:
                        continue
                    cell = world_to_frontier_grid(world_goal, origins_grid=agent[robot_id].origins_grid, map_resolution_cm=args.map_resolution, initial_agent_position=agent[robot_id].init_agent_position, initial_sensor_rotation=agent[robot_id].init_sim_rotation)
                    goal_points[robot_id] = [int(np.clip(round(float(cell[0])), 1, agent[robot_id].map_size - 2)), int(np.clip(round(float(cell[1])), 1, agent[robot_id].map_size - 2))]
            goal_map = []
            for i in range(num_agents):
                agent[i].obstacle_map = obstacle_map
                agent[i].explored_map = explored_map
                actions[i] = agent[i].act(goal_points[i])
                goal_map.append(agent[i].goal_map)
            if args.visualize or args.print_images:
                vu.Visualize(args, agent[0].l_step, pose_pred, obstacle_map, explored_map, agent[0].goal_id, visited_vis, target_edge_map, goal_map, transform_rgb_bgr(top_view_map), agent[0].episode_n)
            walker.step()
            observations = env.step(actions)
            robot_models.step()
            if not isinstance(observations, list):
                observations = [observations]
            step_end = time.time()
        count_episodes += 1
        count_step += agent[0].l_step
        log_end = time.time()
        time_elapsed = time.gmtime(log_end - log_start)
        log = ' '.join(['Time: {0:0=2d}d'.format(time_elapsed.tm_mday - 1), '{},'.format(time.strftime('%Hh %Mm %Ss', time_elapsed)), 'num timesteps {},'.format(count_step), 'FPS {},'.format(int(count_step / max(1.0, log_end - log_start)))]) + '\n'
        metrics = dict(env.get_metrics())
        try:
            ep = env.current_episode
            debug_info = objectnav_goal_debug_info(env.sim, ep, num_agents)
            agent_position_fields = '  '.join((f'agent{agent_id}_xyz={np.round(position, 2).tolist()}' for agent_id, position in enumerate(debug_info['agent_positions'])))
            log += f"[dbg] target_class={getattr(agent[0], 'goal_name', '?')}  {agent_position_fields}  goal_index={debug_info['goal_index']}  goal_xyz={np.round(debug_info['goal_position'], 2).tolist()}  nearest_agent={debug_info['nearest_agent_id']}  nearest_goal_l2={debug_info['nearest_goal_l2']:.3f}m  success_thr={config.habitat.task.measurements.success.success_distance}m\n"
        except Exception:
            logging.exception('failed to build ObjectNav episode debug info')
        for m, v in metrics.items():
            if isinstance(v, dict):
                for sub_m, sub_v in v.items():
                    agg_metrics[m + '/' + str(sub_m)] += sub_v
            else:
                agg_metrics[m] += v
        log += ', '.join((k + ': {:.3f}'.format(v / count_episodes) for k, v in agg_metrics.items())) + ' ---({:.0f}/{:.0f})'.format(count_episodes, num_episodes)
        current_episode = env.current_episode
        write_metric_resume(os.path.join(args.dump_location, 'metrics', 'resume_state.json'), episodes_completed=count_episodes, episodes_planned=num_episodes, metric_sums=agg_metrics, precision=metric_precision, metric_contract=metric_contract, last_episode_id=getattr(current_episode, 'episode_id', None), last_scene_id=getattr(current_episode, 'scene_id', None))
        print(log)
        logging.info(log)
    avg_metrics = {k: v / count_episodes for k, v in agg_metrics.items()}
    env.close()
    return avg_metrics

def visualization_thread(send_queue, receive_queue):
    app = gui.Application.instance
    app.initialize()
    mono = app.add_font(gui.FontDescription(gui.FontDescription.MONOSPACE))
    args = get_args()
    _ = ReconstructionWindow(args, mono, send_queue, receive_queue)
    app.run()
if __name__ == '__main__':
    args = get_args()
    send_queue = Queue()
    receive_queue = Queue()
    if args.visualize:
        visualization = threading.Thread(target=visualization_thread, args=(send_queue, receive_queue))
        visualization.start()
    main(args, send_queue, receive_queue)
