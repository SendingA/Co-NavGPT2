import math
import time
import os
import torch
import open3d as o3d
from multiprocessing import Process, Queue
from PIL import Image
import yaml
import quaternion
import logging
import numpy as np
import cv2
from skimage import measure
import skimage.morphology
from collections import Counter
from utils.general_utils import get_camera_K
from utils.detection_segmentation import Object_Detection_and_Segmentation
from constants import color_palette, category_to_id
from utils.visualization import draw_line, fit_image_to_panel, init_vis_image, vis_result_fast
from utils.explored_map_utils import build_full_scene_pcd, detect_frontier
import utils.pose as pu
from utils.mapping import create_object_pcd, process_pcd
from utils.fmm_planner import FMMPlanner
from utils.local_planners import AStarPathCache, create_local_planner, frontier_grid_to_world, resolve_fmm_backend
torch.set_grad_enabled(False)
FORWARD_KEY = 'w'
LEFT_KEY = 'a'
RIGHT_KEY = 'd'
UP_KEY = 'q'
DOWN_KEY = 'e'
FINISH = 'f'

def transform_rgb_bgr(image):
    return image[:, :, [2, 1, 0]]

def load_config(file_path):
    with open(file_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

class VLM_Agent:

    def __init__(self, args, agent_id, follower=None, receive_queue=None) -> None:
        self.args = args
        self.agent_id = agent_id
        self.episode_n = 0
        print('init agent ' + str(agent_id))
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        self.receive_queue = receive_queue
        if args.cuda:
            torch.cuda.manual_seed(args.seed)
        self.device = 'cuda:{}'.format(self.args.gpu_id)
        self.dump_dir = '{}/dump/{}/'.format(args.dump_location, args.nav_mode)
        if not os.path.exists(self.dump_dir):
            os.makedirs(self.dump_dir)
        self.classes = ['chair', 'bed', 'potted plant', 'toilet', 'tv_screen', 'couch', 'person']
        self.obj_det_seg = Object_Detection_and_Segmentation(self.args, self.classes, self.device)
        self.annotated_image = None
        self.vis_map = None
        self.camera_K = get_camera_K(self.args.frame_width, self.args.frame_height, self.args.hfov)
        self.init_map_and_pose()
        if follower != None:
            self.follower = follower
        self.goal_name = None
        self.turn_angle = args.turn_angle
        self.init_map_and_navigation_param()
        self.pointnav_planner = None
        if str(getattr(args, 'local_planner', 'fmm')).lower() == 'pointnav':
            self.pointnav_planner = create_local_planner('pointnav', pointnav_checkpoint=getattr(args, 'pointnav_checkpoint', None), pointnav_config=getattr(args, 'pointnav_config', None), pointnav_device=getattr(args, 'pointnav_device', 'cpu'), pointnav_deterministic=bool(int(getattr(args, 'pointnav_deterministic', 1))), pointnav_goal_tolerance=float(getattr(args, 'pointnav_goal_tolerance', 0.05)), pointnav_env_action_map=getattr(args, 'pointnav_env_action_map', None), pointnav_observation_mode=getattr(args, 'pointnav_observation_mode', 'auto'))

    def reset(self, observations, agent_state) -> None:
        self.episode_n += 1
        self.init_map_and_pose()
        self.init_map_and_navigation_param()
        if self.pointnav_planner is not None:
            self.pointnav_planner.reset_robot(self.agent_id)
        if self.l_step == 0:
            self.init_sim_position = agent_state.sensor_states['depth'].position
            self.init_agent_position = agent_state.position
            self.init_agent_rotation = agent_state.rotation
            self.init_sim_rotation = quaternion.as_rotation_matrix(agent_state.sensor_states['depth'].rotation)
            self.goal_id = int(observations['objectgoal'][0])
            self.goal_name = category_to_id[self.goal_id]

    def init_map_and_pose(self):
        self.map_size = self.args.map_size_cm // self.args.map_resolution
        self.map_real_halfsize = self.args.map_size_cm / 100.0 / 2.0
        self.local_w, self.local_h = (self.map_size, self.map_size)
        self.explored_map = np.zeros((self.local_w, self.local_h))
        self.obstacle_map = np.zeros((self.local_w, self.local_h))
        self.visited_vis = np.zeros((self.local_w, self.local_h))
        self.goal_map = np.zeros((self.local_w, self.local_h))
        self.similarity_obj_map = np.zeros((self.local_w, self.local_h))
        self.similarity_img_map = np.zeros((self.local_w, self.local_h))
        self.collision_map = np.zeros((self.local_w, self.local_h))
        self.last_grid_pose = [self.map_size / 2, self.map_size / 2]
        self.last_real_pose = [0, 0]
        self.origins_grid = [self.map_size / 2, self.map_size / 2]
        self.origins_real = [0.0, 0.0]
        self.col_width = 1

    def move_map_and_pose(self, shift, axis):
        self.explored_map = pu.roll_array(self.explored_map, shift, axis)
        self.obstacle_map = pu.roll_array(self.obstacle_map, shift, axis)
        self.visited_vis = pu.roll_array(self.visited_vis, shift, axis)
        self.goal_map = pu.roll_array(self.goal_map, shift, axis)
        self.similarity_obj_map = pu.roll_array(self.similarity_obj_map, shift, axis)
        self.similarity_img_map = pu.roll_array(self.similarity_img_map, shift, axis)
        self.collision_map = pu.roll_array(self.collision_map, shift, axis)
        self.last_grid_pose = pu.roll_pose(self.last_grid_pose, shift, axis)
        self.origins_grid = pu.roll_pose(self.origins_grid, shift, axis)
        self.origins_real = pu.roll_pose(self.origins_real, -shift * self.args.map_resolution / 100.0, axis)

    def init_map_and_navigation_param(self):
        self.point_sum = o3d.geometry.PointCloud()
        self.latest_point_sum = o3d.geometry.PointCloud()
        self.object_pcd = o3d.geometry.PointCloud()
        self.init_sim_position = None
        self.init_sim_rotation = None
        self.init_agent_position = None
        self.init_agent_rotation = None
        self.Open3D_traj = []
        self.plan_path = []
        self.nearest_point = None
        self.current_grid_pose = None
        self.camera_position = None
        self.relative_angle = 0
        self.eve_angle = 0
        self.l_step = 0
        self.no_frontiers_count = 0
        self.curr_frontier_count = 0
        self.greedy_stop_count = 0
        self.replan_count = 0
        self.is_running = True
        self.found_goal = False
        self.goal_detection_enabled = True
        self.last_action = 0
        self.last_goal = None
        self._latest_pointnav_observations = None
        self._latest_pointnav_agent_state = None
        self.pointnav_replan_requested = False
        self.pointnav_last_decision = None
        self._astar_path_cache = None
        self._local_goal_recovery_active = False
        self.upstair_flag = False
        self.downstair_flag = False
        self.another_floor = False
        self.clean_diff = True

    def set_goal_detection_enabled(self, enabled: bool) -> None:
        """Gate which agents may terminate a controlled target-search run."""
        self.goal_detection_enabled = bool(enabled)
        if not self.goal_detection_enabled:
            self.found_goal = False
            self.object_pcd.clear()

    def mapping(self, observations, agent_state):
        time_step_info = 'Mapping time (s): \n'
        self._latest_pointnav_observations = observations
        self._latest_pointnav_agent_state = agent_state
        preprocess_s_time = time.time()
        proc_time = time.time()
        image_rgb = observations['rgb']
        depth = observations['depth']
        image = transform_rgb_bgr(image_rgb)
        self.annotated_image = image
        depth = self._preprocess_depth(depth)
        camera_matrix_T = self.get_transform_matrix(agent_state)
        self.camera_position = camera_matrix_T[:3, 3]
        self.Open3D_traj.append(camera_matrix_T)
        self.relative_angle = round(np.arctan2(camera_matrix_T[2][0], camera_matrix_T[0][0]) * 57.29577951308232 + 180)
        detections = self.obj_det_seg.detect(image)
        n_masks = len(detections.xyxy)
        for mask_idx in range(n_masks):
            if self.goal_detection_enabled and self.goal_id == detections.class_id[mask_idx] and (detections.confidence[mask_idx] > self.args.sem_threshold or ('plant' in self.goal_name and detections.confidence[mask_idx] > 0.5)):
                mask = detections.mask[mask_idx]
                try:
                    conf = float(detections.confidence[mask_idx])
                    logging.info('[agent %d step %d] accept detection: class=%s conf=%.3f camera_pos=%s', self.agent_id, int(self.l_step), self.goal_name, conf, np.round(self.camera_position, 2).tolist())
                    print(f'[agent {self.agent_id} step {int(self.l_step)}] detect {self.goal_name} conf={conf:.3f} cam_xyz={np.round(self.camera_position, 2).tolist()}')
                except Exception:
                    pass
                camera_object_pcd = create_object_pcd(depth, mask, self.camera_K, image, obj_color=None)
                if len(camera_object_pcd.points) < 10:
                    continue
                camera_object_pcd.transform(camera_matrix_T)
                self.object_pcd += camera_object_pcd
        proc_end_time = time.time()
        map_time = time.time()
        local_grid_pose = [self.camera_position[0] * 100 / self.args.map_resolution + int(self.origins_grid[0]), self.camera_position[2] * 100 / self.args.map_resolution + int(self.origins_grid[1])]
        pose_x = max(1, min(int(local_grid_pose[0]), self.map_size - 1))
        pose_y = max(1, min(int(local_grid_pose[1]), self.map_size - 1))
        self.current_grid_pose = [pose_x, pose_y]
        self.visited_vis = draw_line(self.last_grid_pose, self.current_grid_pose, self.visited_vis)
        self.last_grid_pose = self.current_grid_pose
        full_scene_pcd = build_full_scene_pcd(depth, image_rgb, self.camera_K)
        full_scene_pcd.transform(camera_matrix_T)
        full_scene_pcd.voxel_down_sample(0.05)
        self.latest_point_sum = self.remove_full_points_cell(full_scene_pcd, self.camera_position)
        if self.args.visualize or self.args.print_images:
            self.point_sum += self.latest_point_sum
        else:
            self.point_sum = self.latest_point_sum
        if np.abs(self.eve_angle) > 10 or self.last_action == 4 or self.last_action == 5:
            self.clean_diff = False
        map_end_time = time.time()
        if self.args.visualize or self.args.print_images:
            self.annotated_image = vis_result_fast(image, detections, self.classes)
            self.vis_map = self._visualize(self.obstacle_map, self.explored_map, self.goal_map, self.goal_name)
        if self.args.visualize:
            Open3d_goal_pose = []
            self.receive_queue.put([self.agent_id, image_rgb, depth, self.annotated_image, transform_rgb_bgr(self.vis_map), np.asarray(self.point_sum.points), np.asarray(self.point_sum.colors), self.Open3D_traj, self.episode_n, self.plan_path, Open3d_goal_pose, time_step_info])

    def act(self, goal_points: list):
        if np.array_equal(self.last_goal, goal_points):
            self.curr_frontier_count += 1
        else:
            self.curr_frontier_count = 0
        act_time = time.time()
        has_navigation_goal, navigation_target = self._select_navigation_target(goal_points)
        x, y, z = navigation_target
        Open3d_goal_pose = [x, y, z]
        Rx = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        R_habitat2open3d = self.init_sim_rotation @ Rx.T
        self.habitat_goal_pose = np.dot(R_habitat2open3d, Open3d_goal_pose) + self.init_agent_position
        habitat_final_pose = self.habitat_goal_pose.astype(np.float32)
        plan_path = []
        planner_name = str(getattr(self.args, 'local_planner', 'fmm')).lower()
        if planner_name == 'pointnav' and has_navigation_goal and (self.pointnav_planner is not None):
            self.pointnav_planner.clear_local_goal(self.agent_id)
            self.pointnav_replan_requested = False
        if planner_name == 'pointnav' and (not has_navigation_goal):
            habitat_final_pose = frontier_grid_to_world(goal_points, origins_grid=self.origins_grid, map_resolution_cm=self.args.map_resolution, camera_local_y=self.camera_position[1], initial_agent_position=self.init_agent_position, initial_sensor_rotation=self.init_sim_rotation)
            self.habitat_goal_pose = habitat_final_pose
            self.plan_path = np.asarray([self.camera_position, Open3d_goal_pose], dtype=np.float32)
            action = self._pointnav_frontier_act(habitat_final_pose)
        else:
            use_existing_object_path = planner_name == 'pointnav' and has_navigation_goal
            if planner_name == 'fmm':
                if resolve_fmm_backend(self.args) == 'navmesh':
                    plan_path = self.search_navigable_path(habitat_final_pose)
            elif use_existing_object_path:
                plan_path = self.search_navigable_path(habitat_final_pose)
            if len(plan_path) > 1:
                self.plan_path = np.dot(R_habitat2open3d.T, (np.array(plan_path) - self.init_agent_position).T).T
                action = self.greedy_follower_act(self.plan_path)
            else:
                planner_override = 'fmm' if use_existing_object_path else None
                self.stg, self.stop, plan_path = self._get_stg(self.obstacle_map, self.current_grid_pose, np.copy(self.goal_map), planner_name_override=planner_override)
                plan_path = np.array(plan_path)
                plan_path_x = (plan_path[:, 0] - int(self.origins_grid[0])) * self.args.map_resolution / 100.0
                plan_path_y = plan_path[:, 0] * 0
                plan_path_z = (plan_path[:, 1] - int(self.origins_grid[1])) * self.args.map_resolution / 100.0
                self.plan_path = np.stack((plan_path_x, plan_path_y, plan_path_z), axis=-1)
                action = self.ffm_act()
        self.last_action = action
        self.last_goal = goal_points
        act_end_time = time.time()
        return action

    def _pointnav_frontier_act(self, goal_world):
        if self.pointnav_planner is None:
            raise RuntimeError('PointNav planner was not initialized')
        if self._latest_pointnav_observations is None or self._latest_pointnav_agent_state is None:
            raise RuntimeError('mapping() must provide a fresh observation before PointNav')
        decision = self.pointnav_planner.act(robot_id=self.agent_id, observations=self._latest_pointnav_observations, agent_state=self._latest_pointnav_agent_state, goal_world=goal_world, episode_start_position=self.init_agent_position, episode_start_rotation=self.init_agent_rotation)
        self.pointnav_last_decision = decision
        if decision.request_global_replan:
            self.pointnav_replan_requested = True
            action = int(self.pointnav_planner.env_action_map['turn_left'])
        else:
            action = int(decision.action)
        self.l_step += 1
        return action

    def acknowledge_pointnav_replan(self):
        self.pointnav_replan_requested = False

    def search_navigable_path(self, original_point, offset=0.1):
        plan_path = self.follower.get_path_points(original_point)
        if len(plan_path) > 1:
            return plan_path
        deltas = [-offset, offset]
        for dx in deltas:
            for dy in deltas:
                for dz in deltas:
                    new_point = (original_point[0] + dx, original_point[1] + dy, original_point[2] + dz)
                    plan_path = self.follower.get_path_points(new_point)
                    if len(plan_path) > 1:
                        self.habitat_goal_pose = new_point
                        return plan_path
        return plan_path

    def greedy_follower_act(self, plan_path):
        if self.is_running == False:
            return None
        next_stg_x = np.floor(plan_path[1][0] * 100 / self.args.map_resolution).astype(int) + int(self.origins_grid[0])
        next_stg_y = np.floor(plan_path[1][2] * 100 / self.args.map_resolution).astype(int) + int(self.origins_grid[1])
        action = self.follower.get_next_action(self.habitat_goal_pose, self.current_grid_pose, self.relative_angle, next_stg_x, next_stg_y)
        if not self.found_goal and action == 0:
            self.greedy_stop_count += 1
            action = 2
        else:
            self.greedy_stop_count = 0
        distance = np.linalg.norm(plan_path[0] - plan_path[1])
        high_diff = plan_path[1][1] - plan_path[0][1]
        angle_goal = math.degrees(math.asin(high_diff / distance))
        angle_agent = (360 - self.relative_angle) % 360.0
        eve_start_x = int(5 * math.sin(math.radians(angle_agent)) + self.current_grid_pose[0])
        eve_start_y = int(5 * math.cos(math.radians(angle_agent)) + self.current_grid_pose[1])
        eve_start_x = min(max(0, eve_start_x), self.map_size - 1)
        eve_start_y = min(max(0, eve_start_y), self.map_size - 1)
        if (self.explored_map[eve_start_x, eve_start_y] == 0 or angle_goal - self.eve_angle < -self.args.turn_angle / 2) and self.eve_angle > -90:
            action = 5
            self.eve_angle -= 30
        elif self.explored_map[eve_start_x, eve_start_y] == 1 and angle_goal - self.eve_angle > self.args.turn_angle / 2 and (self.eve_angle < 0):
            action = 4
            self.eve_angle += 30
        action_e_time = time.time()
        self.l_step += 1
        return action

    def ffm_act(self):
        if self.is_running == False:
            return None
        if getattr(self, '_local_goal_recovery_active', False):
            action = 2
        elif self.stop and self.found_goal:
            action = 0
        else:
            stg_x, stg_y = self.stg
            angle_st_goal = math.degrees(math.atan2(stg_x - self.current_grid_pose[0], stg_y - self.current_grid_pose[1]))
            angle_agent = (360 - self.relative_angle) % 360.0
            if angle_agent > 180:
                angle_agent -= 360
            relative_angle = angle_agent - angle_st_goal
            if relative_angle > 180:
                relative_angle -= 360
            if relative_angle < -180:
                relative_angle += 360
            eve_start_x = int(5 * math.sin(math.radians(self.relative_angle)) + self.current_grid_pose[0])
            eve_start_y = int(5 * math.cos(math.radians(self.relative_angle)) + self.current_grid_pose[1])
            eve_start_x = min(max(0, eve_start_x), self.map_size - 1)
            eve_start_y = min(max(0, eve_start_y), self.map_size - 1)
            if self.explored_map[eve_start_x, eve_start_y] == 0 and self.eve_angle > -90:
                action = 5
                self.eve_angle -= 30
            elif self.explored_map[eve_start_x, eve_start_y] == 1 and self.eve_angle < 0:
                action = 4
                self.eve_angle += 30
            elif relative_angle > self.args.turn_angle:
                action = 3
            elif relative_angle < -self.args.turn_angle:
                action = 2
            else:
                action = 1
        self.l_step += 1
        action_e_time = time.time()
        return action

    def _get_astar_stg_once(self, planner, state, *, x1, y1, coordinate_offset):
        """Derive control and visualization output from one A* search."""
        padded_start = planner._clip_cell(state)
        reusable_path = None
        astar_cache = getattr(self, '_astar_path_cache', None)
        if astar_cache is not None:
            astar_cache.restore_goal_distance(planner)
            reusable_path = astar_cache.reusable_suffix(planner, padded_start)
        result = planner.plan(state, reusable_path=reusable_path)
        if result.path:
            self._astar_path_cache = AStarPathCache.capture(planner, result.path)
            sampled = planner.sample_path(result.path, max_waypoints=10)
        else:
            self._astar_path_cache = AStarPathCache.capture(planner, ())
            sampled = [padded_start]
        if len(sampled) == 1:
            sampled.append(sampled[0])
        path = [[cell[0] + x1 - coordinate_offset, cell[1] + y1 - coordinate_offset] for cell in sampled]
        stg = (result.stg[0] + x1 - coordinate_offset, result.stg[1] + y1 - coordinate_offset)
        if result.replan:
            self.replan_count += 1
        else:
            self.replan_count = 0
        return (stg, result.stop, path)

    def _get_stg(self, grid, start, goal, planner_name_override=None):
        """Get short-term goal"""
        agent_args = getattr(self, 'args', None)
        planner_name = str(planner_name_override if planner_name_override is not None else getattr(agent_args, 'local_planner', 'fmm')).lower()
        requested_planner_name = str(getattr(agent_args, 'local_planner', 'fmm')).lower()
        grid_fmm_contract = bool(planner_name == 'fmm' and requested_planner_name == 'fmm' and (resolve_fmm_backend(agent_args) == 'grid'))
        padded_grid_contract = bool(grid_fmm_contract or planner_name != 'fmm')
        [gx1, gx2, gy1, gy2] = [0, self.local_w, 0, self.local_h]
        x1, y1 = (0, 0)
        x2, y2 = grid.shape

        def add_boundary(mat, value=1):
            h, w = mat.shape
            new_mat = np.zeros((h + 2, w + 2)) + value
            new_mat[1:h + 1, 1:w + 1] = mat
            return new_mat
        selem = skimage.morphology.disk(3)
        traversible = skimage.morphology.binary_dilation(grid[x1:x2, y1:y2], selem) != True
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        traversible[cv2.dilate(self.visited_vis[gx1:gx2, gy1:gy2][x1:x2, y1:y2], kernel) == 1] = 1
        traversible[cv2.dilate(self.collision_map[gx1:gx2, gy1:gy2][x1:x2, y1:y2], kernel) == 1] = 0
        traversible[int(start[0] - x1) - 1:int(start[0] - x1) + 2, int(start[1] - y1) - 1:int(start[1] - y1) + 2] = 1
        traversible = add_boundary(traversible)
        goal = add_boundary(goal, value=0)
        traversible[goal == 1] = 1
        if padded_grid_contract:
            traversible[[0, -1], :] = 0
            traversible[:, [0, -1]] = 0
        if planner_name == 'fmm':
            planner = FMMPlanner(traversible)
        else:
            planner = create_local_planner(planner_name, traversible, rl_checkpoint=getattr(agent_args, 'rl_local_checkpoint', None), rl_device=getattr(agent_args, 'rl_local_device', 'cpu'), rl_deterministic=bool(int(getattr(agent_args, 'rl_local_deterministic', 1))), rl_crop_size=int(getattr(agent_args, 'rl_local_crop_size', 31)), rl_rollout_steps=int(getattr(agent_args, 'rl_local_rollout_steps', 5)))
        if ('plant' in self.goal_name or 'tv' in self.goal_name) and np.sum(self.goal_map) > 1:
            selem = skimage.morphology.disk(15)
        else:
            selem = skimage.morphology.disk(5)
        goal = skimage.morphology.binary_dilation(goal, selem) != True
        goal = 1 - goal * 1.0
        self._local_goal_recovery_active = False
        coordinate_offset = 1 if padded_grid_contract else 0
        if not np.any(goal == 1):
            held = (int(np.clip(start[0] - x1 + coordinate_offset, 0, goal.shape[0] - 1)), int(np.clip(start[1] - y1 + coordinate_offset, 0, goal.shape[1] - 1)))
            logging.warning('[agent %d step %d] empty local goal; holding at %s and requesting frontier recovery', self.agent_id, int(self.l_step), held)
            goal = np.zeros_like(goal)
            goal[held] = 1
            self._local_goal_recovery_active = True
            self.found_goal = False
            self.object_pcd.clear()
        if padded_grid_contract:
            coordinate_offset = 1
        planner.set_multi_goal(goal)
        state = [start[0] - x1 + coordinate_offset, start[1] - y1 + coordinate_offset]
        if planner_name == 'astar':
            return self._get_astar_stg_once(planner, state, x1=x1, y1=y1, coordinate_offset=coordinate_offset)
        path = []
        path.append(start)
        stg_x, stg_y, replan, stop_f = planner.get_short_term_goal(state)
        stg_x, stg_y = (stg_x + x1 - coordinate_offset, stg_y + y1 - coordinate_offset)
        for i in range(10):
            state = [stg_x - x1 + coordinate_offset, stg_y - y1 + coordinate_offset]
            stg_x, stg_y, replan, stop = planner.get_short_term_goal(state)
            stg_x, stg_y = (stg_x + x1 - coordinate_offset, stg_y + y1 - coordinate_offset)
            path.append([stg_x, stg_y])
            if stop:
                break
        if replan:
            self.replan_count += 1
        else:
            self.replan_count = 0
        return ((path[1][0], path[1][1]), stop_f, path)

    def _preprocess_depth(self, depth, min_d=0.5, max_d=5.0):
        depth = depth[:, :, 0] * 1
        mask2 = depth > 0.99
        depth[mask2] = 0.0
        depth = depth * max_d
        return depth

    def update_map(self, point_sum, camera_position_z, height_diff):
        explored_map = np.zeros((self.local_w, self.local_h))
        obstacle_map = np.zeros((self.local_w, self.local_h))
        z_min = camera_position_z - height_diff
        z_max = camera_position_z + height_diff
        points = np.asarray(point_sum.points)
        common_mask = (points[:, 0] >= self.origins_real[0] - self.map_real_halfsize) & (points[:, 0] <= self.origins_real[0] + self.map_real_halfsize) & (points[:, 2] >= self.origins_real[1] - self.map_real_halfsize) & (points[:, 2] <= self.origins_real[1] + self.map_real_halfsize)
        mask_obstacle = common_mask & ((points[:, 1] >= z_min) & (points[:, 1] <= z_max))
        mask_explored = common_mask & (points[:, 1] <= z_max)
        points_obstacle = points[mask_obstacle]
        points_explored = points[mask_explored]
        obs_i_values = np.floor(points_obstacle[:, 0] * 100 / self.args.map_resolution).astype(int) + int(self.origins_grid[0])
        obs_j_values = np.floor(points_obstacle[:, 2] * 100 / self.args.map_resolution).astype(int) + int(self.origins_grid[1])
        obstacle_map[obs_i_values, obs_j_values] = 1
        self.obstacle_map[obs_i_values, obs_j_values] = 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.obstacle_map[cv2.dilate(self.visited_vis, kernel) == 1] = 0
        exp_i_values = np.floor(points_explored[:, 0] * 100 / self.args.map_resolution).astype(int) + int(self.origins_grid[0])
        exp_j_values = np.floor(points_explored[:, 2] * 100 / self.args.map_resolution).astype(int) + int(self.origins_grid[1])
        explored_map[exp_i_values, exp_j_values] = 1
        self.explored_map[exp_i_values, exp_j_values] = 1
        diff_ob_ex = explored_map - obstacle_map
        if np.abs(self.eve_angle) < 10 and self.last_action != 4 and (self.last_action != 5):
            self.obstacle_map[diff_ob_ex == 1] = 0

    def get_transform_matrix(self, agent_state):
        """
        transform the habitat-lab space to Open3D space (initial pose in habitat)
        habitat-lab space need to rotate camera from x,y,z to  x, -y, -z
        Returns Pose_diff, R_diff change of the agent relative to the initial timestep
        """
        camera_position = agent_state.sensor_states['depth'].position
        camera_rotation = quaternion.as_rotation_matrix(agent_state.sensor_states['depth'].rotation)
        h_camera_matrix = np.eye(4)
        h_camera_matrix[:3, :3] = camera_rotation
        h_camera_matrix[:3, 3] = camera_position
        habitat_camera_self = np.eye(4)
        habitat_camera_self[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
        habitat_camera_self_aj = np.eye(4)
        habitat_camera_self_aj[:3, :3] = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        R_habitat2open3d = np.eye(4)
        R_habitat2open3d[:3, :3] = self.init_sim_rotation
        R_habitat2open3d[:3, 3] = self.init_sim_position
        camera_pose = habitat_camera_self_aj @ np.linalg.inv(R_habitat2open3d) @ h_camera_matrix
        O_camera_matrix = habitat_camera_self_aj @ np.linalg.inv(R_habitat2open3d) @ h_camera_matrix @ habitat_camera_self
        return O_camera_matrix

    def find_nearest_point_cloud(self, point_cloud, target_point):
        kdtree = o3d.geometry.KDTreeFlann(point_cloud)
        [k, idx, _] = kdtree.search_knn_vector_3d(target_point, 1)
        nearest_point = np.asarray(point_cloud.points)[idx[0]]
        return nearest_point

    def _reject_object_navigation_goal(self, reason, raw_point_count, processed_point_count):
        logging.warning('[agent %d step %d] reject detected-object goal: reason=%s raw_points=%d processed_points=%d map_xz=[%.2f, %.2f]x[%.2f, %.2f]', self.agent_id, int(self.l_step), reason, int(raw_point_count), int(processed_point_count), float(self.origins_real[0] - self.map_real_halfsize), float(self.origins_real[0] + self.map_real_halfsize), float(self.origins_real[1] - self.map_real_halfsize), float(self.origins_real[1] + self.map_real_halfsize))
        self.object_pcd.clear()
        self.goal_map = np.zeros((self.local_w, self.local_h))
        self.nearest_point = None
        return None

    def _detected_object_navigation_target(self):
        """Return a usable detected-object target or reject it safely."""
        raw_point_count = len(self.object_pcd.points)
        if raw_point_count == 0:
            return None
        goal_pcd = process_pcd(self.object_pcd)
        processed_point_count = len(goal_pcd.points)
        if processed_point_count == 0:
            return self._reject_object_navigation_goal('empty_after_denoising', raw_point_count, processed_point_count)
        goal_indices = self.object_map_building(goal_pcd)
        if len(goal_indices[0]) == 0:
            return self._reject_object_navigation_goal('outside_local_map', raw_point_count, processed_point_count)
        if not self.found_goal:
            self.goal_map = np.zeros((self.local_w, self.local_h))
        self.goal_map[goal_indices] = 1
        if not np.any(self.goal_map):
            return self._reject_object_navigation_goal('empty_projected_goal_map', raw_point_count, processed_point_count)
        nearest_point = np.asarray(self.find_nearest_point_cloud(goal_pcd, self.camera_position), dtype=np.float64)
        if nearest_point.shape != (3,) or not np.all(np.isfinite(nearest_point)):
            return self._reject_object_navigation_goal('invalid_nearest_point', raw_point_count, processed_point_count)
        self.nearest_point = nearest_point
        return nearest_point

    def _select_navigation_target(self, goal_points):
        """Choose a valid object target, otherwise retain frontier motion."""
        object_target = self._detected_object_navigation_target()
        if object_target is not None:
            self.found_goal = True
            return (True, object_target)
        self.found_goal = False
        row, col = (int(goal_points[0]), int(goal_points[1]))
        if not (0 <= row < self.local_w and 0 <= col < self.local_h):
            raise ValueError('frontier goal {} is outside agent map {}'.format([row, col], (self.local_w, self.local_h)))
        self.goal_map = np.zeros((self.local_w, self.local_h))
        self.goal_map[row, col] = 1
        target = np.asarray([(row - int(self.origins_grid[0])) * self.args.map_resolution / 100.0, self.camera_position[1], (col - int(self.origins_grid[1])) * self.args.map_resolution / 100.0], dtype=np.float64)
        return (False, target)

    def object_map_building(self, point_sum):
        points = np.asarray(point_sum.points)
        colors = np.asarray(point_sum.colors)
        mask = np.isfinite(points[:, 0]) & np.isfinite(points[:, 2]) & (points[:, 0] >= self.origins_real[0] - self.map_real_halfsize) & (points[:, 0] <= self.origins_real[0] + self.map_real_halfsize) & (points[:, 2] >= self.origins_real[1] - self.map_real_halfsize) & (points[:, 2] <= self.origins_real[1] + self.map_real_halfsize)
        points_filtered = points[mask]
        colors_filtered = colors[mask]
        i_values = np.floor(points_filtered[:, 0] * 100 / self.args.map_resolution).astype(int) + int(self.origins_grid[0])
        j_values = np.floor(points_filtered[:, 2] * 100 / self.args.map_resolution).astype(int) + int(self.origins_grid[1])
        valid = (i_values >= 0) & (i_values < self.local_w) & (j_values >= 0) & (j_values < self.local_h)
        return (i_values[valid], j_values[valid])

    def remove_full_points_cell(self, point_sum, camera_position):
        points = np.asarray(point_sum.points)
        colors = np.asarray(point_sum.colors)
        mask = points[:, 1] <= camera_position[1] + 0.5
        self_radius = float(getattr(self.args, 'self_exclusion_radius', 0))
        if self_radius > 0.0 and points.shape[0] > 0:
            dx = points[:, 0] - float(camera_position[0])
            dz = points[:, 2] - float(camera_position[2])
            xz_dist2 = dx * dx + dz * dz
            mask = mask & (xz_dist2 >= self_radius * self_radius)
        points_filtered = points[mask]
        colors_filtered = colors[mask]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_filtered)
        pcd.colors = o3d.utility.Vector3dVector(colors_filtered)
        return pcd

    def get_frontier_boundaries(self, frontier_loc, frontier_sizes, map_sizes):
        loc_r, loc_c = frontier_loc
        local_w, local_h = frontier_sizes
        full_w, full_h = map_sizes
        gx1, gy1 = (loc_r - local_w // 2, loc_c - local_h // 2)
        gx2, gy2 = (gx1 + local_w, gy1 + local_h)
        if gx1 < 0:
            gx1, gx2 = (0, local_w)
        if gx2 > full_w:
            gx1, gx2 = (full_w - local_w, full_w)
        if gy1 < 0:
            gy1, gy2 = (0, local_h)
        if gy2 > full_h:
            gy1, gy2 = (full_h - local_h, full_h)
        return [int(gx1), int(gx2), int(gy1), int(gy2)]

    def save_rgbd_image(self, rgb_image, depth):
        vis_image_rgb = np.ones((480, 1280, 3)).astype(np.uint8) * 255
        vis_image_rgb[0:480, 0:640] = rgb_image
        depth_normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
        vis_image_rgb[0:480, 640:1280] = depth_color
        ep_dir = '{}episodes/{}/eps_rgbd_{}/'.format(self.dump_dir, self.args.rank, self.episode_n)
        if not os.path.exists(ep_dir):
            os.makedirs(ep_dir)
        fn = ep_dir + 'Vis-{}.png'.format(self.l_step)
        cv2.imwrite(fn, vis_image_rgb)

    def save_similarity_map(self, map):
        depth_normalized = cv2.normalize(map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
        ep_dir = '{}episodes/{}/eps_rgbd_{}/'.format(self.dump_dir, self.args.rank, self.episode_n)
        if not os.path.exists(ep_dir):
            os.makedirs(ep_dir)
        fn = ep_dir + 'Vis-simi-{}.png'.format(self.l_step)
        cv2.imwrite(fn, depth_color)

    def _visualize(self, map_pred, exp_pred, goal_map, text_queries):
        sem_map = np.zeros((self.local_w, self.local_h))
        map_mask = map_pred == 1
        exp_mask = exp_pred == 1
        vis_mask = self.visited_vis == 1
        sem_map[exp_mask] = 2
        sem_map[map_mask] = 1
        sem_map[vis_mask] = 3
        selem = skimage.morphology.disk(4)
        goal_mat = 1 - skimage.morphology.binary_dilation(goal_map, selem) != True
        goal_mask = goal_mat == 1
        sem_map[goal_mask] = 4
        color_pal = [int(x * 255.0) for x in color_palette]
        sem_map_vis = Image.new('P', (sem_map.shape[1], sem_map.shape[0]))
        sem_map_vis.putpalette(color_pal)
        sem_map_vis.putdata(sem_map.flatten().astype(np.uint8))
        sem_map_vis = sem_map_vis.convert('RGB')
        sem_map_vis = np.flipud(sem_map_vis)
        sem_map_vis = sem_map_vis[:, :, [2, 1, 0]]
        vis_image = cv2.resize(sem_map_vis, (480, 480), interpolation=cv2.INTER_NEAREST)

        def get_contour_points(pos, origin, size=20):
            x, y, o = pos
            pt1 = (int(x) + origin[0], int(y) + origin[1])
            pt2 = (int(x + size / 1.5 * np.cos(o + np.pi * 4 / 3)) + origin[0], int(y + size / 1.5 * np.sin(o + np.pi * 4 / 3)) + origin[1])
            pt3 = (int(x + size * np.cos(o)) + origin[0], int(y + size * np.sin(o)) + origin[1])
            pt4 = (int(x + size / 1.5 * np.cos(o - np.pi * 4 / 3)) + origin[0], int(y + size / 1.5 * np.sin(o - np.pi * 4 / 3)) + origin[1])
            return np.array([pt1, pt2, pt3, pt4])
        pos = [self.last_grid_pose[1], int(self.map_size) - self.last_grid_pose[0], np.deg2rad(self.relative_angle)]
        agent_arrow = get_contour_points(pos, origin=(0, 0), size=10)
        color = (int(color_palette[11] * 255), int(color_palette[10] * 255), int(color_palette[9] * 255))
        cv2.drawContours(vis_image, [agent_arrow], 0, color, -1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        fontScale = 1
        color = (20, 20, 20)
        thickness = 2
        text = 'Find {} '.format(text_queries)
        textsize = cv2.getTextSize(text, font, fontScale, thickness)[0]
        textX = (480 - textsize[0]) // 2 + 30
        textY = (50 + textsize[1]) // 2
        vis_image_show = cv2.putText(vis_image, text, (textX, textY), font, fontScale, color, thickness, cv2.LINE_AA)
        vis_image_rgb = init_vis_image(text_queries, self.last_action)
        observation_panel = fit_image_to_panel(self.annotated_image, panel_width=640, panel_height=480)
        vis_image_rgb[50:530, 15:655] = observation_panel
        vis_image_rgb[50:530, 670:1150] = vis_image
        if self.args.print_images:
            ep_dir = '{}episodes_multi/{}/eps_{}/'.format(self.dump_dir, self.args.rank, self.episode_n)
            if not os.path.exists(ep_dir):
                os.makedirs(ep_dir)
            fn = ep_dir + 'agent-{}-Vis-{}.png'.format(self.agent_id, self.l_step)
            cv2.imwrite(fn, vis_image_rgb)
        if self.args.visualize:
            cv2.imshow('episode_{}- agent_{}'.format(self.episode_n, self.agent_id), vis_image_rgb)
            cv2.waitKey(1)
        return vis_image_show
