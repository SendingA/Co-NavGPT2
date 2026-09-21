from __future__ import annotations
from typing import List, Sequence, Set, Tuple
import numpy as np
from .base import AgentFrontierMap, GlobalPlanner, GlobalPlannerContext, GlobalPlannerResult

class MultiAgentGlobalPlanner(GlobalPlanner):
    """Assign robot-local frontiers while reserving each selected physical region."""

    def __init__(self, planner: GlobalPlanner) -> None:
        self._planner = planner
        self.name = planner.name
        self.uses_shared_frontier_map = bool(getattr(planner, 'uses_shared_frontier_map', False))

    @staticmethod
    def _without_reserved_frontiers(agent_map: AgentFrontierMap, reserved: Set[Tuple[int, int]], reserved_frontier_cells: np.ndarray) -> Tuple[AgentFrontierMap, List[int]]:
        """Remove already assigned physical frontiers from a local namespace."""
        edge = np.asarray(agent_map.target_edge_map)
        if reserved_frontier_cells.shape != edge.shape:
            raise ValueError('reserved frontier mask must match the agent map shape')
        original_ids = []
        for frontier_id, point in enumerate(agent_map.target_points):
            point_reserved = (int(point[0]), int(point[1])) in reserved
            component_reserved = np.any((edge == frontier_id + 1) & reserved_frontier_cells)
            if not point_reserved and (not component_reserved):
                original_ids.append(frontier_id)
        relabelled = np.zeros(edge.shape, dtype=edge.dtype)
        for new_id, original_id in enumerate(original_ids):
            relabelled[edge == original_id + 1] = new_id + 1
        scores = None if agent_map.target_score is None else [agent_map.target_score[index] for index in original_ids]
        obstacle = np.asarray(agent_map.obstacle_map).copy()
        for row, col in reserved:
            if 0 <= row < obstacle.shape[0] and 0 <= col < obstacle.shape[1]:
                obstacle[row, col] = 1
        return (AgentFrontierMap(target_score=scores, target_edge_map=relabelled, target_points=[agent_map.target_points[index] for index in original_ids], obstacle_map=obstacle, explored_map=agent_map.explored_map, top_view_map=agent_map.top_view_map), original_ids)

    @staticmethod
    def _local_context(context: GlobalPlannerContext, robot_id: int, agent_map: AgentFrontierMap) -> GlobalPlannerContext:
        actual_agent_id = int(context.agent_ids[robot_id]) if context.agent_ids is not None else int(robot_id)
        return GlobalPlannerContext(target_score=agent_map.target_score, target_edge_map=agent_map.target_edge_map, target_points=agent_map.target_points, poses=[context.poses[robot_id]], agent_cells=[context.agent_cells[robot_id]], obstacle_map=agent_map.obstacle_map, explored_map=agent_map.explored_map, top_view_map=agent_map.top_view_map, goal_name=context.goal_name, local_step=context.local_step, navigation_step=context.navigation_step, num_agents=1, episode_index=context.episode_index, agent_ids=[actual_agent_id])

    @staticmethod
    def _nearest_unique_free_goal(proposed, agent_map: AgentFrontierMap, reserved: Set[Tuple[int, int]]) -> List[int]:
        """Resolve a rare fallback collision inside the robot's own map."""
        free = (np.asarray(agent_map.explored_map) > 0.0) & (np.asarray(agent_map.obstacle_map) <= 0.5)
        for row, col in reserved:
            if 0 <= row < free.shape[0] and 0 <= col < free.shape[1]:
                free[row, col] = False
        cells = np.argwhere(free)
        if cells.size == 0:
            return [int(proposed[0]), int(proposed[1])]
        target = np.asarray(proposed[:2], dtype=np.float64)
        chosen = cells[int(np.argmin(np.linalg.norm(cells - target[None, :], axis=1)))]
        return [int(chosen[0]), int(chosen[1])]

    def plan_individual_maps(self, context: GlobalPlannerContext, agent_maps: Sequence[AgentFrontierMap]) -> GlobalPlannerResult:
        """Run every non-GPT planner in the corresponding robot-local map."""
        if self.uses_shared_frontier_map:
            raise RuntimeError('GPT global planning must keep the shared frontier map')
        if len(agent_maps) != context.num_agents:
            raise ValueError('agent_maps must contain exactly one map per robot')
        offsets = []
        offset = 0
        for agent_map in agent_maps:
            offsets.append(offset)
            offset += len(agent_map.target_points)
        goals: List[List[int]] = []
        assignments = {}
        reserved: Set[Tuple[int, int]] = set()
        reserved_frontier_cells = np.zeros(np.asarray(agent_maps[0].target_edge_map).shape, dtype=bool)
        for robot_id, original_map in enumerate(agent_maps):
            local_map, original_ids = self._without_reserved_frontiers(original_map, reserved, reserved_frontier_cells)
            local_context = self._local_context(context, robot_id, local_map)
            local_result = self.plan(local_context)
            if len(local_result.goal_points) != 1:
                raise RuntimeError('single-agent planner must return exactly one goal')
            goal = [int(local_result.goal_points[0][0]), int(local_result.goal_points[0][1])]
            if tuple(goal) in reserved:
                goal = self._nearest_unique_free_goal(goal, local_map, reserved)
            reserved.add((goal[0], goal[1]))
            goals.append(goal)
            local_id = local_result.frontier_assignments.get(0)
            if local_id is not None and 0 <= int(local_id) < len(original_ids):
                original_id = original_ids[int(local_id)]
                assignments[robot_id] = offsets[robot_id] + original_id
                reserved_frontier_cells |= np.asarray(original_map.target_edge_map) == original_id + 1
            else:
                assignments[robot_id] = None
        return GlobalPlannerResult(goal_points=goals, frontier_assignments=assignments)

    def plan(self, context):
        return self._planner.plan(context)
