#!/usr/bin/env python3
"""Run normal navigation with observation-only planner/action tracing.

Pass ordinary main.py arguments; require a fresh --dump_location, --nav_mode
gpt, --max_episodes 1 and an explicit step bound. Provider calls are real unless
--offline-response is supplied; that mode tests wiring only, not VLM reasoning.
"""
from pathlib import Path
import hashlib
import json
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    offline = '--offline-response' in sys.argv
    if offline:
        sys.argv.remove('--offline-response')
    import numpy as np
    from multiprocessing import Queue
    import habitat
    from arguments import get_args
    from utils import chat_utils
    from utils.global_planners.gpt import GPTGlobalPlanner
    from utils.global_planners.errors import GPTResponseError
    import main as navigation

    args = get_args()
    if args.nav_mode != 'gpt' or args.max_episodes != 1 or not args.max_episode_steps:
        raise ValueError('Require --nav_mode gpt --max_episodes 1 --max_episode_steps N')
    output = Path(args.dump_location).resolve()
    output.mkdir(parents=True, exist_ok=False)
    trace = output / 'validation'
    trace.mkdir()
    plan_original = GPTGlobalPlanner.plan
    chat_original = chat_utils.chat_with_gpt4v
    images_original = chat_utils.get_all_candidate_maps
    step_original = habitat.Env.step
    plans, steps = [], []
    current = {}

    def append(path, value):
        with path.open('a') as handle:
            handle.write(json.dumps(value, ensure_ascii=False) + '\n')

    def images(*a, **kw):
        result = images_original(*a, **kw)
        folder = trace / f"plan_{current['index']:03d}"
        folder.mkdir(exist_ok=True)
        for i, buffer in enumerate(result):
            (folder / f'frontier_{i}.jpg').write_bytes(buffer.getvalue())
        current['image_count'] = len(result)
        return result

    def chat(*a, **kw):
        if offline:
            from src.vlm.codex_client import validate_assignment
            frontiers = [f'frontier_{i}' for i in range(kw['num_frontiers'])]
            result = {f'robot_{i}':frontiers[i % len(frontiers)] for i in range(kw['num_agents'])}
            result['reason'] = 'Offline wiring test: deterministic mock assignment, no model reasoning'
            validate_assignment(result, kw['num_agents'], frontiers)
            current.update(source='mock_response', decision=result)
            return result
        current['provider_attempted'] = True
        try:
            result = chat_original(*a, **kw)
        except GPTResponseError as error:
            current.update(source='co_ut_fallback', error_reason=error.reason)
            raise
        current.update(source='vlm', decision=result)
        return result

    def plan(self, context):
        current.clear()
        current.update(index=len(plans), step=int(context.navigation_step),
                       frontier_count=len(context.target_points), provider_attempted=False,
                       source='initial_random' if context.local_step <= 0 else 'no_frontier_random')
        started = time.monotonic()
        result = plan_original(self, context)
        current.update(seconds=time.monotonic()-started, goal_points=result.goal_points,
                       assignments=result.frontier_assignments,
                       candidate_points=context.target_points, agent_cells=context.agent_cells)
        for robot, frontier in result.frontier_assignments.items():
            if frontier is not None:
                assert list(result.goal_points[robot]) == list(context.target_points[frontier])
        row = json.loads(json.dumps(current))
        plans.append(row)
        append(trace / 'plans.jsonl', row)
        np.savez_compressed(trace / f"context_{row['index']:03d}.npz",
                            obstacle=context.obstacle_map, explored=context.explored_map,
                            top_view=context.top_view_map, edges=context.target_edge_map)
        print('[planner-validation] ' + json.dumps(row), flush=True)
        return result

    def step(env, actions, *a, **kw):
        before = np.array([env.sim.get_agent_state(i).position for i in range(args.num_agents)])
        result = step_original(env, actions, *a, **kw)
        after = np.array([env.sim.get_agent_state(i).position for i in range(args.num_agents)])
        row = dict(step=len(steps), positions_before=before.tolist(), positions_after=after.tolist(),
                   displacement_m=np.linalg.norm(after-before, axis=1).tolist(),
                   latest_plan=len(plans)-1)
        # Habitat accepts nested action dictionaries; preserve numeric scalars.
        row['actions'] = json.loads(json.dumps(actions, default=lambda v: v.item()))
        steps.append(row)
        append(trace / 'steps.jsonl', row)
        return result

    started = time.monotonic()
    with patch.object(GPTGlobalPlanner, 'plan', plan), \
         patch.object(chat_utils, 'chat_with_gpt4v', chat), \
         patch.object(chat_utils, 'get_all_candidate_maps', images), \
         patch.object(habitat.Env, 'step', step):
        metrics = navigation.main(args, Queue(), Queue())
    active = {p['index'] for p in plans if p['source'] == 'vlm'}
    vlm_steps = [s for s in steps if s['latest_plan'] in active]
    mock_active = {p['index'] for p in plans if p['source'] == 'mock_response'}
    mock_steps = [s for s in steps if s['latest_plan'] in mock_active]
    sources = ['main.py', 'utils/global_planners/gpt.py', 'utils/chat_utils.py',
               'src/vlm/compatible_api.py', 'scripts/validate_vlm_global_planner.py']
    report = dict(completed=True, offline_response=offline, model=args.vlm_model, backend=args.vlm_backend,
                  api_mode=args.vlm_api_mode, base_url=args.vlm_base_url,
                  max_episode_steps=args.max_episode_steps, num_local_steps=args.num_local_steps,
                  steps=len(steps), seconds=time.monotonic()-started,
                  vlm_decisions=len(active), fallback_decisions=sum(p['source']=='co_ut_fallback' for p in plans),
                  mock_decisions=len(mock_active), executed_steps_after_mock=len(mock_steps),
                  movement_after_mock_m=np.sum([s['displacement_m'] for s in mock_steps],axis=0).tolist() if mock_steps else [],
                  executed_steps_after_vlm=len(vlm_steps),
                  movement_after_vlm_m=np.sum([s['displacement_m'] for s in vlm_steps],axis=0).tolist() if vlm_steps else [],
                  metrics=metrics, source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
                  limitation='Short functional smoke; not navigation quality or semantic-only perception validation')
    (trace / 'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print('[validation-summary] ' + json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
