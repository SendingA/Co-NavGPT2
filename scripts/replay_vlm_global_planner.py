#!/usr/bin/env python3
"""Replay a frozen map through the real planner with in-memory HTTP responses.

No external requests, GPU, or simulator. This checks integration, not reasoning.
"""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    opts = parser.parse_args()
    opts.output.mkdir(parents=True, exist_ok=False)
    # chat_utils imports the normal navigation CLI at module load.
    sys.argv = [sys.argv[0], '--nav_mode', 'gpt', '--dump_location', str(opts.output)]
    import httpx
    import numpy as np
    from PIL import Image
    from utils import chat_utils
    from utils.global_planners import GlobalPlannerContext, create_global_planner
    from src.vlm import compatible_api

    meta = json.loads((opts.snapshot / 'metadata.json').read_text())
    with np.load(opts.snapshot / 'paired_arrays.npz') as values:
        arrays = {k:values[k].copy() for k in values.files}
    h = arrays['obstacle'].shape[0]
    context = GlobalPlannerContext(
        target_score=[f['component_cells'] for f in meta['frontiers']],
        target_edge_map=arrays['edges'], target_points=[f['cell'] for f in meta['frontiers']],
        poses=[[col,h-row-1,0.] for row,col in meta['agent_cells']],
        agent_cells=meta['agent_cells'], obstacle_map=arrays['obstacle'],
        explored_map=arrays['explored'], top_view_map=arrays['texture'],
        goal_name=meta['goal_category'], local_step=meta['step'],
        navigation_step=meta['step'], num_agents=len(meta['agent_cells']))
    backend = create_global_planner('gpt')
    # Force the compatible adapter in memory; production files are untouched.
    chat_utils.args.vlm_backend = 'compatible'
    expected = {f'robot_{i}':f'frontier_{i}' for i in range(context.num_agents)}
    expected['reason'] = 'Deterministic local fixture, not a VLM decision'
    original_client = compatible_api.create_client
    records = []

    for scenario in ('valid', 'invalid_frontier', 'http_400'):
        captures = []

        def handle(request):
            body = json.loads(request.content)
            assert request.url.path == '/v1/responses'
            images = [p for m in body['input'] for p in m['content']
                      if isinstance(p,dict) and p.get('type') == 'input_image']
            assert len(images) == len(context.target_points)
            for i, part in enumerate(images):
                raw = base64.b64decode(part['image_url'].split(',',1)[1])
                with Image.open(BytesIO(raw)) as im:
                    assert im.size == (h,h)
                    im.verify()
                if scenario == 'valid':
                    (opts.output / f'frontier_{i}.jpg').write_bytes(raw)
            captures.append({'images':len(images),'model':body['model'], 'path':request.url.path})
            if scenario == 'http_400':
                return httpx.Response(400,json={'error':{'message':'local simulated failure'}})
            decision = dict(expected)
            if scenario == 'invalid_frontier':decision['robot_0']='frontier_999'
            return httpx.Response(200,json={
                'id':'resp_local_fixture','object':'response','created_at':1,
                'status':'completed','model':body['model'],
                'output':[{'type':'message','id':'msg_local','role':'assistant','status':'completed',
                           'content':[{'type':'output_text','text':json.dumps(decision),'annotations':[]}]}]})

        def local_client(config, *, transport=None):
            return original_client(config,transport=httpx.MockTransport(handle))

        # Dummy key is used even in local SDK serialization; real key is never read.
        with patch.object(compatible_api,'create_client',local_client), \
             patch.object(compatible_api,'read_api_key',lambda name:'local-test-key'):
            result = backend.plan(context)
        assert len(captures)==1
        for i,frontier in result.frontier_assignments.items():
            assert result.goal_points[i] == context.target_points[frontier]
        if scenario == 'valid':
            assert result.frontier_assignments == {i:i for i in range(context.num_agents)}
        else:
            # GPT's fallback is the bare CostUtilityGlobalPlanner, not team wrapper.
            from utils.global_planners.co_ut import CostUtilityGlobalPlanner
            assert result == CostUtilityGlobalPlanner().plan(context)
        records.append(dict(scenario=scenario,request=captures[0],
                            assignments=result.frontier_assignments,goal_points=result.goal_points,
                            source='mock_http_response' if scenario=='valid' else 'co_ut_fallback'))
    summary={'passed':True,'external_requests':0,'simulator_steps':0,
             'snapshot':str(opts.snapshot),'frontiers':len(context.target_points),
             'num_agents':context.num_agents,'cases':records,
             'limitation':'In-memory HTTP fixture; no real VLM inference or robot movement'}
    (opts.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
