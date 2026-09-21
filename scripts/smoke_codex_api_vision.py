#!/usr/bin/env python3
"""Live tests using only generated geometric diagrams, never dataset images."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    opts=parser.parse_args()
    opts.output.mkdir(parents=True,exist_ok=False)
    from PIL import Image,ImageDraw,ImageFont
    from src.vlm.codex_api import request_assignment
    from src.vlm.codex_client import image_data_url
    from src.vlm.compatible_api import APIConfig,load_vlm_settings
    settings=load_vlm_settings()
    if settings['backend']!='codex_api':raise ValueError('Select codex_api in configs/vlm.json')
    config=APIConfig.from_file()
    font=ImageFont.load_default(28)
    rows=[]
    for swap in (False,True):
        canvas=Image.new('RGB',(640,320),'white');draw=ImageDraw.Draw(canvas)
        for index in (0,1):
            x=index*320
            draw.rectangle((x+10,10,x+310,310),outline='black',width=3)
            draw.text((x+120,25),f'F{index}',font=font,fill='black')
            triangle=(index==int(swap))
            if triangle:draw.polygon([(x+160,90),(x+80,250),(x+240,250)],fill='red')
            else:draw.ellipse((x+85,100,x+235,250),fill='blue')
        path=opts.output/f'synthetic_swap_{int(swap)}.png';canvas.save(path)
        result=request_assignment([{'role':'user','content':[
            {'type':'text','text':'Inspect the attached diagram. Assign robot_0 to the frontier card containing the red triangle, and robot_1 to the card containing the blue circle. Base your answer on the picture. Give a short reason.'},
            {'type':'image_url','image_url':{'url':image_data_url(path)}}]}],
            config=config,num_agents=2,frontier_ids=['F0','F1'])
        expected={'robot_0':f'F{int(swap)}','robot_1':f'F{1-int(swap)}'}
        passed=all(result['decision'][k]==v for k,v in expected.items())
        row=dict(swap=swap,expected=expected,passed=passed,result=result)
        (opts.output/f'trial_{int(swap)}.json').write_text(json.dumps(row,indent=2)+'\n')
        rows.append(row)
        if not passed:raise RuntimeError('Live visual assignment failed the swapped-image control')

    # Exercise production candidate rendering -> actual backend -> global goals.
    sys.argv=[sys.argv[0],'--nav_mode','gpt','--dump_location',str(opts.output/'planner')]
    import numpy as np
    from utils.global_planners import GlobalPlannerContext,create_global_planner
    shape=(480,480);edges=np.zeros(shape,np.int32)
    edges[150:165,80:110]=1;edges[315:330,370:400]=2
    context=GlobalPlannerContext(target_score=[30.,30.],target_edge_map=edges,
        target_points=[[157,95],[322,385]],poses=[[95,322,0.],[385,157,0.]],
        agent_cells=[[160,95],[320,385]],obstacle_map=np.zeros(shape),
        explored_map=np.ones(shape),top_view_map=np.full((*shape,3),220,np.uint8),
        goal_name='chair',local_step=24,navigation_step=24,num_agents=2)
    plan=create_global_planner('gpt').plan(context)
    status=opts.output/'planner/logs/gpt/gpt_response_status.jsonl'
    events=[json.loads(line) for line in status.read_text().splitlines()]
    assert len(events)==1 and events[0]['outcome']=='valid' and events[0]['backend']=='codex_api'
    for robot,frontier in plan.frontier_assignments.items():
        assert plan.goal_points[robot]==context.target_points[frontier]
    summary=dict(passed=True,synthetic_visual_trials=2,swapped_image_control=True,
        production_planner_live_success=True,co_ut_fallback=False,
        plan={'assignments':plan.frontier_assignments,'goal_points':plan.goal_points},
        model=config.resolved_model(),backend=settings['backend'],
        real_dataset_images_sent=0,simulator_steps=0,
        limitation='Synthetic visual/function test, not navigation quality or real-scene evaluation')
    (opts.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
