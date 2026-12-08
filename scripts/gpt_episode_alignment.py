"""Attribute archived GPT decisions to episodes only when the logs force it.

The archive did not record an episode foreign key on API events. Treat stdout
as an ordered stream; allow all placements consistent with scene, accepted
detection class/step/agent, early stops, episode lengths and replanning slots.
This is a conservative necessary-condition model, *not* timestamp proximity.
No API key, request ID or completion text is exposed by the returned report.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
DETECT = re.compile(r"\[agent (\d+) step (\d+)\] detect (.+?) conf=")
SCENE = re.compile(r"\[fire_world\] FireScene\(scene=(\w+)")
STOP = re.compile(r"\[risk\] early stop: step=(\d+)")
MODEL = "gpt-4o-2024-08-06"
# Stride > (500 configured steps + 1) * 6 phases.
STRIDE = 4096


def _require(condition, msg):
    if not condition:
        raise ValueError(msg)


def _read(path):
    return json.loads(path.read_text())


def _jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


@lru_cache(maxsize=96)
def _goals(shard):
    # Habitat ObjectNavDatasetV1.from_json overwrites episode.episode_id
    # with str(i) on decoding a scene shard; raw episode IDs can repeat.
    with gzip.open(shard, 'rt') as stream:
        return [r['object_category'] for r in json.load(stream)['episodes']]


def _pos(ep, step, phase):
    return ep * STRIDE + (step + 1) * 6 + phase


def _ordered(slots, events, reverse=False, forbid=None):
    """Earliest (latest) feasible placement with optional episode/kind exclusion.

    Greedy is exact for ordered point placements: choosing an earlier available
    slot never removes a later continuation. Only repeated detections of the
    same agent/step may reuse their slot (more than one detection per image).
    """
    limit = float('inf') if reverse else -1
    result = []
    for line, tag in (reversed(events) if reverse else events):
        choices = slots[tag]
        equal = tag[0] == 'detect'
        if reverse:
            k = (bisect_right if equal else bisect_left)(choices, limit)-1
            if k >= 0 and forbid == (choices[k]//STRIDE,tag[0]):
                k = bisect_left(choices, forbid[0]*STRIDE)-1
            if k < 0: return None
        else:
            k = (bisect_left if equal else bisect_right)(choices, limit)
            if k < len(choices) and forbid == (choices[k]//STRIDE, tag[0]):
                k = bisect_left(choices, (forbid[0]+1)*STRIDE)
            if k >= len(choices): return None
        limit = choices[k]
        result.append(limit)
    return result[::-1] if reverse else result


def _inference(slots, events, n):
    lo, hi = _ordered(slots,events), _ordered(slots,events,True)
    _require(lo is not None and hi is not None, "no feasible whole-log episode alignment")
    possible, individually, decisions = Counter(), Counter(), defaultdict(list)
    for (line, tag), left, right in zip(events,lo,hi):
        kind=tag[0]
        if kind not in ('valid','fallback'): continue
        c=slots[tag]
        # Every eligible position between these endpoints can splice the
        # earliest feasible prefix and latest feasible suffix of this event.
        eps=[ep for ep in range(left//STRIDE, right//STRIDE+1)
             if bisect_left(c, max(left,ep*STRIDE)) < bisect_right(c, min(right,(ep+1)*STRIDE-1))]
        for ep in eps: possible[ep,kind]+=1
        if len(eps)==1: individually[eps[0],kind]+=1
        decisions[kind].append(dict(index=len(decisions[kind])+1,stdout_line=line,possible_episode_numbers=eps))
    output=[]
    for ep in range(1,n+1):
        row={'episode_number':ep}
        for kind in ('valid','fallback'):
            any_possible=bool(possible[ep,kind])
            forced = bool(individually[ep,kind]) or (any_possible and _ordered(slots,events,forbid=(ep,kind)) is None)
            row.update({f'possible_{kind}':any_possible, f'mandatory_{kind}':forced,
                        f'{kind}_calls_min_identified':individually[ep,kind],
                        f'{kind}_calls_possible':possible[ep,kind]})
        output.append(row)
    return output, decisions


def align_run(run_dir):
    """Return committed episode rows and redacted, traceable per-decision evidence.

    mandatory_valid && !possible_fallback is the certified clean set.
    valid_calls_min_identified counts uniquely assigned individual responses;
    mandatory_valid can also be proved by a whole-episode exclusion test.
    For interrupted runs, n+1 in decisions is a wildcard, not a scored episode.
    """
    run=Path(run_dir)
    manifest=_read(run/'manifest.json')
    status=_read(run/'status.json'); spec=manifest['run']
    _require(spec['global_planner']=='gpt' and spec['local_planner'] in ('fmm','astar','pointnav')
             and status.get('attempt',1)==1 and status['status'] in ('completed','interrupted'),
             "expected a supported single-attempt fire GPT archive")
    args=dict(zip(manifest['command'][2::2],manifest['command'][3::2]))
    step_period=int(args.get('--num_local_steps',25))
    _require(step_period>1 and int(args['--num_agents'])==2, "unsupported cadence/agent count")
    dataset=spec['dataset_id']
    shard_dir=ROOT/'data/datasets'/({'objectnav':'objectnav_hm3d_v2','person':'objectnav_hm3d_person_v1'}[dataset])/'val/content'
    metrics=run/'navigation/metrics'; cp=_read(metrics/'resume_state.json')
    rows=_jsonl(metrics/'episode_metrics.jsonl')
    n=len(rows)
    _require(cp['episodes_completed']==n and [r['episode_number'] for r in rows]==list(range(1,n+1)),
             'uncommitted or noncontiguous archived rows')
    tail=status['status']=='interrupted'
    _require((n<spec['episodes'])==tail,'unexpected committed count/status')
    lines=(run/'stdout.log').read_text(errors='replace').splitlines()
    records=_jsonl(run/'navigation/logs/gpt/gpt_response_status.jsonl')
    # A five-attempt API failure is one policy fallback, not five decisions.
    tokens=[]; retry=0
    for record in records:
        _require(record['model_requested']=='gpt-4o' and record['attempt']==retry+1,
                 'unexpected model or incomplete retry sequence')
        if record['outcome']=='valid':
            _require(record['model_returned']==MODEL, 'response not from historical GPT-4o')
            tokens.append(('valid', record['content'].strip())); retry=0
        else:
            _require(record['outcome']=='rate_limit' and record['error_code']=='credit_balance_exhausted',
                     'unrecognized historical failure')
            retry+=1
            if retry==record['max_attempts']:
                tokens.append(('fallback',None)); retry=0
    _require(retry==0,'incomplete API attempt group')
    events=[]; ncalls=0; nstops=0; nscenes=0
    for i,line in enumerate(lines):
        if (m:=SCENE.match(line)):
            tag=('scene',nscenes,m[1]); nscenes+=1
        elif (m:=STOP.match(line)):
            tag=('stop',nstops,int(m[1])); nstops+=1
        elif (m:=DETECT.match(line)):
            tag=('detect',int(m[1]),int(m[2]),m[3])
        elif line=='gpt-4o response:' or line.startswith('[gpt-fallback] '):
            valid=line=='gpt-4o response:'
            tag=('valid' if valid else 'fallback',)
            _require(ncalls<len(tokens) and tokens[ncalls][0]==tag[0], 'stdout/API decision order mismatch')
            if valid:
                raw=tokens[ncalls][1]
                _require('\n'.join(lines[i+1:i+2+raw.count('\n')]).strip()==raw,
                         'stdout/API response content mismatch')
            else:
                fb=json.loads(line.split(' ',1)[1])
                _require(fb['fallback_planner']=='co_ut' and fb['attempts']==5 and fb['reason']=='rate_limit',
                         'unsupported fallback type')
            ncalls+=1
        else:
            continue
        events.append((i+1,tag))
    _require(ncalls==len(tokens),'unmatched API decisions')
    slots=defaultdict(list); scenes=[]; stops=[]; data=[]
    for ep,r in enumerate(rows,1):
        scene=Path(r['scene_id']).name.split('.')[0]
        if not scenes or scenes[-1][0]!=scene: scenes.append((scene,ep))
        goal=_goals(shard_dir/(scene+'.json.gz'))[int(r['episode_id'])]
        count=int(r['metrics']['num_steps'])
        _require(0<count<=500 and count==r['metrics']['num_steps'], 'unsupported step count')
        if r['diagnostic']['early_stop']:stops.append((count-1,ep))
        data.append((ep,goal,count))
    # Permit all detections and all legal call times in the one possible
    # unfinished episode: those calls must not become evidence for earlier rows.
    if tail:data.append((n+1,None,500))
    obs_scenes=[e for _,e in events if e[0]=='scene']; obs_stops=[e for _,e in events if e[0]=='stop']
    _require(len(scenes)<=nscenes<=len(scenes)+int(tail) and len(stops)<=nstops<=len(stops)+int(tail),
             'impossible number of scene/stop anchors')
    for i,e in enumerate(obs_scenes):
        if i<len(scenes):
            scene,ep=scenes[i];_require(e[2]==scene,'scene order mismatch')
        else: ep=n+1
        slots[e]=[_pos(ep,-1,0)]
    for i,e in enumerate(obs_stops):
        if i<len(stops):
            s,ep=stops[i];_require(e[2]==s,'early-stop step mismatch')
        else: s,ep=e[2],n+1
        slots[e]=[_pos(ep,s,5)]
    det_tags=set(tag for _,tag in events if tag[0]=='detect')
    qq=[]
    for ep,goal,count in data:
        for tag in det_tags:
            _,agent,step,label=tag
            if (not goal or label==goal) and 0<=step<count and agent in (0,1):
                slots[tag].append(_pos(ep,step,agent+1))
        start,delta=(1,1) if spec['local_planner']=='pointnav' else (step_period-1,step_period)
        qq.extend(_pos(ep,s,3) for s in range(start,count,delta))
    slots[('valid',)]=slots[('fallback',)]=qq
    result,decisions=_inference(slots,events,n)
    return {'rows':result,'valid_decisions':decisions['valid'],'fallback_decisions':decisions['fallback'],
            'evidence':{'model_requested':'gpt-4o','model_returned':MODEL,'accepted':len(decisions['valid']),
            'fallback':len(decisions['fallback']),'api_attempts':len(records),'scene_anchors':nscenes,
            'early_stop_anchors':nstops,'committed_episodes':n,'uncommitted_wildcard_episode':n+1 if tail else None,
            'cadence':('any positive step (conservative on-demand PointNav replan)' if spec['local_planner']=='pointnav'
                       else f'step = {step_period}-1 mod {step_period}; empty frontier/goal detection may skip'),
            'sources':['main.py replanning and early-stop loop','utils/global_planners/gpt.py',
                       'agents/vlm_agents.py accepted detections','ObjectNavDatasetV1.from_json index renumbering',
                       'navigation/logs/gpt/gpt_response_status.jsonl','stdout.log','navigation/metrics/episode_metrics.jsonl',
                       'navigation/metrics/resume_state.json']}}
