"""Summarize only checkpointed episodes provably containing valid GPT-4o and no API fallback."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from report_full_dual_module import ROOT, METRICS, severe_by_episode, summary, write_csv
from risk_metric_adjustments import RISK_ADJUSTMENT_NOTE
from summarize_fire_combinations import audit_run
from run_baseline_benchmarks import _dataset_sha256
from gpt_episode_alignment import align_run

DEST = ROOT/'outputs/gpt4o_verified_episodes_20261125'
dataset_hash = lru_cache(maxsize=None)(_dataset_sha256)


def classify(r):
    v, f = r['mandatory_valid'], r['mandatory_fallback']
    pv, pf = r['possible_valid'], r['possible_fallback']
    if not ((not v or pv) and (not f or pf)):
        raise ValueError('Invalid event bounds')
    if v and not pf: return 'confirmed_valid_no_fallback'
    if v and f: return 'confirmed_mixed'
    if not pv and not pf: return 'no_logged_gpt_or_fallback'
    if not pv: return 'no_possible_valid_gpt'
    return 'insufficient_attribution'


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def gather():
    scores, confidence, inputs = [], [], []
    for run in sorted((ROOT/'outputs/benchmarks').glob('*/runs/*__G-gpt__*')):
        if not (run/'manifest.json').is_file(): continue
        manifest=json.loads((run/'manifest.json').read_text())
        if not manifest['condition'].startswith('fire-'): continue
        full, rows, _ = audit_run(run/'manifest.json')
        policy = {key: full[key] for key in ('risk_enabled', 'risk_source')}
        label=dict(modules={'dual_module_main':'on_oracle','no_modules_control':'off'}[full['cohort']],
                   dataset=full['dataset'],global_planner='gpt-4o',local_planner=full['local_planner'])
        historical=json.loads((run.parents[1]/'study_manifest.json').read_text())['preflight']['datasets'][full['dataset']]
        if dataset_hash(Path(historical['resolved_data_path']))!=historical['sha256']:
            raise ValueError('episode reference data differ from historical run')
        if int(full['num_agents'])!=2: raise ValueError('unexpected denominator for SHER')
        status=json.loads((run/'status.json').read_text())
        severe_by_episode(run,status,rows)
        for m,x in summary(rows, **policy).items():
            if m in METRICS and not math.isclose(x,full[m],abs_tol=1e-9):
                raise ValueError('full-run baseline failed: '+m)
        result=align_run(run)
        per=result['rows']
        if len(rows)!=len(per) or [r['episode_number'] for r in per]!=[r['episode_number'] for r in rows]:
            raise ValueError('unaligned episode lists')
        calls=run/'navigation/logs/gpt/gpt_response_status.jsonl'
        valid=[r for r in read_jsonl(calls) if r.get('outcome')=='valid']
        if (len(valid)!=full['gpt_valid_responses'] or not valid or
            len({r['response_id'] for r in valid})!=len(valid) or
            not all(r['model_requested']=='gpt-4o' and r['model_returned']=='gpt-4o-2024-08-06' for r in valid)):
            raise ValueError('unverified response source')
        chosen=[]; statuses=Counter()
        for rec, linkage in zip(rows,per):
            tag=classify(linkage); statuses[tag]+=1
            if tag=='confirmed_valid_no_fallback':
                chosen.append(rec)
            confidence.append(dict(**label,episode_number=rec['episode_number'],episode_id=rec['episode_id'],
                 scene=Path(rec['scene_id']).name,fire_plan_id=rec['fire_plan_id'],classification=tag,
                 mandatory_valid=linkage['mandatory_valid'],possible_valid=linkage['possible_valid'],
                 mandatory_fallback=linkage['mandatory_fallback'],possible_fallback=linkage['possible_fallback'],
                 nav_success=int(rec['metrics']['success']),dtg_m=rec['metrics']['distance_to_goal'],
                 spl=rec['metrics']['spl'],ns=rec['metrics']['num_steps'],
                 che_per_step=rec['metrics']['risk/che_per_step'],severe_agent_steps=rec['agent_hits']))
        selected_numbers={r['episode_number'] for r in chosen}
        links=[set(v['possible_episode_numbers']) for v in result['valid_decisions']]
        if len(links)!=len(valid) or not all(links):
            raise ValueError('incomplete attributed call list')
        scores.append(dict(**label,committed_run_n=len(rows),run_target=full['episodes_requested'],
                  valid_responses_in_run_log=len(valid),valid_calls_guaranteed_in_subset=sum(s<=selected_numbers for s in links),
                  valid_calls_possibly_in_subset=sum(bool(s&selected_numbers) for s in links),
                  **summary(chosen, **policy),eligible_scene_count=len({r['scene_id'] for r in chosen})))
        files=[run/'manifest.json',run/'stdout.log',run/'status.json',calls,
               run/'navigation/metrics/episode_metrics.jsonl',run/'navigation/metrics/resume_state.json']
        inputs.append(dict(**label,dataset_sha256=historical['sha256'],classification_counts=dict(statuses),alignment=result['evidence'],
                     valid_decisions=result['valid_decisions'],
                     sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
    return scores,confidence,inputs


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=DEST)
    ap.add_argument('--audit-only',action='store_true')
    opts=ap.parse_args()
    scores,rows,inputs=gather()
    print('modules dataset local_planner committed_run_n n successes', *METRICS,
          'ahe_step_pct_adjusted sher_10k_adjusted')
    for r in scores: print(r['modules'],r['dataset'],r['local_planner'],
        r['committed_run_n'],r['n'],r['successes'],
        *(round(r[k],5) for k in (*METRICS, 'ahe_step_pct_adjusted', 'sher_10k_adjusted')))
    if opts.audit_only: return
    dest=opts.output.resolve()
    if dest.exists(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        directory=Path(tmp)/dest.name;directory.mkdir()
        write_csv(directory/'metrics.csv',scores)
        write_csv(directory/'confirmed_episodes.csv',[r for r in rows if r['classification']=='confirmed_valid_no_fallback'])
        write_csv(directory/'episode_attribution.csv',rows)
        call_rows=[]
        for meta in inputs:
            for v in meta.pop('valid_decisions'):
                call_rows.append(dict(modules=meta['modules'],dataset=meta['dataset'],local_planner=meta['local_planner'],
                         valid_reply_index=v['index'],stdout_line=v['stdout_line'],
                         possible_episode_numbers=';'.join(str(n) for n in v['possible_episode_numbers'])))
        write_csv(directory/'valid_call_attribution.csv',call_rows)
        evidence={'unit':'completed navigation episode, not an API response or a navigation success',
                  'eligibility':'At least one validated GPT-4o reply in every admissible event alignment and no possible logged GPT-to-Co-UT fallback in that episode. Rule-only or local decisions can still occur.',
                  'scope':'one seed; subsets selected by call success and observability, not unbiased full-run benchmarks. Absence of mandatory_valid does not necessarily mean no valid call. A partial run can have calls after its last committed episode.',
                  'risk_metrics':'AHE% = 100*sum(num_steps*che_per_step)/sum(num_steps); SHER@10k = 10000*sum(severe_agent_steps)/(2*sum(num_steps)).',
                  'adjusted_risk_metrics':RISK_ADJUSTMENT_NOTE,
                  'runs':inputs}
        (directory/'audit.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        directory.rename(dest)


if __name__=='__main__': main()
