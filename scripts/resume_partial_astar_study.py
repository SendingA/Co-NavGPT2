"""Resume only the interrupted eight A* cells from the August dual-module matrix."""
import argparse
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import run_baseline_benchmarks as bench

ROOT = bench.PROJECT_ROOT
STUDY = ROOT / 'outputs/benchmarks/multimodal_oracle_a4_t025_hard_objectnav_person_4global_2local_200ep_s1_20260831'
OUT = STUDY / 'reports/astar_resume_20261123'
READ = lambda path: json.loads(path.read_text())
TAG = 'fireworld-risk-v4'
HIST = {'person': {'nearest':124,'co_ut':128,'random':167,'fill':121},
        'objectnav': {'nearest':123,'co_ut':161,'random':194,'fill':163}}
CAPTURE = ('episode_metrics.jsonl','resume_state.json')


def discover():
    study = READ(STUDY/'study_manifest.json')
    targets = [bench.parse_run_id(i) for i in study['run_ids'] if '__L-astar__' in i]
    assert len(targets)==8
    pre, warnings = bench.preflight(targets, python_executable=study['preflight']['python'],
        pointnav_checkpoint=None, rl_checkpoint=None, dry_run=False)
    for key in ('datasets','fire_assets'):
        if pre[key] != study['preflight'][key]:
            raise ValueError('archived input mismatch: '+key)
    jobs=[]
    for run in targets:
        assert run.seed==1 and run.episodes==200 and run.condition=='fire-oracle'
        oldn=HIST[run.dataset_id][run.global_planner]
        d=STUDY/'runs'/run.run_id
        mf=READ(d/'manifest.json')
        if mf['fingerprint']!=bench._stable_hash({k:v for k,v in mf.items() if k!='fingerprint'}):
            raise ValueError('run manifest mismatch: '+run.run_id)
        ck=READ(d/'navigation/metrics/resume_state.json')
        if not(oldn<=ck['episodes_completed']<=200 and ck['episodes_planned']==200
               and ck['metric_contract']==TAG and ck['precision']=='exact'):
            raise ValueError('invalid checkpoint: '+run.run_id)
        records=[json.loads(x) for x in (d/'navigation/metrics/episode_metrics.jsonl').read_text().splitlines()]
        n=ck['episodes_completed']
        # main.py appends the row before atomically replacing its checkpoint.
        # Following an interruption only that one ordered trailing row can be
        # uncommitted; the evaluator itself trims it after validating the prefix.
        if len(records)==n+1 and n<200 and records[-1]['episode_number']==n+1 and (OUT/'prefix'/run.run_id/'resume_state.json').is_file():
            records=records[:n]
        if (len(records)!=n or [r['episode_number'] for r in records]!=list(range(1,n+1))
            or len({(r['scene_id'],r['episode_id']) for r in records})!=n
            or (records[-1]['scene_id'],str(records[-1]['episode_id']))!=(ck['last_scene_id'],ck['last_episode_id'])):
            raise ValueError('invalid episode prefix: '+run.run_id)
        dest=OUT/'prefix'/run.run_id
        if not (dest/'resume_state.json').exists():
            if n!=oldn: raise ValueError('original prefix not archived: '+run.run_id)
            dest.mkdir(parents=True,exist_ok=True)
            for name in CAPTURE:
                shutil.copy2(d/'navigation/metrics'/name,dest/name)
            for name in ('status.json','manifest.json'):
                shutil.copy2(d/name,dest/name)
        orig=[json.loads(x) for x in (dest/'episode_metrics.jsonl').read_text().splitlines()]
        if len(orig)!=oldn or orig!=records[:oldn]:
            raise ValueError('historical checkpoint modified: '+run.run_id)
        if n==200 and READ(d/'status.json')['status']!='completed':
            raise ValueError('200 receipts but no terminal launcher status: '+run.run_id)
        jobs.append((run,n))
    return study, jobs


def worker(run_id):
    run=bench.parse_run_id(run_id)
    assert run.global_planner in HIST[run.dataset_id] and run.local_planner=='astar'
    d=STUDY/'runs'/run_id
    with (OUT/(run_id+'.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=READ(d/'manifest.json')
        if bench._resume_candidate(run,d) is None:
            raise ValueError('No partial checkpoint; refusing to start over')
        result=bench.execute_run(run,d,manifest['command'],force=False)
        return 0 if result['status']=='completed' else 1


def controller(gpus, prepare):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'controller.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        study,jobs=discover()
        if prepare:
            print([(r.run_id,n) for r,n in jobs],flush=True)
            return 0
        env=dict(os.environ, OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 NUMEXPR_NUM_THREADS='1',MAGNUM_LOG='quiet',HABITAT_SIM_LOG='quiet',
                 PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                 CONAV_NAV_CONFIG_DIR=str(ROOT/'configs'), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                 __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
        python=study['preflight']['python']
        env['CONDA_PREFIX']=str(Path(python).parents[1])
        env['PATH']=str(Path(python).parent)+os.pathsep+env['PATH']
        # Shortest ObjectNav and longest PersonNav give an early end-to-end check.
        priority={'person/fill':0,'objectnav/random':1,'objectnav/nearest':2,'person/nearest':3,'person/co_ut':4}
        queue=deque(sorted((r for r,n in jobs if n<200),
            key=lambda r:priority.get(r.dataset_id+'/'+r.global_planner,5)))
        active={}; failed={}; completed=[]
        os.nice(5)
        while queue or active:
            for gpu in gpus:
                if gpu not in active and queue:
                    run=queue.popleft()
                    with (OUT/(run.run_id+'.worker.stderr.log')).open('a') as sink:
                        proc=subprocess.Popen([python,__file__,'--worker',run.run_id],cwd=ROOT,
                            env={**env,'CUDA_VISIBLE_DEVICES':str(gpu)},stdout=subprocess.DEVNULL,stderr=sink)
                    active[gpu]=(run,proc)
                    print(bench._now(),'started',gpu,proc.pid,run.run_id,flush=True)
            for gpu,(run,proc) in list(active.items()):
                code=proc.poll()
                if code is not None:
                    del active[gpu]
                    if code: failed[run.run_id]=code
                    else: completed.append(run.run_id)
                    print(bench._now(),'exit',code,run.run_id,flush=True)
            progress={r.run_id:READ(STUDY/'runs'/r.run_id/'navigation/metrics/resume_state.json')['episodes_completed']
                      for r,_ in jobs}
            bench._write_json(OUT/'progress.json',dict(updated_at=bench._now(),target_per_cell=200,
                initial_completed=1181,current_total=sum(progress.values()),episodes=progress,
                active={r.run_id:{'gpu':g,'worker_pid':p.pid} for g,(r,p) in active.items()},
                queued=[r.run_id for r in queue],failed=failed))
            if active or queue: time.sleep(20)
        master=[bench.parse_run_id(i) for i in study['run_ids']]
        bench._write_completeness(STUDY,master,bench._existing_results(STUDY,master))
        if failed: return 1
        result=subprocess.run([python,str(ROOT/'scripts/audit_partial_astar_completion.py'),'--export-final'],cwd=ROOT)
        return result.returncode


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--prepare',action='store_true')
    args.add_argument('--worker')
    args.add_argument('--gpus',nargs='+',type=int,default=[2,3,4,5,6])
    a=args.parse_args()
    if len(set(a.gpus))!=len(a.gpus) or min(a.gpus)<0: args.error('use distinct GPU indices')
    sys.exit(worker(a.worker) if a.worker else controller(a.gpus,a.prepare))
