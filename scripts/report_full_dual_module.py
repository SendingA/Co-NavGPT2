"""Rebuild the final dual-module tables without altering any benchmark run."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import tempfile
from itertools import product
from pathlib import Path

from audit_partial_astar_completion import STUDY, ROOT, check, committed, count_segment, read, validate
from risk_metric_adjustments import RISK_ADJUSTMENT_NOTE, adjusted_risk_metrics
from summarize_fire_combinations import EVENT, METRICS, audit_run, metric_summary

LIVE = STUDY / 'reports/astar_resume_20261123/dual_module_matrix.csv'
OLD = ROOT / 'outputs/fire_combination_results_20261102/all_fire_runs.csv'
OUT = ROOT / 'outputs/fire_combination_results_20261124'
DATASETS = ('objectnav', 'person')
GLOBALS = ('nearest', 'co_ut', 'fill', 'random', 'gpt')
LOCALS = ('fmm', 'astar', 'pointnav')
# The manifest of every run admitted below is checked against this policy.
DUAL_POLICY = dict(risk_enabled=1, risk_source='oracle')
NOTES = [
    ('主表范围', '2 台机器人，seed=1；multi_origin / medium 火灾；按步推进。多模态开启指 clean depth 与热像辅助感知，不代表已验证独立雷达融合。'),
    ('风险配置', '风险开启、oracle 真值（非 sensed），α=4，frontier tolerance=0.25，硬约束开启，flame safety distance=0 m。指标契约 fireworld-risk-v4。'),
    ('样本与覆盖', '两种任务 × 五种全局 × 三种局部共 30 格。24 格有效，各 200 回合。4800 是方法运行次数，不是 4800 个独立场景。'),
    ('GPT', '两格 GPT + FMM 因大量 Co-UT 回退而排除；另四格未跑。覆盖表不把未运行或有回退的组合当成零分或纯 GPT 结果。'),
    ('SR / SPL / DTG / NS', 'SR = 成功率（%），SPL = 成功率按路径效率加权，越高越好；DTG = 终点距目标（米）；NS = 每回合平均联合动作步数，提前失败也可使其变小。'),
    ('AHE（%）', '100 × Σ(回合平均风险暴露 × 回合联合步数) / Σ联合步数，越低越好。历史 AHE-macro 为回合等权，不与此列互换。'),
    ('SHER / 10k', '10000 × 严重风险机器人步数 / (机器人数 × 总联合步数)。按逐次运行日志确认涉及的机器人和步数；越低越好。'),
    ('调整后的风险指标', RISK_ADJUSTMENT_NOTE),
    ('共同回合', '按场景、episode ID、火灾计划 ID 取同一数据集全部 12 种有效组合的交集，再重算六项指标。不换掉 200 回合主表，不代表显著性检验。'),
    ('按局部方法汇总', '每个数据集/局部规划器汇总四种非 GPT 全局方法的全部 800 次运行；AHE、SHER 汇总分子分母后重算。'),
    ('附表', '不同机器人数量的明确双模块结果单列。感知开关仅可由历史默认值推断的实验、不同风险参数或旧契约的记录仅供追溯，不混入主表。'),
]


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        w.writeheader()
        w.writerows(rows)


def severe_by_episode(run, status, rows):
    history = run / 'status_history.jsonl'
    attempts = [json.loads(x) for x in history.read_text().splitlines() if x.strip()] if history.exists() else []
    attempts.append(status)
    check([a['attempt'] for a in attempts] == list(range(1, status['attempt'] + 1)), 'attempt history gap')
    starts = [(a.get('resume') or {}).get('start_episode', 1) for a in attempts]
    check(starts[0] == 1 and starts == sorted(starts) and max(starts)<=len(rows)+1, 'incorrect resume boundaries')
    for i, (a, start, end) in enumerate(zip(attempts, starts, starts[1:] + [len(rows)+1])):
        log = run / ('stdout.log' if i+1 == len(attempts) else f"attempts/attempt_{a['attempt']:02d}_stdout.log")
        events = [(int(m[1]), ast.literal_eval(m[2])) for m in EVENT.finditer(log.read_text(errors='replace'))]
        segment = rows[start-1:end-1]
        count_segment(events, segment, 2, a['status'] != 'completed')
        for r in segment:
            r['agent_hits'] = 0
        for (_, agents), r in zip(events, (r for r in segment if r['diagnostic']['early_stop'])):
            r['agent_hits'] = len(agents)


def summary(records, *, risk_enabled, risk_source, **labels):
    m = metric_summary(records)
    check(all(r['metrics']['success'] in (0, 1) for r in records), 'nonbinary success')
    hits = sum(r['agent_hits'] for r in records)
    raw = dict(**labels, n=len(records), successes=int(sum(r['metrics']['success'] for r in records)),
               **{k:m[k] for k in METRICS if k != 'sher_10k'},
               ahe_episode_macro_pct=m['ahe_episode_macro_pct'],
               sher_10k=1e4*hits/(2*m['total_joint_steps']), critical_agent_steps=hits,
               total_joint_steps=int(m['total_joint_steps']))
    return {**raw, **adjusted_risk_metrics(raw, risk_enabled=risk_enabled, risk_source=risk_source)}


def gather():
    full = read_csv(LIVE)
    key = lambda r:(r['dataset'],r['global_planner'],r['local_planner'])
    check(len(full)==30 and set(map(key,full))==set(product(DATASETS,GLOBALS,LOCALS)), 'matrix shape changed')
    cover, valid, episodes = [], [], {}
    for r in full:
        d,g,l = key(r)
        lab = dict(dataset=d,global_planner=g,local_planner=l)
        n = int(r['episodes_completed'])
        st = r['validity']
        if st == 'no_recorded_run':
            check(g=='gpt' and l in ('astar','pointnav') and not n and not r['manifest_path'], 'invalid missing cell')
            msg = '未运行，无实测指标'
        elif st == 'gpt_fallback_contaminated':
            check(g=='gpt' and l=='fmm' and n==200, 'wrong GPT exclusion')
            fresh, _, _ = audit_run(ROOT/r['manifest_path'])
            check(fresh['validity']==st and all(int(r[k])==fresh[k] for k in
                  ('gpt_valid_responses','gpt_fallback_count','episodes_completed')), 'GPT log mismatch')
            msg = '存在 Co-UT 回退，不作为纯 GPT 结果'
        else:
            check(st=='v4_observed' and r['completion']=='complete' and g!='gpt' and n==200, 'invalid main cell')
            run = ROOT/r['run_dir']
            man, status = read(run/'manifest.json'), read(run/'status.json')
            args = dict(zip(man['command'][2::2],man['command'][3::2]))
            expected = dict(depth_use_clean='1',use_thermal_perception='1',
                    risk_enabled=str(DUAL_POLICY['risk_enabled']),risk_source=DUAL_POLICY['risk_source'],
                    seed='1',num_agents='2',fire_world='1',fire_world_fire_type='multi_origin',fire_world_intensity='medium',
                    fire_clock_mode='step',risk_hard_constraints_enabled='1',nav_mode=g,local_planner=l,max_episodes='200')
            check(all(args.get('--'+k)==v for k,v in expected.items()) and
                  [float(args['--'+k]) for k in ('risk_alpha','risk_frontier_value_tolerance','risk_flame_safety_distance_m')]
                  == [4,.25,0], 'manifest configuration mismatch')
            check(status['status']=='completed' and status['return_code']==0, 'nonfinal status')
            study = read(run.parents[1]/'study_manifest.json')
            rows = committed(ROOT/r['episode_records_path'], n, final=True)
            validate(read(ROOT/r['checkpoint_path']), rows, study['preflight']['fire_assets']['plans'])
            severe_by_episode(run, status, rows)
            result = summary(rows, **DUAL_POLICY, **lab)
            check(all(math.isclose(float(r[k]),result[k],rel_tol=1e-12,abs_tol=1e-11) for k in
                      (*METRICS,'total_joint_steps','critical_agent_steps')), 'six-metric audit mismatch')
            episodes[d,g,l] = rows
            valid.append(dict(**result,manifest_path=r['manifest_path']))
            msg = '有效，已核验 200 回合'
        cover.append(dict(**lab,n=n,status=st,gpt_valid_responses=r['gpt_valid_responses'] if g=='gpt' else '',
                          gpt_fallback_count=r['gpt_fallback_count'] if g=='gpt' else '',reason=msg))
    def identity(r): return Path(r['scene_id']).name, str(r['episode_id']), r['fire_plan_id']
    pooled, matched, overlap = [], [], []
    for d in DATASETS:
        subset = {k:v for k,v in episodes.items() if k[0]==d}
        sets = [{identity(row) for row in v} for v in subset.values()]
        common = set.intersection(*sets)
        overlap.append(dict(dataset=d,n_cells=len(sets),per_cell=200,common=len(common),union=len(set.union(*sets))))
        for (_,g,l), rows in subset.items():
            picked = [r for r in rows if identity(r) in common]
            check(len(picked)==len(common),'nonunique matched set')
            matched.append(summary(picked,**DUAL_POLICY,dataset=d,global_planner=g,local_planner=l))
        for l in LOCALS:
            pooled.append(summary([r for k,v in subset.items() if k[2]==l for r in v],
                                  **DUAL_POLICY,dataset=d,local_planner=l,n_cells=4))
    other = []
    for r in read_csv(OLD):
        if r['cohort']!='dual_module_main' and r['multimodal']=='on' and r['risk_enabled']=='1' and r['risk_source'] in ('oracle','sensed'):
            fresh, _, _ = audit_run(ROOT/r['manifest_path'])
            other.append(fresh)
    return valid,cover,pooled,other,overlap,matched


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--output',type=Path,default=OUT)
    args.add_argument('--audit-only',action='store_true')
    opt=args.parse_args()
    valid,cover,pooled,other,overlap,matched=gather()
    print('valid cells:',len(valid),'runs:',sum(r['n'] for r in valid),'coverage:',len(cover),'other:',len(other),'overlap:',overlap)
    if opt.audit_only: return
    from write_dual_module_workbook import write_workbook
    dest = opt.output.resolve()
    if dest.exists(): raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        pkg = Path(tmp)/dest.name; pkg.mkdir()
        for name,records in [('main_results',valid),('coverage',cover),('by_local_planner',pooled),
                             ('common_episode_results',matched),('episode_overlap',overlap)]:
            write_csv(pkg/(name+'.csv'),records)
        for flag,name in [(True,'agent_count_supplement'),(False,'historical_inferred_supplement')]:
            subset=[r for r in other if (r['multimodal_flag_evidence']=='explicit')==flag]
            keys=list(dict.fromkeys(k for r in subset for k in r))
            write_csv(pkg/(name+'.csv'),[{k:r.get(k) for k in keys} for r in subset])
        write_workbook(pkg/'Global_Local_双模块结果.xlsx',valid,cover,pooled,other,NOTES,overlap,matched_rows=matched)
        evidence=dict(protocol=dict(NOTES),inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (LIVE,OLD)}, benchmark_manifests=[r['manifest_path'] for r in valid],
                      checks=['terminal status','exact per-episode sums vs checkpoint','source plan IDs',
                              'unique episode keys','step-aligned agent severity events across attempts','six metrics vs latest matrix'],
                      coverage=len(cover),valid_cells=len(valid),method_runs=sum(r['n'] for r in valid),overlap=overlap)
        (pkg/'audit.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
        pkg.rename(dest)
    print(dest)


if __name__ == '__main__':
    main()
