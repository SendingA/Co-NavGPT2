"""Fixed-room vent candidate: freeze then score via `freeze`, `score` or `verify`."""
import argparse
from collections import defaultdict
import csv
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import predict_plume_exchange as old_pred
from scripts import validate_multiphysics_smoke as old_score
from utils.fire_world.v4_smoke import FixedRoomV4Smoke

D = ROOT/'outputs/validation/fireworld_physics_v4/smoke'
PROTOCOL=D/'protocol.json'; LOCK=D/'seal.json'; PRED=D/'predictions.csv'; DIAG=D/'transport_inventory.json'
OLD=old_score.sealed


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(obj): return json.dumps(obj,indent=2,allow_nan=False)+'\n'


def locked_files():
    return [PROTOCOL,Path(__file__).resolve(),ROOT/'utils/fire_world/v4_smoke.py',
            Path(old_score.__file__),old_pred.LOCK,PRED,DIAG]


def verify_release():
    if sha(old_pred.LOCK)!=old_score.LOCK_SHA: raise ValueError('Incorrect v3 release')
    OLD.verify()


def forward():
    faa,nrc=old_pred.faa,old_pred.nrc
    rule=faa.load(old_pred.RULE); base=faa.load(nrc.PROFILE)
    csvfile=io.StringIO();w=csv.writer(csvfile,lineterminator='\n')
    w.writerow(('campaign','case','channel','time_s','v4_transmission_pct_m'));diagnostics={}
    for campaign,ids in [('FAA',faa.CASES),('NRC',nrc.CASES)]:
        for name in ids:
            if campaign=='FAA':
                c=faa.get_case(name); profile=base
                fuel=faa.load(faa.CFG/'fuel_faa_standard_resin_v1.json')
                inp=replace(c.inputs,source_schedule=old_pred.power_schedule_from_mass_loss(c.mass_loss_schedule_kg_s,fuel))
                free, beams, times=faa.faa_free_volume_m3(c),faa.paths(c),c.times_s
                # FAA two low openings (verified in get_case); never fake a single exterior door.
                door=None
            else:
                c=nrc.get_case(name);profile={**base,'material':c.material}
                inp=c.inputs;free,beams,times=c.free_volume_m3,{'Trans':c.beam_world_m},np.arange(0,c.duration_s+.01,10.)
                # nrc.get_case validates the entire pinned deck geometry/bounds;
                # extract z sill/lintel from its single known rectangular wall opening.
                vents=[line for line in c.deck_path.read_text().splitlines() if line.startswith('&VENT') and "SURF_ID='OPEN'" in line]
                if len(vents)!=(1 if inp.door_area_m2 else 0):raise ValueError('Unsupported exterior opening')
                if vents:
                    from scripts.nrc_multicase_inputs import nums
                    door=nums(vents[0],'XB',6)[4:]
                else: door=None
            effective=old_pred.effective_profile(inp,profile,rule)
            field=FixedRoomV4Smoke(inp,effective,c.duration_s,free_volume_m3=free,opening_vertical_span_m=door)
            key=campaign+'-'+name.zfill(2);diagnostics[key]=field.vent_diagnostics
            for ch,ends in beams.items():
                prediction=field.beam_percent(*ends,times)
                if not np.isfinite(prediction).all() or (prediction<0).any() or (prediction>100+1.e-10).any():
                    raise ValueError('Nonphysical transmission')
                for t,y in zip(times,prediction):w.writerow((campaign,name.zfill(2),ch,int(t),format(y,'.12f')))
    return csvfile.getvalue(),dump(diagnostics)


def freeze():
    if LOCK.exists():raise ValueError('Sealed; use verify')
    verify_release();csvtext,metadata=forward();PRED.write_text(csvtext);DIAG.write_text(metadata)
    LOCK.write_text(dump({'v3_seal_sha256':old_score.LOCK_SHA,'frozen':{str(p.relative_to(ROOT)):sha(p) for p in locked_files()}}))
    print('Frozen:',sha(LOCK))


def verify(replay):
    verify_release(); manifest=json.loads(LOCK.read_text())['frozen']
    if {str(p.relative_to(ROOT)):sha(p) for p in locked_files()}!=manifest: raise ValueError('v4 seal mismatch')
    if replay:
        predicted,diag=forward()
        if predicted!=PRED.read_text() or diag!=DIAG.read_text():raise ValueError('Independent forecast verification failed')


def score():
    verify(False);data,_=OLD.align();candidate=defaultdict(dict);diag=json.loads(DIAG.read_text()); rows=[];aligned=[]
    with PRED.open(newline='') as r:
        for v in csv.DictReader(r):
            k=(v['campaign'],v['case'],v['channel']);t=float(v['time_s'])
            if t in candidate[k]:raise ValueError('Duplicate time')
            candidate[k][t]=float(v['v4_transmission_pct_m'])
    if set(candidate)!=set(data):raise ValueError('Case/beam inventory mismatch')
    max_fallback_delta=0.
    for k,trace in sorted(data.items()):
        camp,case,ch=k;t,z=OLD.to_curves(trace)
        if set(t)!=set(candidate[k]):raise ValueError('Prediction clock mismatch')
        series={'v3':z['candidate'],'v4':np.array([candidate[k][v] for v in t]),'fds':z['fds']}
        if diag[camp+'-'+case]['mode']!='single_fixed_vertical_door':
            max_fallback_delta=max(max_fallback_delta,float(np.abs(series['v3']-series['v4']).max()))
        obs=z['measured']; good=np.logical_and.reduce([np.isfinite(x) for x in [obs,*series.values()]])
        for j,tj in enumerate(t):
            aligned.append({'campaign':camp,'case':case,'beam':ch,'time_s':tj,'common':int(good[j]),
                            'measured':obs[j] if np.isfinite(obs[j]) else '',**{m:y[j] if np.isfinite(y[j]) else '' for m,y in series.items()}})
        period=10 if camp=='NRC' else 1
        for window,end in [('full',t[-1])]+([('early',300.)] if camp=='NRC' else []):
            mask=t<=end;tw=t[mask]; ow=np.where(good,obs,np.nan)[mask]; fw=np.where(good,z['fds'],np.nan)[mask]
            for m,y in series.items():
                yw=np.where(good,y,np.nan)[mask]; a=OLD.metrics(tw,ow,yw,fw,period)
                t1,t2=a['observed_onset_s'],a['predicted_onset_s']
                rows.append({'campaign':camp,'case':case,'channel':ch,'window':window,'model':m,**a,
                            'timing_signed_error_s':None if t1 is None or t2 is None else t2-t1,
                            **old_score.opacity_times(tw,ow,yw,period)})
    schemes={'NRC_nine':('NRC',old_score.PRIMARY,('Trans',)),
             'NRC_affected_primary':('NRC',{x for x in old_score.PRIMARY if diag['NRC-'+x]['mode']=='single_fixed_vertical_door'},('Trans',)),
             'NRC_design03':('NRC',{'03'},('Trans',)),'NRC_nominal_aromatic17':('NRC',{'17'},('Trans',))}
    for label,ids in [('FAA_replay',{'02','03'}),('FAA_development',{'01'})]:
        for suffix,channels in [('ceiling',OLD.TOP),('lower_heights',OLD.HEIGHT),('all_six',OLD.TOP+OLD.HEIGHT)]:
            schemes[label+'_'+suffix]=('FAA',ids,channels)
    groups={}
    for label,(camp,cases,beams) in schemes.items():
        selected=[r for r in rows if r['case'] in cases and r['campaign']==camp and r['channel'] in beams]
        groups[label]={}
        for window in sorted({r['window'] for r in selected}):
            groups[label][window]={}
            for m in series:
                sample=[r for r in selected if r['window']==window and r['model']==m]
                summary=old_score.aggregate(sample); vals=defaultdict(list)
                for r in sample: vals[r['case']].append(r['mae_vs_fds_pp'])
                summary['case_mean_mae_vs_archived_fds_pp']=float(np.mean([np.mean(rr) for rr in vals.values()]))
                groups[label][window][m]=summary
    ref,alt=(groups['NRC_nine']['full'][m] for m in ('v3','v4'))
    guards={
        'primary_mae_strictly_better':alt['case_mean_mae_pp']<ref['case_mean_mae_pp'],
        'timing_no_worse':alt['case_mean_timing_abs_error_s']<=ref['case_mean_timing_abs_error_s'],
        'pooled_false_clear_no_worse':alt['pooled_false_clear_rate']<=ref['pooled_false_clear_rate'],
        'no_more_misses':alt['events']['miss']<=ref['events']['miss'],
        'all_fallback_traces_match':max_fallback_delta<=1.e-9}
    if not guards['all_fallback_traces_match']:raise ValueError('Unsafe fallback discrepancy')
    OLD.write_rows(D/'beam_metrics.csv',rows); OLD.write_rows(D/'aligned.csv',aligned)
    result={'seal_sha256':sha(LOCK),'candidate':'layer-resolved single passive exterior door',
            'groups':groups,'max_fallback_delta_pp':max_fallback_delta,'guards':guards,
            'recommendation':'eligible for scoped opt-in' if all(guards.values()) else 'retain v3; v4 doorway remains experimental',
            'false_clear_definition':'Below-or-equal 90%/m observed and above 90%/m predicted. Matched left-held 10-s NRC or 1-s FAA intervals only, divided by total measured obscured beam-seconds. Not a human safety outcome.',
            'timing_definition':'First sustained <=90%/m, two adjacent 10-s NRC points or 5 s at 1 Hz FAA; errors conditional on paired hits. Relative FDS closeness is separately labeled; FDS is not physical ground truth.'}
    (D/'summary.json').write_text(dump(result));print(result['recommendation'],guards)
    for m in series:
        s=groups['NRC_nine']['full'][m];print(m,s['case_mean_mae_pp'],s['case_mean_timing_abs_error_s'],s['pooled_false_clear_rate'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('freeze','verify','score'));mode=p.parse_args().mode
    if mode=='freeze':freeze()
    elif mode=='verify':verify(True);print('Candidate and fallback traces replay exactly')
    else:score()
