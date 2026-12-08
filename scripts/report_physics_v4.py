"""Make the v4 evidence summary. No model fitting, tuning, or composite score."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


D=Path(__file__).resolve().parents[1]/'outputs/validation/fireworld_physics_v4'
PRIOR=D.parent/'fireworld_three_physics_v1'
FIRE_TYPES=('multi_origin','kitchen_grease_fire','bedroom_textile','living_room_electric')
HEAT_MODELS=('FireWorld_native','FireWorld_v4','FDS')
COLORS=('#657682','#007d70','#65479e'); ORANGE='#ba5621'


def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))


def jread(p):return json.loads(p.read_text())


def evidence():
    rows=[]
    def row(level,scope,metric,unit,cohort,reference,n_holdout_fires,notes='',**values):
        rows.append(dict(evidence_level=level,scope=scope,metric=metric,unit=unit,cohort=cohort,
            reference=reference,n_fires=n_holdout_fires,legacy=values.get('legacy'),intermediate_03_only=values.get('intermediate'),
            selected=values.get('selected'),experimental=values.get('experimental'),
            archived_fds=values.get('archived_fds'),physical_observation=values.get('physical_observation'),
            provenance=values.get('provenance',''),notes=notes))

    heat=read(D/'heat/case_scores.csv'); h={(r['case'],r['model']):r for r in heat}
    metrics=[('mae_c','temperature-rise MAE','degC'),('absolute_peak_error_c','peak-rise absolute error','degC'),
             ('common_hit_timing_mae_s','20 C crossing timing MAE, common hits','s'),
             ('gradient_mae_c_per_m','vertical gradient MAE','degC/m'),('hit','20 C crossing hits','count'),
             ('miss','20 C crossing misses','count'),('common_hits','model-common timing events','count')]
    cohorts={'all holdout; 3 open + 1 closed':('02','09','14','15'),'open doors':('09','14','15'),
             'closed door':('02',),**{'NRC '+s:(s,) for s in ('02','09','14','15')},'NRC 03 design':('03',)}
    for cohort,cases in cohorts.items():
        for key,label,unit in metrics:
            op=sum if unit=='count' else mean
            vals=[op(float(h[c,m][key]) for c in cases) for m in HEAT_MODELS]
            if cohort.startswith('all holdout'):
                assert all(abs(v-float(h['heldout',m][key]))<1.e-8 for v,m in zip(vals,HEAT_MODELS))
            row('measured','heat',label,unit,cohort,'physical paired thermocouples',len(cases),
                'Historical native vs intermediate 03-only heat, not adopted joint model. Different timing support from the final joint analysis. NRC 09 repeats 03.',
                legacy=vals[0],intermediate=vals[1],archived_fds=vals[2],provenance='heat/case_scores.csv')

    transfer_path=D/'heat_transfer/case_scores.csv';transfer={}
    if transfer_path.is_file():
        transfer={(r['case'],r['model']):r for r in read(transfer_path)}
        for c in ('01','07','08','13','four_case_macro'):
            for key,label,unit in metrics:
                v,f=(float(transfer[c,m][key]) for m in ('FireWorld_v4','FDS'))
                row('measured_no_native','heat transfer',label,unit,
                    'four additional closed doors' if c=='four_case_macro' else 'closed NRC '+c,
                    'physical paired thermocouples',4 if c=='four_case_macro' else 1,
                    'Intermediate 03-only heat; not the adopted joint model. No native baseline here. NRC 01/07 and 02/08 repeat conditions.',
                    intermediate=v,archived_fds=f,provenance='heat_transfer/case_scores.csv')

    joint={(r['case'],r['model']):r for r in read(D/'heat_joint/case_scores.csv')}
    decision=jread(D/'heat_joint/decision.json'); protocol=jread(D/'heat_joint/protocol.json')
    assert decision['predeclared_guard_passed'] and set(protocol['fits'])=={'03','02'}
    jm=('NRC03_only','joint_03_02','FDS'); assert int(joint['all_seven',jm[1]]['n_probes'])==399
    sizes={'all_seven':7,'open_three':3,'closed_four':4,'not_repeats_of_fit':5,'distinct_nonrepeat_conditions':4}
    for c in sorted({case for case,_ in joint}):
        for key,label,unit in metrics+[('bias_c','temperature-rise bias','degC'),('n_probes','paired probe records','count')]:
            old,new,f=(float(joint[c,m][key]) for m in jm)
            row('measured','selected joint heat',label,unit,c+(' (fit)' if c in protocol['fits'] else ''),
                'physical paired thermocouples',sizes.get(c,1),'One 03+02 profile on all doors; 08/09 repeat fit conditions and 07 repeats 01. Previous outcomes exposed. No native seven-case baseline.',
                intermediate=old,selected=new,archived_fds=f,provenance='heat_joint/case_scores.csv')
    for cohort,delta in decision['delta_joint_minus_single_mae_c'].items():
        assert abs(delta-(float(joint[cohort,jm[1]]['mae_c'])-float(joint[cohort,jm[0]]['mae_c'])))<1.e-8
        row('selection_criterion','selected joint heat','joint minus 03-only temperature MAE','degC',cohort,
                'relative guard against 03-only model, not equivalence to FDS',sizes[cohort],
                'Primary decrease; open and closed subgroup increases capped at +5.0 C each. Other subgroups are descriptive, not selection tests.',selected=delta,provenance='heat_joint/decision.json')

    sm=jread(D/'smoke/summary.json'); assert sm['recommendation'].startswith('retain v3')
    groups={'NRC_nine':'9 NRC heptane','NRC_affected_primary':'4 NRC open doors',
            'NRC_design03':'NRC 03 design','FAA_replay_all_six':'FAA 02/03 external, six beams',
            'FAA_replay_ceiling':'FAA 02/03 external, ceiling','FAA_replay_lower_heights':'FAA 02/03 external, lower heights'}
    for source,cohort in groups.items():
        stats=sm['groups'][source]['full']
        for key,label,unit,scale in [('case_mean_mae_pp','transmission MAE','pp',1),('case_mean_bias_pp','transmission bias','pp',1),
                ('case_mean_timing_abs_error_s','T90 timing MAE (detected)','s',1),('pooled_false_clear_rate','false-clear / measured obscured','%',100),
                ('pooled_false_obscured_rate','false-obscured / measured clear','%',100),('sum_beam_measured_obscured_s','observed obscured support','beam-s',1),
                ('sum_beam_false_clear_s','false-clear duration','beam-s',1)]:
            v3,v4,f=(stats[m][key] for m in ('v3','v4','fds'))
            vals=[None if x is None else x*scale for x in [v3,v4,f]]
            row('measured','smoke',label,unit,cohort,'physical beam transmission per metre',stats['v3']['n_fires'],
                'Selected = legacy v3. Experimental = rejected v4 vent. FAA fallback identity does not test vent. False clearance is an optical category, not a tenability outcome.',legacy=vals[0],selected=vals[0],experimental=vals[1],archived_fds=vals[2],provenance='smoke/summary.json')

    s=jread(D/'spread/conditional_summary.json'); sc=s['scores']; assert s['coverage']['n_common']==50
    for label,unit,val in [('local onset MAE','s',sc['paired_local_arrival_mae_s']),('local onset bias','s',sc['paired_local_arrival_bias_s']),
                ('connected extent MAE during propagation','m',sc['extent_windows']['propagation_window_extent_mae_m']),
                ('connected extent MAE over full trace','m',sc['extent_windows']['full_window_extent_mae_m'])]:
        row('conditional_FDS_driver','PMMA material transect',label,unit,'one FDS panel centreline','FDS local MMA flux onset, not experiment',1,
            '50 correlated sites in one simulation, FDS wall-temperature input contains feedback; not an end-to-end prediction.',
            experimental=val,provenance='spread/conditional_summary.json')
    segments=read(D/'spread/segment_speeds.csv'); seg={(r['segment'],r['series']):r for r in segments if r['quantity']=='continuous_cumulative_coverage'}
    for part in ('full','lower_half','upper_half'):
        v,f=(float(seg[part,m]['speed_m_s']) for m in ('wall_conditioned_fireworld','fds_mma_proxy'))
        row('conditional_FDS_driver','PMMA material transect','connected secant speed','m/s',part,'FDS local MMA flux onset, not experiment',1,
            'Both halves are from the same transect, not replicates. Raw FDS site arrival is nonmonotone: use first contiguous ever-activated prefix.',
            experimental=v,archived_fds=f,provenance='spread/segment_speeds.csv')
    for typ in ('no','yes'):
        q=jread(PRIOR/'spread_event/qualification.json');gt=q['gt_primary'];count=gt[typ]
        row('measured_GT_only','secondary ignition',f'rafter ignition: {typ}','count','NIST TN 2235 (six sheds)','physical rafter state; no paired model burns',gt['independent_fires'],
            'No simulated event counts, timing MAE or accuracy. Missing model predictions are blank, not zero.',physical_observation=count,
            provenance='../fireworld_three_physics_v1/spread_event/qualification.json')

    peaks=read(D/'gas_extent/sampled_gas_peaks.csv'); pm={}
    for r in peaks:
        name=next(t for t in FIRE_TYPES if t in r['plan']);thr=float(r['threshold']);assert int(r['n_samples'])==91
        assert (name,thr) not in pm;pm[name,thr]=r
        for col,label,unit in [('sampled_peak_xz_area_m2','peak projected gas proxy area','m2'),('sampled_peak_volume_m3','peak gas proxy volume','m3')]:
            row('historical_model_only','threshold sensitivity',label,unit,name+' at '+r['threshold'],'none; not validation',1,
                f"{r['scene']}; historical native cached timeline only, not a v4 output; 15 cm grid, 10-s snapshots. Projection is not a burning-material footprint or a camera-visible area.",
                legacy=float(r[col]),provenance='gas_extent/sampled_gas_peaks.csv')
    assert len(pm)==8
    return rows,h,sm,s,seg,pm,transfer,joint,decision


def tit(fig,eyebrow,title,lead):
    fig.text(.075,.952,eyebrow,fontsize=9,weight='bold',color='#127467')
    fig.text(.075,.896,title,fontsize=21,weight='bold',color='#153333')
    fig.text(.075,.84,lead,fontsize=10,color='#314545',va='top',linespacing=1.4)


def base():
    return plt.figure(figsize=(10,7.5),facecolor='white')


def format_ax(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)


def report_pdf(path,h,sm,s,seg,pm,transfer,joint,decision):
    with PdfPages(path,metadata={'Title':'FireWorld v4: physics evidence by reference and scope','Author':'FireWorld evaluation'}) as pdf:
        jm=('NRC03_only','joint_03_02','FDS')
        fig=base();tit(fig,'01  /  FINAL OPT-IN THERMAL PROFILE  ·  PHYSICAL EXPERIMENT AS REFERENCE','Joint heat profile improves the seven-case mean.',
            'One profile calibrated on open NRC 03 and closed NRC 02; seven non-fit fires, 399 paired probe records.\nFDS was not a fit target. Values below are equally weighted by fire, except event counts. Lower errors are better.')
        ax=fig.add_axes([.085,.47,.47,.254]);order=('01','07','08','13','09','14','15');xs=list(range(len(order)))
        for i,(m,name,col) in enumerate(zip(jm,('03-only','Joint 03+02','FDS'),COLORS)):
            ax.bar([x+(i-1)*.24 for x in xs],[float(joint[c,m]['mae_c']) for c in order],.22,color=col,label=name)
        ax.set_xticks(xs,order);ax.set_xlabel('NRC test (first four closed, last three open)');ax.set_ylabel('Temperature-rise MAE (°C)');format_ax(ax)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,1.23),ncol=3,frameon=False,fontsize=8)
        fig.text(.606,.71,'Case-mean temperature MAE (°C)',fontsize=10,weight='bold')
        fig.text(.606,.66,'Subset       03-only   Joint    FDS',family='monospace',fontsize=9)
        for k,(cohort,tag) in enumerate([('all_seven','All 7'),('open_three','Open 3'),('closed_four','Closed 4')]):
            vals=[float(joint[cohort,m]['mae_c']) for m in jm]
            fig.text(.606,.613-k*.046,f'{tag:9}   {vals[0]:6.2f}   {vals[1]:5.2f}  {vals[2]:5.2f}',family='monospace',fontsize=9)
        fig.text(.076,.347,'Other measured errors, all seven (03-only  /  joint  /  FDS)',fontsize=12,weight='bold')
        for k,(key,label) in enumerate([('common_hit_timing_mae_s','20 °C crossing timing MAE (s): 399/399 hits each'),('gradient_mae_c_per_m','Vertical gradient MAE (°C/m)'),('absolute_peak_error_c','Peak-rise absolute error (°C)')]):
            vals=[float(joint['all_seven',m][key]) for m in jm];fig.text(.077,.3-k*.04,label,fontsize=10);fig.text(.61,.3-k*.04,'   /   '.join(f'{v:.2f}' for v in vals),fontsize=9,family='monospace')
        delta=decision['delta_joint_minus_single_mae_c']['open_three']
        fig.text(.076,.112,f'Joint passes the relative gate, not an FDS equivalence test: open-door MAE worsened by {delta:.2f} °C (limit +5.00 °C).\n08 and 09 repeat fit conditions; 07 repeats non-fit 01. This is one previously inspected facility, not a blind external validation.\nNo complete seven-fire legacy-native run exists. Page 2 identifies the original native baseline and the intermediate profile.',fontsize=9,color='#384e4b',linespacing=1.4)
        pdf.savefig(fig);plt.close(fig)

        fig=base();tit(fig,'02  /  DEVELOPMENT HISTORY  ·  NOT THE FINAL HEAT PROFILE','Earlier comparison: native versus 03-only heat.',
            'Historical intermediate step: fit NRC 03 only, evaluate on 02, 09, 14, 15 (224 paired probe records).\nNRC 02 subsequently became training for the joint profile. This page is not its validation; see page 1.')
        ax=fig.add_axes([.085,.452,.53,.265]); fmt2=lambda v:f'{v:.1f}'
        cases=('02','09','14','15');xs=list(range(4))
        for i,(model,lab,col) in enumerate(zip(HEAT_MODELS,['Legacy native','03-only','Archived FDS'],COLORS)):
            ax.bar([x+(i-1)*.23 for x in xs],[float(h[c,model]['mae_c']) for c in cases],.21,label=lab,color=col)
        ax.set_xticks(xs,['02\nclosed','09\nopen','14\nopen','15\nopen']);ax.set_ylabel('Temperature-rise MAE (°C)');format_ax(ax)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,1.23),ncol=3,frameon=False,fontsize=8)
        fig.text(.67,.715,'Case-mean temperature MAE (°C)',fontsize=10,weight='bold')
        fig.text(.67,.665,'Subset        Native  03-only    FDS',family='monospace',fontsize=9)
        for k,(lab,ids) in enumerate([('All',cases),('Open',('09','14','15')),('Closed',('02',))]):
            vals=[mean(float(h[c,m]['mae_c']) for c in ids) for m in HEAT_MODELS]
            fig.text(.67,.621-k*.047,f'{lab:7}   {vals[0]:6.1f}  {vals[1]:6.1f}  {vals[2]:6.1f}',family='monospace',fontsize=9)
        fig.text(.076,.356,'Other held-out checks',fontsize=13,weight='bold'); u={m:h['heldout',m] for m in HEAT_MODELS}
        for k,(key,lab) in enumerate([('absolute_peak_error_c','Peak-rise absolute error (°C)'),('gradient_mae_c_per_m','Vertical gradient MAE (°C/m)'),('common_hit_timing_mae_s','20 °C crossing timing MAE (s; 118 common hits)')]):
            fig.text(.077,.306-.045*k,lab,fontsize=10);fig.text(.585,.306-.045*k,'   /   '.join(fmt2(float(u[m][key])) for m in HEAT_MODELS),fontsize=10,family='monospace')
        supp=''
        if transfer:
            v,f=(float(transfer['four_case_macro',m]['mae_c']) for m in ('FireWorld_v4','FDS'))
            supp=f'\nAdditional four closed-door trials: temperature MAE {v:.1f} °C (03-only), {f:.1f} °C (FDS), 234 probes; no native run.'
        fig.text(.076,.132,'Numbers are in order native / intermediate 03-only / FDS. Hits: 118 / 224 / 224 of 224 observed crossings.\nNative uses its archived dimensionless command; the 03-only profile also receives a physically scaled source.'+supp,fontsize=9,color='#384e4b',linespacing=1.45)
        pdf.savefig(fig);plt.close(fig)

        fig=base();tit(fig,'03  /  PHYSICAL EXPERIMENT AS REFERENCE','Smoke: retain v3 for these room tests.',
            'Nine previously exposed NRC heptane cases; one near-ceiling optical path per fire. The proposed door boundary\nchanges four open-door cases and does not satisfy the prespecified physical-MAE criterion.')
        groups=sm['groups']; stats=groups['NRC_nine']['full']; rs=[('NRC – nine','NRC_nine'),('NRC – four open','NRC_affected_primary'),('FAA external – ceiling','FAA_replay_ceiling'),('FAA external – lower','FAA_replay_lower_heights')]
        ax=fig.add_axes([.27,.45,.62,.265]);y=list(range(len(rs)))
        for i,(m,lab,col) in enumerate([('v3','Selected v3',COLORS[1]),('v4','Door candidate',ORANGE),('fds','Archived FDS',COLORS[2])]):
            ax.scatter([groups[g]['full'][m]['case_mean_mae_pp'] for _,g in rs],[v+.19*(i-1) for v in y],color=col,marker=('o','x','D')[i],s=43,label=lab)
        ax.set_yticks(y,[r[0] for r in rs]);ax.set_ylim(3.55,-.55);ax.set_xlim(left=0);ax.set_xlabel('Transmission MAE (percentage points)');ax.grid(axis='x',alpha=.22);ax.spines[['top','right']].set_visible(False)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,1.27),ncol=3,fontsize=9,frameon=False)
        fig.text(.076,.32,'NRC: optical arrival and threshold mistakes',fontsize=13,weight='bold')
        for k,(key,lab,scale,unit) in enumerate([('case_mean_timing_abs_error_s','Sustained T90 arrival MAE (9/9 paired in all three)',1,'s'),('pooled_false_clear_rate','False clear / measured obscured beam-time',100,'%'),('pooled_false_obscured_rate','False obscured / measured clear beam-time',100,'%')]):
            fig.text(.077,.272-k*.045,lab,fontsize=10);fig.text(.595,.272-k*.045,'  /  '.join(f'{stats[m][key]*scale:.2f}' for m in ('v3','v4','fds'))+' '+unit,family='monospace',fontsize=9)
        fig.text(.076,.12,'Numbers are in order v3 / rejected candidate / FDS. FAA uses two slits, so the candidate falls back to v3 there.\nThreshold mistakes describe instrument states, not human tenability. No new physical experiments were run.',fontsize=9,color='#384e4b',linespacing=1.45)
        pdf.savefig(fig);plt.close(fig)

        fig=base();tit(fig,'04  /  CONDITIONAL MODEL CHECK — NO MATCHED PHYSICAL FRONT','Similar end-to-end speed masks local errors.',
            'One PMMA panel transect. FireWorld receives FDS wall temperatures, so this is not independent validation.\nReference: local MMA flux ≥1 g/m²/s for 5 s. Fifty sites in one burn are not fifty experiments.')
        curve=read(D/'spread/connected_extent_timeseries.csv');ax=fig.add_axes([.09,.455,.47,.252]);t=[float(v['time_s']) for v in curve]
        for key,lab,col in [('wall_conditioned_fireworld','Wall-conditioned model',ORANGE),('fds_mma_proxy','FDS flux proxy',COLORS[2])]:
            ax.step(t,[float(v[key+'_connected_extent_m']) for v in curve],where='post',label=lab,color=col)
        ax.set_xlim(0,155);ax.set_ylim(-.03,2.55);ax.set_xlabel('Time since start (s)');ax.set_ylabel('Connected extent (m)');format_ax(ax);ax.legend(frameon=False,fontsize=8,loc='upper left')
        fig.text(.62,.697,'Connected secant speeds (cm/s)',fontsize=11,weight='bold');fig.text(.62,.641,'Segment         Model    FDS',family='monospace',fontsize=10)
        for k,(part,lab) in enumerate([('full','Full'),('lower_half','Lower'),('upper_half','Upper')]):
            v,f=(float(seg[part,m]['speed_m_s'])*100 for m in ('wall_conditioned_fireworld','fds_mma_proxy'))
            fig.text(.62,.592-k*.049,f'{lab:13} {v:5.2f}   {f:5.2f}',family='monospace',fontsize=10)
        scores=s['scores'];extent=scores['extent_windows'];fig.text(.076,.327,'Conditional error versus the FDS proxy',fontsize=13,weight='bold')
        fig.text(.077,.268,f"Site arrival MAE {scores['paired_local_arrival_mae_s']:.1f} s (bias {scores['paired_local_arrival_bias_s']:.1f} s); connected extent MAE {extent['propagation_window_extent_mae_m']:.2f} m during propagation,\nversus {extent['full_window_extent_mae_m']:.2f} m across 0–600 s. The long plateau lowers the latter error. The two segments share one crossing.",fontsize=10,linespacing=1.5)
        fig.text(.077,.141,'Physical secondary ignition is a separate, unscored endpoint: NIST TN 2235 reports target eave-rafter ignition\nin 3 of 6 tests, but neither paired model prediction is available. Burned area and width are not identifiable from the transect.',fontsize=9,color='#384e4b',linespacing=1.45)
        pdf.savefig(fig);plt.close(fig)

        fig=base();tit(fig,'05  /  DIAGNOSTIC ONLY — NO PHYSICAL OR FDS REFERENCE','Gas-proxy footprint depends on its threshold.',
            'Four historical HM3D native timelines, not v4 reruns. Peak sampled XZ projection of the dimensionless flame field\nat two thresholds (15 cm voxels, 91 snapshots 10 s apart per scene). This is not burning-material area or a camera mask.')
        ax=fig.add_axes([.29,.27,.58,.41]);labels=['Multi-origin','Kitchen grease','Bedroom textile','Living-room electric']
        for i,fire in enumerate(FIRE_TYPES):
            v3,v1=[float(pm[fire,th]['sampled_peak_xz_area_m2']) for th in (.3,.1)]
            ax.hlines(i,v3,v1,color='#a4b7b3',lw=2);ax.scatter(v3,i,marker='D',color=COLORS[1],label='Threshold 0.3' if i==0 else None);ax.scatter(v1,i,marker='o',color=ORANGE,label='Threshold 0.1' if i==0 else None)
            ax.annotate(f'{v3:.1f}',(v3,i),(-5,8),textcoords='offset points',ha='right',fontsize=8);ax.annotate(f'{v1:.1f}',(v1,i),(5,8),textcoords='offset points',fontsize=8)
        ax.set_yticks(range(4),labels);ax.set_ylim(3.55,-.55);ax.set_xlim(0,126);ax.set_xlabel('Peak sampled projected area (m²)');ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.22);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.22),ncol=2,frameon=False)
        fig.text(.076,.138,'One plan per scene and fire type. Scene, type and source layout are confounded: no ordering of fire types is inferred.\nNo scalar physical-validity score combines these diagnostic, conditional and measured comparisons.',fontsize=9,color='#384e4b',linespacing=1.45)
        pdf.savefig(fig);plt.close(fig)


if __name__=='__main__':
    rows,*rest=evidence()
    with (D/'metrics.csv').open('w',newline='') as out:
        wr=csv.DictWriter(out,list(rows[0]));wr.writeheader();wr.writerows(rows)
    report_pdf(D/'comparison.pdf',*rest)
    print(f'{len(rows)} metric rows, five evidence pages; sources unchanged.')
