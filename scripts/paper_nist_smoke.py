"""Paper smoke panels from the fixed v3 release; no fitting or resampling.

Run: python scripts/paper_nist_smoke.py [--out DIRECTORY]
Or import build(out) from the combined figure generator.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.paper_nist_style import CASES, OUT, ROOT, STYLES, configure, save


MODELS=('Experiment','FDS','FireWorld')
COLUMNS=('measured','fds','v3')
CLOSED={'01','07','08','13'}
ORDER=('01','07','08','13','09','14','15')
SERIES=Path(ROOT)/'outputs/validation/fireworld_physics_v4/smoke'
HASHES={'aligned.csv':'f94ce7c0d4c4a95d0dbf4b78e9e6f5b3da85510e0a426e8fb8a200208bb8bc60',
        'beam_metrics.csv':'0e046a113206325901626b2bc2d951d193574a52e92b3a9191484b9a8ba452fb'}


def csv_read(name):
    p=SERIES/name
    if sha256(p.read_bytes()).hexdigest()!=HASHES[name]: raise ValueError('Unexpected optical release: '+name)
    with p.open(newline='') as f:return list(csv.DictReader(f))


def csv_write(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)


def first_stable(t,y):
    # The first of two consecutive 10-s readings at or below 90%/m, not
    # the confirmation (second reading) time and not the darkest sample.
    i=np.flatnonzero((np.diff(t)==10.) & (y[:-1]<=90.) & (y[1:]<=90.))
    if len(i)==0:raise ValueError('Expected a detected sustained crossing')
    return float(t[i[0]])


def source_data():
    assert tuple(CASES)==ORDER
    data=csv_read('aligned.csv'); metrics={(r['case'],r['model']):r for r in csv_read('beam_metrics.csv')
                    if r['campaign']=='NRC' and r['window']=='full'}
    traces={};mains=[]; details=[]
    for c in ORDER:
        rr=[r for r in data if r['campaign']=='NRC' and r['case']==c and r['beam']=='Trans']
        t=np.asarray([float(r['time_s']) for r in rr]);valid=np.asarray([r['common']=='1' for r in rr]);
        assert np.all(np.diff(t)==10.) and len(t)>1 and valid.any()
        group='closed' if c in CLOSED else 'open'; traced={}
        for model,key in zip(MODELS,COLUMNS):
            y=np.asarray([float(r[key]) if r[key] else np.nan for r in rr]);assert np.isfinite(y[valid]).all()
            y=np.where(valid,y,np.nan);traced[model]=y
            row=metrics[c,'v3' if model!='FDS' else 'fds'];ts=first_stable(t,y)
            assert row['onset_class']=='hit' and ts==float(row['observed_onset_s' if model=='Experiment' else 'predicted_onset_s'])
            assert valid.sum()==int(row['n'])
            mains.append({'case':c,'door':group,'source':model,'beam':'Trans','window_start_s':t[0],
                          'window_end_s':t[-1],'n_common_readings':int(valid.sum()),
                          'mean_1m_transmittance_pct':float(np.mean(y[valid])),'sustained_t90_s':ts})
        for j,sec in enumerate(t):
            details.append({'case':c,'door':group,'beam':'Trans','time_s':sec,'common':int(valid[j]),
                **{model+'_1m_transmittance_pct':v[j] if np.isfinite(v[j]) else '' for model,v in traced.items()}})
        traces[c]=(t,traced)
    assert len(mains)==21 and sum(r['common'] for r in details)==1087
    return mains,details,traces


def style(model):
    s=STYLES[model];return {k:s[k] for k in ('color','marker','linestyle')}


def axis(ax):
    ax.spines[['right','top']].set_visible(False);ax.tick_params(labelsize=7.5)
    ax.grid(axis='y',color='.88',lw=.45);ax.set_axisbelow(True)


def mainplot(out,mains):
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.87))
    fig.subplots_adjust(left=.091,right=.983,bottom=.255,top=.804,wspace=.34)
    for a,(ax,key,label,ylim,yticks) in enumerate(zip(axes,
            ['mean_1m_transmittance_pct','sustained_t90_s'],
            ['Mean 1 m transmittance (%)','Sustained obscuration onset (s)'],
            [(0,86),(0,352)],[[0,20,40,60,80],[0,100,200,300]])):
        xs=np.arange(len(ORDER));ax.set(xlim=(-.45,len(ORDER)-.55),ylim=ylim,ylabel=label,xticks=xs,xticklabels=ORDER,yticks=yticks)
        axis(ax);ax.set_xlabel('NRC test',fontsize=8);ax.yaxis.label.set_size(8)
        ax.axvline(3.5,color='.75',lw=.6,ls=':',zorder=1)
        ax.text(.25,1.02,'Closed door',transform=ax.transAxes,fontsize=7.5,ha='center',va='bottom',color='.3')
        ax.text(.77,1.02,'Open door',transform=ax.transAxes,fontsize=7.5,ha='center',va='bottom',color='.3')
        ax.set_title(('(a)  Optical attenuation','(b)  Obscuration onset')[a],loc='left',fontsize=9,fontweight='bold',pad=17.)
        for m,model in enumerate(MODELS):
            vals={r['case']:r[key] for r in mains if r['source']==model};s=style(model)
            ax.plot(xs+.19*(m-1),[vals[c] for c in ORDER],ls='none',marker=s['marker'],color=s['color'],
                    markerfacecolor='white' if model=='Experiment' else s['color'],markeredgewidth=.85,ms=4.5,label=model,zorder=3)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.52,.0),ncol=3,
               frameon=False,fontsize=8,handletextpad=.15,columnspacing=1.25)
    save(fig,out,'fig2_smoke');plt.close(fig)


def supplement(out,traces):
    fig,grid=plt.subplots(4,2,figsize=(7.05,6.65),sharex=True,sharey=True)
    fig.subplots_adjust(left=.088,right=.985,bottom=.083,top=.952,wspace=.15,hspace=.42)
    mmax=max(np.nanmax(series[m]) for _,series in traces.values() for m in MODELS)
    ymax=np.ceil(mmax/10.)*10.;assert ymax>100  # retain above-baseline experimental readings
    for p,(ax,c) in enumerate(zip(grid.flat,ORDER)):
        t,ss=traces[c];axis(ax);ax.set(xlim=(0,30),ylim=(0,ymax),xticks=[0,10,20,30],yticks=[0,25,50,75,100]);
        ax.axhline(90,color='.58',lw=.55,ls=(0,(1.2,1.8)))
        for i,model in enumerate(MODELS):
            s=style(model);ax.plot(t/60,ss[model],**s,lw=1.15,ms=2.65,markevery=(5*i,30),
                    markerfacecolor='white' if model=='Experiment' else s['color'],markeredgewidth=.65)
        ax.text(0,1.045,'('+chr(97+p)+')',transform=ax.transAxes,fontweight='bold',fontsize=8.5,va='bottom')
        ax.text(.104,1.045,'NRC '+c+'  |  '+('closed' if c in CLOSED else 'open'),transform=ax.transAxes,fontsize=8,va='bottom')
        if t[-1]/60<30.:
            ax.axvspan(t[-1]/60,30,color='.96',zorder=-10);ax.text(22.5,49,'Outside window',ha='center',color='.45',fontsize=7.5)
        if p>=5:ax.tick_params(labelbottom=True)
    ax=grid.flat[-1];ax.axis('off')
    handles=[Line2D([],[],label=m,**style(m),lw=1.15,ms=3.5,markerfacecolor='white' if m=='Experiment' else style(m)['color']) for m in MODELS]
    handles.append(Line2D([],[],label='90% transmittance threshold',color='.58',lw=.65,ls=(0,(1.2,1.8))))
    ax.legend(handles=handles,loc='center left',frameon=False,fontsize=8,labelspacing=.5,handlelength=2.3)
    fig.text(.014,.51,'1 m transmittance (%)',ha='center',va='center',rotation=90,fontsize=8.5)
    fig.text(.5,.018,'Time since start (min)',ha='center',fontsize=8.5)
    save(fig,out,'supp_smoke_traces');plt.close(fig)


def build(out):
    out=Path(out);data_dir=out/'source_data';data_dir.mkdir(exist_ok=True,parents=True);configure();mains,details,traces=source_data()
    csv_write(data_dir/'fig2_smoke_data.csv',mains);csv_write(data_dir/'supp_smoke_traces_data.csv',details)
    mainplot(out,mains);supplement(out,traces)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=OUT)
    build(parser.parse_args().out)
