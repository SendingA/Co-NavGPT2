"""Generate the Chinese three-page casebook from hash-pinned case-level statistics."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]
VAL=ROOT/'outputs/validation'
OUT=VAL/'fireworld_nist_scenarios_v1/逐场景对照.pdf'
D='fireworld_physics_v4/'
P='fireworld_three_physics_v1/spread_event/'
FILES={D+'heat_joint/case_scores.csv':'284fb59aea2ee32047a062f1d63b4ee6064fd96b802128b5674cd28976864969',
       D+'smoke/beam_metrics.csv':'0e046a113206325901626b2bc2d951d193574a52e92b3a9191484b9a8ba452fb',
       D+'spread/conditional_summary.json':'18617fe5275ebb1c26d94acaeebdbfe09bf4e16717eb4d84797de86433d6e845',
       D+'spread/segment_speeds.csv':'32016103c9782c8b8d56ab39a443a1f25dc62073d44cc49a8edc76b8c2598024',
       P+'nist_tn2235_observations.csv':'fd24b6227690f9559351c970d635034b03edcbde988950c2761505f22f07245e',
       P+'qualification.json':'1c9a0f29c38f1fbb4286fe2de1a4cd02e7dcfdae2fd253f2919f5363d4f4cf67'}
CASES=('01','07','08','13','09','14','15')
DESC={'01':'关门 · 中心低功率','07':'关门 · 重复 01','08':'关门 · 重复 02','13':'关门 · 中心高功率',
      '09':'开门 · 重复 03','14':'开门 · 靠北墙','15':'开门 · 靠南墙'}
BLACK='#17372f'; TEAL='#006655'; GRAY='#435950'; LIGHT='#edf4f1'


def data():
    raw={}
    for name,digest in FILES.items():
        path=VAL/name
        if sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Changed casebook source: '+name)
        if name.endswith('.json'):raw[name]=json.loads(path.read_text())
        else:
            with path.open(newline='') as f:raw[name]=list(csv.DictReader(f))
    heat={(r['case'],r['model']):r for r in raw[D+'heat_joint/case_scores.csv']}
    smoke={(r['case'],r['model']):r for r in raw[D+'smoke/beam_metrics.csv'] if r['campaign']=='NRC' and r['window']=='full'}
    for c in CASES:
        h,f=(heat[c,m] for m in ('joint_03_02','FDS'));a,b=(smoke[c,m] for m in ('v3','fds'))
        assert h['measured_peak_rise_c']==f['measured_peak_rise_c'] and h['n_probes']==f['n_probes']
        assert a['observed_onset_s']==b['observed_onset_s'] and a['n']==b['n'] and a['onset_class']==b['onset_class']=='hit'
    assert sum(int(heat[c,'FDS']['n_probes']) for c in CASES)==399
    return heat,smoke,raw


def txt(fig,x,y,s,size=10,color=BLACK,ha='left'):
    return fig.text(x,y,str(s),ha=ha,va='top',fontsize=size,color=color)


def box(fig,x,y,w,h,color):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,color=color,lw=0,zorder=-1))


def sheet(n,section,title,lead):
    fig=plt.figure(figsize=(11,8),facecolor='white');txt(fig,.055,.954,f'FIREWORLD   /   物理验证   /   {section}',9,TEAL)
    txt(fig,.055,.902,title,22);txt(fig,.055,.825,lead,11,GRAY);txt(fig,.945,.045,f'NIST / NRC    ·    {n} / 3',8,GRAY,'right');return fig


def table(fig, x, y, widths, labels, rows, *, dy=.046, size=10):
    top=y
    for j,rr in enumerate([labels]+list(rows)):
        bg='#d8e9e1' if j==0 else LIGHT if j%2==1 else '#ffffff'
        box(fig,x,top-dy+0.004,sum(widths),dy,bg)
        dx=x
        for w,value in zip(widths,rr):
            txt(fig,dx+.009,top-.006,value,size,TEAL if j==0 else BLACK);dx+=w
        top-=dy
    return top


def make():
    font=Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
    if not font.is_file():raise FileNotFoundError('Chinese font required: '+str(font))
    fm.fontManager.addfont(str(font));plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'pdf.fonttype':42,'axes.unicode_minus':False})
    heat,smoke,r=data(); hm='joint_03_02'; rows=[]
    for c in CASES:
        h,f=heat[c,hm],heat[c,'FDS'];a,b=smoke[c,'v3'],smoke[c,'fds']
        rows.append([c,DESC[c],h['n_probes'],*[f'{float(v):.1f}' for v in (h['measured_peak_rise_c'],f['predicted_peak_rise_c'],h['predicted_peak_rise_c'])],
                     *[f'{float(v):.0f}' for v in (a['observed_onset_s'],b['predicted_onset_s'],a['predicted_onset_s'])]])
    OUT.parent.mkdir(exist_ok=True,parents=True)
    with PdfPages(OUT,metadata={'Title':'FireWorld 火灾物理：逐场景实测对照','Author':'FireWorld evaluation'}) as pdf:
        fig=sheet(1,'热与烟的共同测量','七场火灾中，实测、FDS 和 FireWorld 分别是多少？',
            '同一 NRC 房间、四场关门与三场开门：按测点、光路及实验时钟对齐。当前 FireWorld 采用联合热模型与 v3 烟模型。')
        txt(fig,.292,.73,'各测点峰值温升的平均值（°C）',12,TEAL);txt(fig,.658,.73,'光路首次持续遮挡 T90（秒）',12,TEAL)
        table(fig,.055,.672,[.061,.164,.061,.11,.109,.113,.102,.087,.087],['算例','工况','测点','实测','FDS','FireWorld','实测','FDS','FireWorld'],rows,dy=.047)
        txt(fig,.055,.253,'读表方法',13,TEAL)
        txt(fig,.055,.206,'温升：各热电偶相对本次实验零时刻求温升，先求各测点峰值，再平均。它不是全场最高温，也不是空间均温的峰值。',10)
        txt(fig,.055,.161,'烟到达：每场一条近顶棚光路；透射率首次连续两个 10 秒采样点不超过 90%/m，取第一个时刻。不是火焰到达时间。',10)
        txt(fig,.055,.116,'样本：399 条热测点记录，7 条烟光路。02、03 参与热模型校准，不计入七场；08、09 分别复现其工况，07 复现 01。',10)
        pdf.savefig(fig);plt.close(fig)

        fig=sheet(2,'误差及反例','平均误差不能代替逐场判断',
            '热曲线和透射率曲线的 MAE 均与实测比较，越小越好。到达偏差 = 预测 − 实测；负值为提前，正值为滞后。')
        er=[]
        for c in CASES:
            h,f=heat[c,hm],heat[c,'FDS'];a,b=smoke[c,'v3'],smoke[c,'fds']
            er.append([c,*[f'{float(v):.2f}' for v in (f['mae_c'],h['mae_c'],b['mae_pp'],a['mae_pp'])],
                         *[f'{float(v):+.0f}' for v in (b['timing_signed_error_s'],a['timing_signed_error_s'])]])
        txt(fig,.137,.741,'温升曲线 MAE（°C）',11,TEAL);txt(fig,.408,.741,'透射率 MAE（百分点）',11,TEAL);txt(fig,.695,.741,'烟到达偏差（秒）',11,TEAL)
        table(fig,.055,.691,[.083,.126,.15,.126,.151,.131,.128],['算例','FDS','FireWorld','FDS','FireWorld','FDS','FireWorld'],er,dy=.041)
        als=heat['all_seven',hm],heat['all_seven','FDS']; sr=[[float(smoke[c,m]['mae_pp']) for c in CASES] for m in ('v3','fds')]; ti=[mean(float(smoke[c,m]['timing_abs_error_s']) for c in CASES) for m in ('v3','fds')]
        sign=[float(smoke[c,'v3']['timing_signed_error_s']) for c in CASES]; hmae=[float(heat[c,hm]['mae_c']) for c in CASES]
        txt(fig,.055,.327,'同七场等权汇总（顺序为 FireWorld / FDS）',13,TEAL)
        txt(fig,.055,.274,f"温升 MAE：{float(als[0]['mae_c']):.2f} / {float(als[1]['mae_c']):.2f} °C；透射率 MAE：{mean(sr[0]):.2f} / {mean(sr[1]):.2f} 个百分点；烟到达绝对误差：{ti[0]:.1f} / {ti[1]:.1f} 秒。",10)
        txt(fig,.055,.227,f'逐场变动：FireWorld 温升 MAE 为 {min(hmae):.1f} 至 {max(hmae):.1f} °C；烟到达从提前 {abs(min(sign)):.0f} 秒（01）到滞后 {max(sign):.0f} 秒（13）。这是观测范围，不是置信区间。',10)
        missed=sum(float(smoke[c,'v3']['false_clear_s']) for c in CASES); obs=sum(float(smoke[c,'v3']['measured_obscured_s']) for c in CASES); fds=sum(float(smoke[c,'fds']['false_clear_s']) for c in CASES)
        txt(fig,.055,.180,f'实测已遮挡、模型仍判清晰：FireWorld {missed:.0f}/{obs:,.0f} 光路秒（{100*missed/obs:.2f}%）；FDS {fds:.0f}/{obs:,.0f}。不能据此推断人员安全。',10)
        txt(fig,.055,.132,'时间分辨率为 10 秒，测点和重复工况不是独立建筑。本表没有把这批已见过的实验作为盲测，也没有检验与 FDS 等效。',10,GRAY)
        pdf.savefig(fig);plt.close(fig)

        fig=sheet(3,'火焰蔓延与二次引燃','蔓延：区分实验观测和条件性模拟',
            '下列两组结果检验不同终点，都不能充当上述七个房间算例的真实火焰前沿；没有实测三方配对的地方不填误差。')
        ev=[v for v in r[P+'nist_tn2235_observations.csv'] if v['endpoint']=='target_eave_rafter_ignition']; q=r[P+'qualification.json'];assert len(ev)==6 and q['matched_secondary_event']['valid_three_way_pairs']==0
        txt(fig,.055,.737,'一、NIST TN 2235：目标屋檐椽条是否被二次引燃？',14,TEAL)
        evrows=[]
        for v in ev:
            absolute=v['absolute_time_from_crib_ignition_s_approx']; relative=v['delay_vs_original_s_approx'];
            t=('距木垛引燃约 '+absolute+' 秒' if absolute else '比原试验约晚 '+relative+' 秒（非绝对时刻）' if relative else '观察期间未引燃')
            evrows.append([v['case_id'],'是' if v['observed']=='yes' else '否',t,'未配对','未配对'])
        table(fig,.055,.682,[.206,.077,.34,.141,.13],['物理火灾算例','实测','实测说明','FDS','FireWorld'],evrows,dy=.035,size=9.4)
        txt(fig,.055,.405,'二、PMMA 竖直面板：给定 FDS 壁温后，材料响应是否接近 FDS？',14,TEAL)
        spread=r[D+'spread/conditional_summary.json'];segs={(v['segment'],v['series']):v for v in r[D+'spread/segment_speeds.csv'] if v['quantity']=='continuous_cumulative_coverage'}
        rr=[]
        for seg,title in [('full','整段'),('lower_half','下半段'),('upper_half','上半段')]:
            v,f=[float(segs[seg,key]['speed_m_s'])*100 for key in ('wall_conditioned_fireworld','fds_mma_proxy')];rr.append([title,'无配对实测',f'{f:.2f}',f'{v:.2f}'])
        table(fig,.055,.347,[.176,.207,.202,.307],['连通前沿速度','实测','FDS（厘米/秒）','条件 FireWorld（厘米/秒）'],rr,dy=.04,size=9.5)
        st=spread['scores'];txt(fig,.055,.147,f"同一次模拟的 50 个关联位置：材料起始时间 MAE {st['paired_local_arrival_mae_s']:.1f} 秒，传播期连通长度 MAE {st['extent_windows']['propagation_window_extent_mae_m']:.2f} 米。整段速度接近掩盖了分段差异。",10)
        txt(fig,.055,.103,'面板参考为 MMA 质量通量阈值，不是摄像火焰边界；椽条观测来源为 NIST TN 2235 表 14 及第 5.3 节，不与面板合并。',9.7,GRAY)
        pdf.savefig(fig);plt.close(fig)
    print(OUT)


if __name__=='__main__':make()
