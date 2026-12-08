"""Create synchronized videos of actual NRC instruments versus the two archived forecasts.

Run with the project's firenav Python environment; requires Pillow and ffmpeg.
Not camera footage. Only the measured acquisition times are shown.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import evaluate_heat_joint_v4 as joint
from scripts import paper_nist_smoke as optics
from scripts.score_multiphysics_heat import get_data

OUT = ROOT / "outputs/validation/fire_comparison_videos_v1/nist_measurements"
COL = ("#202934", "#0072B2", "#C45500")
INK, MUTED, GRID, ACCENT = "#1B2B39", "#536779", "#D7E1E8", "#027971"
WHITE = "#FFFFFF"
LABEL = ("Measured", "NIST FDS", "FireWorld")
FONT = Path("/usr/share/fonts/truetype/dejavu")
TE, TP, PR = (96,244,865,387),(96,535,865,678),(1045,273,1360,640)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def data(case):
    cfg, xyz, _, t = joint.inputs(case)
    exp, good = joint.obs(case, xyz, t)
    keys = list(xyz)
    # Select the same predeclared tree and all ten elevations in both tests.
    idx = [keys.index((1, level)) for level in range(1,11)]
    if not good[idx].all():
        raise ValueError("Tree 1 contains an invalid matched channel")
    real = joint.file_for(case)
    fds = real.with_name(f"NIST_NRC_{case}_devc.csv")
    fw = joint.OUT/f"prediction_{case}.csv"
    pred_lock = json.loads((joint.OUT/"prediction_lock.json").read_text())
    evidence = json.loads((joint.OUT/"decision.json").read_text())["sources"][case]
    for p, h in [(real,evidence["exp"]["sha256"]),(fds,evidence["fds"]["sha256"]),
                 (fw,pred_lock["cases"][case]["output_sha256"]),
                 (cfg.deck_path,pred_lock["cases"][case]["deck_sha256"]),
                 (joint.PROFILE,pred_lock["profile_sha256"])]:
        if sha(p) != h:
            raise ValueError(f"Frozen source mismatch: {p}")
    ts,fd = get_data(fds,keys,"FDS"); tw,f = get_data(fw,keys,"FireWorld")
    if not np.array_equal(t,tw) or not np.all(np.diff(ts)>0) or ts[0]>t[0] or ts[-1]<t[-1]:
        raise ValueError("Heat clock coverage mismatch")
    fd = np.column_stack([np.interp(t,ts,fd[:,i]) for i in idx])
    heat = np.stack([exp[:,idx],fd-fd[0],f[:,idx]-f[0,idx]],axis=1)
    heights = np.asarray([xyz[keys[i]][2] for i in idx])
    np.testing.assert_allclose(heights,np.arange(1,11)*.35)
    rows = [r for r in optics.csv_read("aligned.csv") if r["campaign"]=="NRC" and
            r["case"]==case and r["beam"]=="Trans" and int(r["common"])]
    optical = np.array([[float(r[key]) for key in ("measured","fds","v3")] for r in rows])
    np.testing.assert_array_equal(t,[float(r["time_s"]) for r in rows])
    np.testing.assert_array_equal(t,np.arange(0.,1800.+1.,10.))
    if (not np.isfinite(heat).all() or not np.isfinite(optical).all() or heat.min() < -20 or
            heat.max()>350 or optical.min()<0 or optical.max()>110):
        raise ValueError("Missing data or plot limits would truncate observed data")
    beam = np.array(cfg.beam_world_m)
    np.testing.assert_allclose(beam[:,1],3.62)
    meta = dict(case=case,case_status="Thermal calibration / optical design" if case=="03" else
                "Retrospective non-fit case; same facility",door="open" if cfg.inputs.door_area_m2 else "closed",
                optical_beam="Trans; normalized to 1 metre; values above 100% retained",
                beam_endpoints_xyz_y_up_m=beam.tolist(), tree=1, heights_above_floor_m=heights.tolist(),
                clock="seconds from fuel spray; all three displayed on measured 10-s clock, no extrapolation",
                sources={str(p.relative_to(ROOT)):sha(p) for p in
                         [real,fds,fw,joint.PROFILE,cfg.deck_path,optics.SERIES/"aligned.csv"]},
                original_public_archives={k:json.loads(p.with_suffix(".csv.source.json").read_text())["url"]
                                          for k,p in (("thermocouple_measurements",real),("archived_fds_device",fds))},
                report="https://doi.org/10.6028/NIST.SP.1013-1", fps=24, time_compression=60,
                hold_final_seconds=2, nature="Instrument data replay; NOT real fire camera footage.",
                thermal_observables="Experimental bead / archived FDS thermocouple / FireWorld local gas temperature; change from t=0 separately per channel",
                models="FireWorld joint NRC 03/02 v4 temperature plus retained v3 smoke (not door-v4)")
    return t,heat,optical,heights,meta


def font(size,style=""):
    key=size,style
    if key not in font.cache:
        font.cache[key]=ImageFont.truetype(str(FONT/f"DejaVuSans{style}.ttf"),size)
    return font.cache[key]
font.cache={}


def txt(d,x,y,s,sz=17,color=INK,bold=False,anchor="la"):
    d.text((x,y),s,font=font(sz,"-Bold" if bold else ""),fill=color,anchor=anchor)


def pos(plot,val,lim,vertical=False):
    x,y,r,b=plot; f=(val-lim[0])/(lim[1]-lim[0])
    return round(b-(b-y)*f if vertical else x+(r-x)*f)


def axis(d,plot,xlim,ylim,xticks,yticks,xformat=str,yformat=str):
    x,y,r,b=plot
    for tick in xticks:
        px=pos(plot,tick,xlim);d.line((px,y,px,b),fill=GRID)
        txt(d,px,b+8,xformat(tick),15,MUTED,anchor="ma")
    for tick in yticks:
        py=pos(plot,tick,ylim,True);d.line((x,py,r,py),fill=GRID)
        txt(d,x-10,py,yformat(tick),15,MUTED,anchor="rm")


def marker(d,p,k,size=4):
    x,y=p;s=size
    if k==0:d.ellipse((x-s,y-s,x+s,y+s),fill=WHITE,outline=COL[k],width=2)
    elif k==1:d.rectangle((x-s,y-s,x+s,y+s),fill=COL[k])
    else:d.polygon([(x,y-s-1),(x-s-1,y+s),(x+s+1,y+s)],fill=COL[k])


def common(case,meta):
    im=Image.new("RGB",(1440,810),"#EDF2F5");d=ImageDraw.Draw(im)
    d.rectangle((0,0,1440,127),fill="#152837")
    txt(d,35,14,"FIREWORLD    /    PHYSICAL VALIDATION                         INSTRUMENT REPLAY",17,"#A4DED4",True)
    txt(d,33,43,f"NIST / NRC compartment fire   ·   Test {case}",35,WHITE,True)
    txt(d,36,94,f"{meta['door'].capitalize()} door   /   {meta['case_status']}   /   NIST SP 1013-1",17,"#DFE8EE")
    for box in [(24,150,908,430),(24,443,908,725),(924,150,1416,725)]:
        d.rounded_rectangle(box,radius=13,fill=WHITE,outline="#C8D6DE",width=1)
    txt(d,48,166,"01   UPPER PROBE",16,ACCENT,True)
    txt(d,48,191,"Temperature rise from start of spray (°C)",23,INK,True)
    txt(d,48,460,"02   OPTICAL BEAM",16,ACCENT,True)
    txt(d,48,486,"Light transmitted over a 1 m equivalent path (%)",22,INK,True)
    txt(d,952,166,"03   VERTICAL PROFILE",16,ACCENT,True)
    txt(d,952,196,"Temperature rise at Tree 1",23,INK,True)
    txt(d,952,231,"Height above floor (m)",16,MUTED)
    axis(d,TE,(0,1800),(-20,350),range(0,1801,300),[0,100,200,300],lambda x:str(x//60))
    axis(d,TP,(0,1800),(0,110),range(0,1801,300),[0,25,50,75,100],lambda x:str(x//60))
    axis(d,PR,(-20,350),(0,3.82),[0,100,200,300],[0,0.7,1.4,2.1,2.8,3.5])
    txt(d,1364,679,"Temperature rise (°C)",16,MUTED,anchor="ra")
    txt(d,857,405,"min",14,MUTED,anchor="ra")
    txt(d,857,695,"min",14,MUTED,anchor="ra")
    txt(d,34,738,"Measured instruments, not camera footage",18,INK,True)
    txt(d,34,773,"Tree 1, level 10: 3.50 m.   Beam: 3.62 m above floor.   FireWorld: joint heat v4 + smoke v3.",16,MUTED)
    for x,k,name in [(924,0,"Measured"),(1092,1,"NIST FDS"),(1258,2,"FireWorld")]:
        marker(d,(x+6,753),k,6);txt(d,x+22,740,name,17,COL[k],True)
    txt(d,1405,772,"Measured / FDS: thermocouple. FireWorld: gas temperature.",14,MUTED,anchor="ra")
    return im


def draw(base,t,heat,op,heights,i):
    frame=base.copy();d=ImageDraw.Draw(frame)
    mins,secs=divmod(int(t[i]),60)
    txt(d,1402,40,f"{mins:02d}:{secs:02d}",37,WHITE,True,"ra")
    txt(d,1400,91,"TEST CLOCK    /    60×",15,"#A4DED4",True,"ra")
    for pl,series,yl in ((TE,heat[:,:,-1],(-20,350)),(TP,op,(0,110))):
        cx=pos(pl,t[i],(0,1800))
        d.line((cx,pl[1],cx,pl[3]),fill="#75908E",width=1)
        for k in (2,1,0):
            pts=[(pos(pl,x,(0,1800)),pos(pl,v,yl,True)) for x,v in zip(t[:i+1],series[:i+1,k])]
            if i:d.line(pts,fill=COL[k],width=3)
            if k==0:
                for p in pts[::6]:marker(d,p,k,2)
            marker(d,pts[-1],k,5)
    for k in (2,1,0):
        pts=[(pos(PR,v,(-20,350)),pos(PR,z,(0,3.82),True)) for z,v in zip(heights,heat[i,k])]
        d.line(pts,fill=COL[k],width=3)
        for p in pts:marker(d,p,k,4)
    return frame


def render(case,out):
    t,heat,optical,heights,meta=data(case)
    base=common(case,meta);out.mkdir(parents=True,exist_ok=True)
    path=out/f"nist_nrc_{case}_instrument_comparison.mp4"
    stage=path.with_suffix(".partial.mp4")
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
         "-video_size","1440x810","-framerate","6","-i","pipe:0","-an","-threads","2","-c:v",
         "libx264","-preset","fast","-crf","19","-pix_fmt","yuv420p","-r","24","-movflags","+faststart",str(stage)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i in range(len(t)):
            buf=draw(base,t,heat,optical,heights,i).tobytes()
            proc.stdin.write(buf)
        # Last acquired sample displayed for exactly two seconds including the last regular frame.
        for _ in range(11):proc.stdin.write(buf)
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError("ffmpeg failed")
    finally:
        if proc.poll() is None:
            proc.kill();proc.wait()
    stage.replace(path)
    with path.with_suffix(".csv").open("w",newline="") as h:
        w=csv.writer(h);w.writerow(["time_s","tree","height_m","temp_rise_measured_C","temp_rise_fds_C",
               "temp_rise_fw_C","beam_measured_pct_per_m","beam_fds_pct_per_m","beam_fw_pct_per_m"])
        for i,x in enumerate(t):
            for l,z in enumerate(heights):
                w.writerow([x,1,round(z,2),*heat[i,:,l],*optical[i]])
    meta.update(duration_s=32,samples=181,output_sha256=sha(path),data_file=path.with_suffix(".csv").name)
    path.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
    return path


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",choices=["01","03"],action="append")
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    for c in a.case or ["03","01"]:print(render(c,a.out))
