"""Generate actual same-view HM3D backend movies from baked fields (no re-simulation)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from matplotlib import cm
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.check_hm3d_backend_camera import capture, depth_registration, look_rotation
from utils.fire_sensors.config import FireSensorConfig, VoxelSmokeConfig
from utils.fire_sensors.sensors.voxel_smoke import VoxelSmokeSensor
from utils.fire_world.scene import FireScene

MODELS=(("fds","NIST FDS","archived CFD fields"),("fireworld","FireWorld","native propagation"),
        ("fireworld_nist","FireWorld-NIST","laboratory-calibrated transfer"))
W,H=1536,864
CW,CH=480,288
SECW,SECH=228,133
INK=(232,239,246); MUTED=(174,190,204); SOFT=(137,155,169)
BG=(13,23,33); EDGE=(45,64,80); SOLID=(81,93,101); GREEN=(114,221,183)
FONTROOT=Path("/usr/share/fonts/truetype/dejavu")
FONTS={}
def label(draw,xy,text,size=18,color=INK,bold=False):
    key=(size,bold)
    if key not in FONTS:
        FONTS[key]=ImageFont.truetype(str(FONTROOT/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),size)
    draw.text(xy,text,font=FONTS[key],fill=color,anchor="lt")


def filehash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()


def grad(canvas,x,y,colormap,title):
    d=ImageDraw.Draw(canvas)
    label(d,(x,y),title,16,MUTED)
    values=np.tile(np.linspace(0.,1.,160),(10,1))
    canvas.paste(Image.fromarray(colormap(values,bytes=True)[...,:3]),(x,y+25))


def cut(data,block,colormap,vmin,vmax):
    f=colormap(np.clip((data-vmin)/(vmax-vmin),0.,1.),bytes=True)[...,:3].copy()
    f[block]=SOLID
    return Image.fromarray(f[::-1]).resize((SECW,SECH),Image.Resampling.NEAREST)


def dot(draw,x,y,iz,iy,nz,ny):
    px=x+(iz+.5)*SECW/nz
    py=y+(1-(iy+.5)/ny)*SECH
    draw.ellipse((px-3,py-3,px+3,py+3),outline="white",width=1)


def make_frame(case,t,records):
    canvas=Image.new("RGB",(W,H),BG);d=ImageDraw.Draw(canvas)
    label(d,(32,23),"FIRE FIELD COMPARISON     /     HM3D SIMULATION",16,GREEN,True)
    label(d,(32,54),case["scene_id"]+"   ·   Same room, same virtual camera",30,INK,True)
    label(d,(1271,52),f"t = {t:02d} s   /   30 s",23,GREEN,True)
    d.rounded_rectangle((1271,89,1492,93),radius=1,fill=EDGE)
    if t: d.rounded_rectangle((1271,89,1271+round(221*t/30),93),radius=1,fill=GREEN)
    pos=case["probes"][0]["index_xyz"]
    for j,(rec,(tag,title,sub)) in enumerate(zip(records,MODELS)):
        x=32+j*496
        label(d,(x,119),title,25,INK,True)
        label(d,(x,152),f"{sub}   /   sampled {rec['actual']:.2f} s",16,MUTED)
        canvas.paste(Image.fromarray(rec["rgb"]),(x,182))
        d.rectangle((x,182,x+CW-1,182+CH-1),outline=EDGE,width=1)
        label(d,(x,484),f"Plume probe  {rec['probe']:.1f} °C",18,INK,True)
        label(d,(x+244,484),f"Beam  {rec['beam']:.1f}% T",18,INK,True)
    d.line((32,525,1503,525),fill=EDGE,width=1)
    label(d,(32,539),"SOURCE-PLANE FIELDS",17,GREEN,True)
    label(d,(288,539),"Vertical section through the plume probe   /   ceiling up, shared scales across all three models",17,MUTED)
    for j,rec in enumerate(records):
        x=32+j*496; y=601
        label(d,(x,573),"Gas temperature",16,INK)
        label(d,(x+246,573),"Smoke extinction",16,INK)
        for offset,data,colormap,vmin,vmax in (
            (0,rec["sliceT"],cm.inferno,20.,150.),(246,rec["sliceK"],cm.viridis,0.,.4)):
            canvas.paste(cut(data,rec["solid"],colormap,vmin,vmax),(x+offset,y))
            dot(d,x+offset,y,pos[2],pos[1],data.shape[1],data.shape[0])
    grad(canvas,32,754,cm.inferno,"20 → 150+ °C")
    grad(canvas,276,754,cm.viridis,"0 → 0.40+ m⁻¹")
    d.rectangle((540,765,555,780),fill=SOLID)
    label(d,(565,764),"Scanned solid",16,MUTED)
    d.ellipse((746,768,754,776),outline="white")
    label(d,(765,764),"Plume probe",16,MUTED)
    label(d,(998,764),"T = 2.5 m beam transmittance",16,MUTED)
    label(d,(32,824),"Synthetic RGB-D sensor replay, not real fire footage.  •  Fixed camera, 1 s snapshots held at 1×.  •  Flame intensity is a display proxy.",17,SOFT)
    return np.asarray(canvas)


def run(casepath,ref,transfer,out,gpu,steps):
    import torch
    case=json.loads(casepath.read_text()); sid=case["scene_id"]; plan=case["plan_id"]
    out.mkdir(parents=True,exist_ok=True); final=out/(sid+"_three_backends.mp4")
    sidecar=final.with_suffix(".json")
    if final.exists() or sidecar.exists(): raise FileExistsError(final)
    if case["duration_s"]!=30: raise ValueError("This two-scene comparison is for 30 s input timelines")
    # Near the existing optical path; angle slightly downwards to frame the burner and smoke.
    pos=np.array(case["beam"]["end_world_m"]); target=np.array(case["source"]["position_world_m"])
    target=target+np.array([0.,.38,0.]); rot=look_rotation(pos,target)
    glb=ROOT/json.loads((ROOT/"scenes"/sid/"inventory.json").read_text())["scene_glb"]
    hfov=78.
    rgb,dep,state=capture(glb,pos,rot,CH,CW,hfov,gpu)
    focal=CW/(2*math.tan(math.radians(hfov)/2))
    K=SimpleNamespace(fx=focal,fy=focal,cx=(CW-1)/2,cy=(CH-1)/2)
    registration=depth_registration(case,casepath.parent,dep,K,pos,rot)
    if not registration["depth_hit_points_in_crop"] or registration["fraction_inside_scanned_solid_voxel"]<.90:
        raise ValueError(f"depth registration failed: {registration}")
    support=case["source"]["gas_indices_xyz"]
    ix,iy,iz=next(v["index_xyz"] for v in case["probes"] if v["id"]=="plume")
    assert any(p[0]==ix for p in support)
    a,b=(case["beam"][k] for k in ("start_index_xyz","end_index_xyz"))
    if a!=[ix,iy,iz] or a[:2]!=b[:2] or b[2]<=a[2]: raise ValueError("Expected the archived z-directed beam")
    paths={m:((transfer if m=="fireworld_nist" else ref)/"timelines"/m/sid/plan) for m,_,_ in MODELS}
    masks=np.load(casepath.parent/"solid.npy")
    sensors=[]; fields=[]; manifest={}
    vcfg=VoxelSmokeConfig(n_steps=steps,render_scale=1.,render_backend="torch",render_device=f"cuda:{gpu}",smoke_k_ext=4.)
    for m,_,_ in MODELS:
        p=paths[m]
        phys=p/f"{m}_physical.npz"
        with np.load(phys,allow_pickle=False) as z:
            ts=z["times"]; vt=z["temperature_c"]; vk=z["extinction_per_m"]
            np.testing.assert_array_equal(z["solid"],masks)
        assert vt.shape==vk.shape==(31,*masks.shape) and np.all(np.diff(ts)>0)
        args=SimpleNamespace(fire_sim_backend=m,fire_backend_root=p.parents[1],fire_world_plan_id=plan,fire_clock_mode="step")
        scene=FireScene.from_args(args,SimpleNamespace(SIMULATOR=SimpleNamespace(SCENE=str(glb))))
        np.testing.assert_allclose(ts,scene.fw.times,atol=1.e-6)
        np.testing.assert_allclose(scene.camera_pose(state)[0],pos,atol=1.e-5)
        np.testing.assert_allclose(scene.camera_pose(state)[1],rot,atol=1.e-5)
        sensors.append(VoxelSmokeSensor(FireSensorConfig(voxel=vcfg),camera_K=K,scene=scene))
        fields.append((ts,vt,vk))
        manifest[m]={"release":json.loads((p/"timeline_meta.json").read_text())["backend"],"timeline_sha256":filehash(p/"timeline.npz"),
                     "physical_sha256":filehash(phys),"snapshots":[]}
    with TemporaryDirectory(dir=out,prefix=".encoding-") as tmp:
        stage=Path(tmp)/final.name
        command=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}",
                 "-framerate","1","-i","pipe:0","-an","-vf","fps=24","-c:v","libx264","-preset","fast","-crf","17",
                 "-threads","3","-pix_fmt","yuv420p","-movflags","+faststart",str(stage)]
        proc=subprocess.Popen(command,stdin=subprocess.PIPE)
        try:
            for t in range(31):
                records=[]
                for (m,_,_),sensor,(ts,vtemp,vk) in zip(MODELS,sensors,fields):
                    frame=sensor.process(rgb,dep,agent_state=state,t_sim_s=float(t))
                    j=int(frame["render_frame_index"])
                    if j!=t or abs(ts[j]-t)>.51 or frame["render_backend"]!="torch": raise ValueError((m,t,j,ts[j]))
                    if not np.isfinite(frame["thermal_temperature"]).all(): raise ValueError("invalid camera output")
                    beamvals=vk[j,ix,iy,a[2]:b[2]+1].astype(float)
                    beam=100*np.exp(-np.trapz(beamvals,dx=case["grid"]["voxel_m"]))
                    rec=dict(actual=float(ts[j]),probe=float(vtemp[j,ix,iy,iz]),beam=float(beam))
                    manifest[m]["snapshots"].append(dict(t_nominal=t,**rec,mean_camera_T=float(frame["transmittance"].mean()),
                                                         peak_flame_mask=float(frame["flame_mask"].max()),
                                                         rgb_change_fraction=float((np.abs(frame["image"].astype(int)-rgb).max(-1)>2).mean())))
                    records.append(dict(**rec,rgb=frame["image"],sliceT=vtemp[j,ix],sliceK=vk[j,ix],solid=masks[ix]))
                proc.stdin.write(make_frame(case,t,records).tobytes())
                if t%10==0: print(f"{sid} {t}/30",flush=True)
        finally:
            proc.stdin.close()
            code=proc.wait()
        if code: raise RuntimeError(f"ffmpeg exit {code}")
        probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_name,pix_fmt,width,height,nb_frames,r_frame_rate:format=duration",
                        "-of","json",str(stage)],text=True))
        if probe["streams"][0]["codec_name"]!="h264" or int(probe["streams"][0]["nb_frames"])!=744: raise ValueError(probe)
        # Full decode before publish.
        subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-threads","2","-i",str(stage),"-f","null","-"],check=True)
        info=dict(scene=sid,case_path=str(casepath),case_sha256=filehash(casepath),datasets="two matched HM3D simulation crops, no physical fire footage",
                  camera_world_m=pos.tolist(),look_at_world_m=target.tolist(),resolution=[CW,CH],hfov_deg=hfov,
                  depth_registration=registration,torch_device=torch.cuda.get_device_name(gpu),
                  render=dict(raymarch_samples=steps,scale=1.,smoke_k_ext=4.,procedural_noise="production quality defaults, identical across backends"),
                  rgb="Derived from registered FireScene sensor timeline",field_slices="Uncapped raw temperature and extinction; only DISPLAY colors clipped to shared scales; fixed X plume plane with Y up, +Z right",
                  time="At nominal integer t=0..30 each backend uses its nearest actual snapshot (printed under its heading). Each held for 1 s; final endpoint held for 1 s. No temporal interpolation.",
                  streams=probe["streams"],duration_s=probe["format"]["duration"],mp4_sha256=filehash(stage),backends=manifest)
        meta=Path(tmp)/sidecar.name;meta.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
        stage.rename(final);meta.rename(sidecar)
    print(final,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref",type=Path,default=ROOT/"outputs/validation/hm3d_fds_backend_v2")
    ap.add_argument("--transfer",type=Path,default=ROOT/"outputs/validation/hm3d_fireworld_nist_v1")
    ap.add_argument("--out",type=Path,default=ROOT/"outputs/validation/fire_comparison_videos_v1/hm3d")
    ap.add_argument("--scene",choices=["4ok3usBNeis","5cdEh9F2hJL"],required=True)
    ap.add_argument("--gpu",type=int,default=0);ap.add_argument("--steps",type=int,default=96)
    a=ap.parse_args()
    run(a.ref/"cases"/(a.scene+"_room")/"case.json",a.ref,a.transfer,a.out,a.gpu,a.steps)
