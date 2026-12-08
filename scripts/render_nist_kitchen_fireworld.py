"""Pair a time-labelled NIST kitchen timelapse with its measured-HRR-driven FireWorld replay."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from matplotlib import colormaps
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "outputs/validation/fire_comparison_videos_v1"
CAM_DIR = BUNDLE / "nist_footage"
MODEL_DIR = BUNDLE / "kitchen_fireworld"
NAME = "nist_fcd_kitchen_2018_real_vs_fireworld"
W, H, FPS = 1920, 1080, 30
CAM_X, CAM_Y, CAM_W, CAM_H = 40, 228, 992, 558
BG, PANEL, LINE = "#101e2a", "#172c3c", "#426075"
WHITE, FG, DIM, ACCENT = "#f0f4f6", "#cadae1", "#9db4c0", "#8ce0d0"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
_FONTS = {}


def label(draw, xy, text, size, color=WHITE, *, bold=False, anchor="lt"):
    key = (size,bold)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(str(FONT_DIR/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),size)
    draw.text(xy,text,font=_FONTS[key],fill=color,anchor=anchor)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1 << 20),b""):
            h.update(data)
    return h.hexdigest()


def probe(path):
    return json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames,duration",
        "-of","json",str(path)]))["streams"][0]


def clock_seconds(path,n):
    with path.open(newline="") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=n or [int(r["frame_index"]) for r in rows]!=list(range(n)):
        raise ValueError("Embedded-time index missing a frame or out of source order")
    t=np.array([float(r["experiment_s"]) for r in rows])
    if not np.isfinite(t).all() or np.any(np.diff(t)<0):
        raise ValueError("Invalid embedded clock")
    return t


def interpolation(t, times):
    """Return bracketing output indices, or None outside the model's time domain."""
    if t<times[0] or t>times[-1]:
        return None
    i=min(max(np.searchsorted(times,t,side="right")-1,0),len(times)-2)
    return i,float((t-times[i])/(times[i+1]-times[i]))


def upper_limit(x):
    """Round upwards, once per complete run. Never change the scale within a movie."""
    p=10**math.floor(math.log10(max(float(x),1e-6)))
    for a in (1,1.25,1.5,2,2.5,3,4,5,6,8,10):
        if a*p>=x:
            return a*p
    return p*10


def bounds(axis):
    # The upstream section contains grid-point coordinates (centres or endpoints);
    # use the supplied first/last locations as labelled plot coordinates.
    return float(axis[0]),float(axis[-1])


def field_panel(img, x0, title, units, data, cmap, vmin, vmax, xx, yy, note):
    draw=ImageDraw.Draw(img)
    label(draw,(x0,251),title,25,WHITE,bold=True)
    label(draw,(x0,289),note,17,FG)
    xa,xb=bounds(xx); ya,yb=bounds(yy)
    ratio=(xb-xa)/(yb-ya)
    fw=min(323,round(285*ratio)); fh=min(285,round(fw/ratio))
    if fw<5 or fh<5:
        raise ValueError("Section has a degenerate aspect ratio")
    left=x0+46+(323-fw)//2; top=322+(285-fh)//2
    right,bottom=left+fw,top+fh
    if data is not None:
        norm=np.clip((data-vmin)/(vmax-vmin),0,1)
        im=Image.fromarray(cmap(norm[::-1,:],bytes=True)[...,:3])
        img.paste(im.resize((fw,fh),Image.Resampling.NEAREST),(left,top))
    else:
        draw.rectangle((left,top,right,bottom),fill="#1b2731")
        label(draw,((left+right)//2,(top+bottom)//2),"No model data",16,DIM,anchor="mm")
    draw.rectangle((left-1,top-1,right,bottom),outline=LINE,width=1)
    label(draw,(left-7,top+2),f"{yb:.2f}",15,DIM,anchor="rm")
    label(draw,(left-7,bottom-1),f"{ya:.2f}",15,DIM,anchor="rm")
    label(draw,(left,bottom+8),f"{xa:.2f}",15,DIM)
    label(draw,(right,bottom+8),f"{xb:.2f} m",15,DIM,anchor="rt")
    lx=x0+45
    bar=cmap(np.linspace(0,1,310)[None,:],bytes=True)[...,:3]
    img.paste(Image.fromarray(bar).resize((310,14)),(lx,650))
    label(draw,(lx,675),f"{vmin:g}",18,FG)
    label(draw,(lx+310,675),f"{vmax:g} {units}".strip(),18,FG,anchor="rt")
    label(draw,(lx,735),"Current peak",17,DIM)
    val="—" if data is None else (f"{np.max(data):.0f}" if units=="°C" else f"{np.max(data):.3f}")
    label(draw,(lx+310,730),f"{val} {units}".strip(),23,WHITE,bold=True,anchor="rt")


def hrr_curve(draw, times, hrr, t, measured):
    x0,x1,y0,y1=114,994,914,988
    tmax=times[-1]/60; tmin=times[0]/60
    ymax=upper_limit(hrr.max()/1000.)
    def xy(minutes,mw):
        return (x0+(minutes-tmin)/(tmax-tmin)*(x1-x0),y1-max(mw,0.)/ymax*(y1-y0))
    # Max-preserving display bins keep measured peaks visible at screen resolution.
    for j in range(4):
        y=y1-j*(y1-y0)/3
        draw.line((x0,y,x1,y),fill="#334d5d")
    n=min(850,len(times))
    spans=np.array_split(np.arange(len(times)),n)
    pts=[xy(times[q[np.argmax(hrr[q])]]/60,hrr[q].max()/1000) for q in spans]
    draw.line(pts,fill="#aaaaaf",width=2)
    label(draw,(x0-8,y0),f"{ymax:g}",15,DIM,anchor="rt")
    label(draw,(x0-8,y1), "0",15,DIM,anchor="rm")
    label(draw,(x0,y1+8),f"{tmin:g} min",15,DIM)
    label(draw,(x1,y1+8),f"{tmax:.1f} min",15,DIM,anchor="rt")
    if measured is not None:
        cx,cy=xy(t/60,measured/1000)
        draw.line((cx,y0,cx,y1),fill=ACCENT,width=2)
        draw.ellipse((cx-4,cy-4,cx+4,cy+4),fill=ACCENT)


def temp_chart(observation_file,model_t,model_upper):
    """Build the static underlay in the common interval; no smoothing or calibration."""
    with observation_file.open(newline="") as f:
        rec=list(csv.DictReader(f))
    ot=np.array([float(r["time_s"]) for r in rec]); ov=np.array([float(r["measured_c"]) for r in rec])
    if len(ot)<2 or not np.isfinite(ot).all() or np.any(np.diff(ot)<=0):
        raise ValueError("Unordered independent thermocouple record")
    lo=max(model_t[0],ot[0]); hi=min(model_t[-1],ot[-1])
    ok=(ot>=lo)&(ot<=hi)&np.isfinite(ov)
    mi=(model_t>=lo)&(model_t<=hi)
    if hi<=lo or ok.sum()<2 or mi.sum()<2 or not np.isfinite(model_upper).all():
        raise ValueError("Missing common checked thermal-observation interval")
    tmax=upper_limit(max(np.max(ov[ok]),np.max(model_upper[mi])))
    x0,x1,y0,y1=73,941,59,127
    def xy(t,v):
        return(x0+(t-lo)/(hi-lo)*(x1-x0),y1-(v/tmax)*(y1-y0))
    img=Image.new("RGB",(992,174),BG)
    d=ImageDraw.Draw(img)
    ob_color="#f8bc72"
    label(d,(0,1),"Upper-room temperature check (°C)",21,WHITE,bold=True)
    d.line((520,15,548,15),fill=ob_color,width=3)
    label(d,(554,7),"Measured thermocouples",16,FG)
    d.line((807,15,835,15),fill=ACCENT,width=3)
    label(d,(842,7),"FireWorld gas",16,FG)
    label(d,(0,31),"Mean at the four upper probe positions; not used to tune the model",15,DIM)
    for v in (0.,tmax*.5,tmax):
        x,py=xy(lo,v)
        d.line((x0,py,x1,py),fill="#334d5d")
        label(d,(x0-9,py),f"{v:g}",15,DIM,anchor="rm")
    for t,v,c in ((ot,ov,ob_color),(model_t,model_upper,ACCENT)):
        ids=np.flatnonzero((t>=lo)&(t<=hi)&np.isfinite(v))
        for group in np.split(ids,np.flatnonzero((np.diff(ids)>1)|(np.diff(t[ids])>5*np.median(np.diff(t))))+1):
            if len(group)>1:
                d.line([xy(t[j],v[j]) for j in group],fill=c,width=3)
    label(d,(x0,y1+8),f"{lo/60:.1f} min",15,DIM)
    label(d,(x1,y1+8),f"{hi/60:.1f} min",15,DIM,anchor="rt")
    return img,(lo,hi,x0,x1,y0,y1)


def frame(rgb,t,section,limits,chart=None):
    canvas=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(canvas)
    label(d,(40,25),"FIREWORLD   /   NIST FIRE CALORIMETRY DATABASE",19,ACCENT,bold=True)
    label(d,(38,62),"Kitchen Room Fire   |   Experiment and model replay",44,WHITE,bold=True)
    label(d,(1878,24),"EXPERIMENT TIME FROM IGNITION",16,DIM,bold=True,anchor="rt")
    label(d,(1878,59),f"{t/60:.2f} min",36,ACCENT,bold=True,anchor="rt")
    d.line((40,130,1880,130),fill=LINE,width=2)
    label(d,(40,158),"01   Laboratory camera",30,WHITE,bold=True)
    label(d,(40,199),"NIST / NFRL   •   17 July 2018   •   source timelapse and original HRR overlay",20,FG)
    label(d,(1072,158),"02   FireWorld-NIST",30,WHITE,bold=True)
    label(d,(1072,199),"Modelled vertical section   •   not a camera reconstruction",20,FG)
    canvas.paste(rgb,(CAM_X,CAM_Y))
    d.rectangle((1072,228,1880,786),fill=PANEL)
    d.line((1476,247,1476,754),fill=LINE,width=1)
    ts,x,y,temperatures,relative_smoke,hrr=section
    loc=interpolation(t,ts)
    if loc is not None:
        i,w=loc
        temp=(1-w)*temperatures[i]+w*temperatures[i+1]
        soot=(1-w)*relative_smoke[i]+w*relative_smoke[i+1]
        power=(1-w)*hrr[i]+w*hrr[i+1]
    else:
        temp=soot=power=None
    field_panel(canvas,1092,"Gas temperature","°C",temp,colormaps["inferno"],
                limits["temperature_c"][0],limits["temperature_c"][1],x,y,"Gas field (°C), not flame pixels")
    field_panel(canvas,1491,"Relative smoke","",soot,colormaps["viridis"],
                0,limits["relative_smoke"][1],x,y,"0–1 model index, not optical opacity")
    label(d,(40,802),"NIST camera and calorimetry are physical observations of this test.",20,FG)
    label(d,(1072,802),"Axes: horizontal position and height in the modelled room (metres).",18,FG)
    d.line((40,845,1880,845),fill=LINE,width=2)
    if chart is None:
        label(d,(40,864),"Model input   /   heat release rate (MW)",22,WHITE,bold=True)
        if power is not None:
            label(d,(1000,868),f"{power/1000:.2f} MW now",20,ACCENT,bold=True,anchor="rt")
        hrr_curve(d,ts,hrr,t,power)
    else:
        src,(lo,hi,x0,x1,y0,y1)=chart
        canvas.paste(src,(40,856))
        if lo<=t<=hi:
            cx=40+x0+(t-lo)/(hi-lo)*(x1-x0)
            d.line((cx,856+y0,cx,856+y1),fill=WHITE,width=1)
    label(d,(1072,864),"How to read this comparison",22,WHITE,bold=True)
    label(d,(1072,903),"The measured HRR drives the model; it is not a prediction.",20,FG)
    label(d,(1072,941),"The fixed room/source approximation cannot track walls or flame spread.",18,DIM)
    label(d,(1072,973),"Smoke is normalized across the run; brightness is not camera opacity.",18,DIM)
    status=("Pre-ignition — camera only." if t<ts[0] else
            "Wall collapse: fixed-room replay stopped — camera only." if loc is None else
            "Exterior involvement: forcing is total measured HRR." if t/60>=53.18 else
            "Model sampled at the experiment clock shown on the camera.")
    d.line((40,1028,1880,1028),fill=LINE)
    label(d,(40,1044),"Camera & measured HRR: NIST, doi:10.18434/mds2-2314   /   Variable-rate source timelapse",16,DIM)
    label(d,(1880,1044),status,17,ACCENT,anchor="rt")
    return canvas


def render(movie,clock,npz,physics_meta,dest,measurement=None):
    nt=probe(movie); n=int(nt["nb_frames"])
    if (int(nt["width"]),int(nt["height"]),Fraction(nt["avg_frame_rate"]),n)!=(1280,808,FPS,504):
        raise ValueError("Expected the 504-frame provenance-tagged NIST kitchen excerpt")
    source=movie.with_name("footage_source.json")
    camera_meta=json.loads(source.read_text())
    if digest(movie)!=camera_meta["output_sha256"]:
        raise ValueError("Kitchen camera file differs from recorded source")
    pp=json.loads(physics_meta.read_text())
    clocks=clock_seconds(clock,n)
    with np.load(npz,allow_pickle=False) as z:
        ts,x,y,temp,k,hrr=(np.array(z[q]) for q in ("times_s","x_m","y_m","temperature_c","relative_smoke","forcing_kw"))
    if any(not np.isfinite(a).all() for a in (ts,x,y,temp,k,hrr)) or any(len(a)<2 or np.any(np.diff(a)<=0) for a in (ts,x,y)):
        raise ValueError("Invalid time/grid/physical values")
    if (temp.shape!=k.shape or temp.shape!=(len(ts),len(y),len(x)) or hrr.shape!=ts.shape
            or np.min(k)<0 or not np.isclose(np.max(k),1.,atol=1e-5)):
        raise ValueError("Inconsistent physical fields")
    lo=math.floor(float(temp.min())/5)*5
    limits=dict(temperature_c=[lo,upper_limit(temp.max())],relative_smoke=[0,1])
    if limits["temperature_c"][1]<=lo:
        raise ValueError("Empty temperature colour scale")
    valid=(clocks>=ts[0])&(clocks<=ts[-1])
    model_probe_file=None
    chart=None
    if measurement is not None:
        model_probe_file=npz.with_name("model_upper_temperature.csv")
        with model_probe_file.open(newline="") as f:
            probe_rows=list(csv.DictReader(f))
        mt=np.array([float(r["time_s"]) for r in probe_rows])
        mv=np.array([float(r["model_four_upper_tc_mean_c"]) for r in probe_rows])
        if (len(mt)<2 or np.any(np.diff(mt)<=0) or not np.isfinite(mt).all()
                or mt[0]!=ts[0] or mt[-1]!=ts[-1]):
            raise ValueError("Invalid full-rate model probe extraction")
        chart=temp_chart(measurement,mt,mv)
    if not valid.any():
        raise ValueError("No overlap between camera and physics clocks")
    dest.mkdir(parents=True,exist_ok=True)
    target,meta=dest/(NAME+".mp4"),dest/(NAME+".json")
    if target.exists() or meta.exists():
        raise FileExistsError("Output exists. Use a fresh --out folder to regenerate.")
    with TemporaryDirectory(dir=dest,prefix=".paired-") as tempdir:
        stage=Path(tempdir)
        # Remove only the project-added 88px header. Preserve and resize the entire
        # original 16:9 NIST camera frame, including its credits, clock, graph and axes.
        decode=["ffmpeg","-hide_banner","-v","error","-nostdin","-threads","2","-i",str(movie),
                "-an","-vf",f"crop=1280:720:0:88,scale={CAM_W}:{CAM_H}:flags=lanczos",
                "-threads","1","-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
        encode=["ffmpeg","-hide_banner","-v","error","-nostdin","-f","rawvideo","-pix_fmt","rgb24",
                "-s",f"{W}x{H}","-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264","-preset","veryfast",
                "-crf","18","-threads","4","-pix_fmt","yuv420p","-movflags","+faststart",
                "-metadata","title=NIST kitchen camera and HRR-conditioned FireWorld-NIST gas fields",
                str(stage/target.name)]
        section=ts,x,y,temp,k,hrr
        with subprocess.Popen(decode,stdout=subprocess.PIPE) as decoder,subprocess.Popen(encode,stdin=subprocess.PIPE) as encoder:
            try:
                for t in clocks:
                    b=decoder.stdout.read(CAM_W*CAM_H*3)
                    if len(b)!=CAM_W*CAM_H*3:
                        raise RuntimeError("Camera decoder ended before the last indexed frame")
                    rgb=Image.frombytes("RGB",(CAM_W,CAM_H),b)
                    encoder.stdin.write(frame(rgb,t,section,limits,chart=chart).tobytes())
                if decoder.stdout.read(1):
                    raise RuntimeError("Clock index ended before camera sequence")
                encoder.stdin.close()
                if encoder.wait() or decoder.wait():
                    raise RuntimeError("Video encoding or source decoding failed")
            finally:
                # Avoid blocking the decoder on a full stdout pipe after an exception.
                if decoder.poll() is None: decoder.kill()
                if encoder.poll() is None: encoder.kill()
        final=stage/target.name
        st=probe(final)
        if (int(st["nb_frames"]),Fraction(st["avg_frame_rate"]),st["codec_name"],st["pix_fmt"])!=(n,FPS,"h264","yuv420p"):
            raise ValueError(st)
        subprocess.run(["ffmpeg","-v","error","-xerror","-threads","2","-i",str(final),"-f","null","-"],check=True)
        info=dict(case=camera_meta["case"],experiment_date=camera_meta["date"],credit=camera_meta["source"],
                  original_record=camera_meta["experiment_record"],dataset_doi=camera_meta["dataset_doi"],
                  camera_edits="All 504 source frames in order at original 30 fps. Removed only project-added title band; entire official camera image retained, resized, and relabelled.",
                  model="Schematic section through representative fire source; measured HRR is a prescribed forcing, not model prediction. No reconstructed same-view flames.",
                  clock="Per-frame embedded experiment minutes from clock.csv. Linear interpolation of solved physical fields; blank model panel outside physical support.",
                  n_total_frames=n,n_paired_frames=int(valid.sum()),frames_before=int((clocks<ts[0]).sum()),
                  frames_after=int((clocks>ts[-1]).sum()),camera_experiment_extent_s=[float(clocks[0]),float(clocks[-1])],
                  smoke="Dimensionless modelled smoke response, divided by one peak across the entire section and run; not calibrated optical extinction or camera opacity.",
                  model_extent_s=[float(ts[0]),float(ts[-1])],display_limits=limits,
                  output_stream=st,video_sha256=digest(final),inputs_sha256={
                      p.name:digest(p) for p in (movie,source,clock,npz,physics_meta,measurement,model_probe_file) if p is not None},
                  temperature_observation=(measurement.name if measurement is not None else None),
                  physics_metadata="../kitchen_fireworld/"+physics_meta.name,physics=pp,
                  important_limitations="Neither model validation against registered camera pixels nor separate validation of gas and extinction fields.")
        (stage/meta.name).write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
        # Output is staged only while encoders are running.
        (stage/meta.name).rename(meta)
        final.rename(target)
    print(target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--movie",type=Path,default=CAM_DIR/"nist_fcd_kitchen_2018_real_timelapse.mp4")
    p.add_argument("--clock",type=Path,default=MODEL_DIR/"clock.csv")
    p.add_argument("--fields",type=Path,default=MODEL_DIR/"fireworld_section.npz")
    p.add_argument("--physics-meta",type=Path,default=MODEL_DIR/"physics_provenance.json")
    p.add_argument("--measurements",type=Path,default=MODEL_DIR/"measured_upper_tc.csv",
                   help="Independent synchronized mean of the four upper thermocouples (time_s, measured_c).")
    p.add_argument("--out",type=Path,default=CAM_DIR)
    a=p.parse_args(); render(a.movie,a.clock,a.fields,a.physics_meta,a.out,a.measurements)
