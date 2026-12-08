"""Recover and verify the printed clock on all frames of NFRL's 2018 kitchen film.

No video-duration-to-physical-duration interpolation. The compressed transcript
below is a human reading of the burned-in, frame-numbered clock, validated
frame by frame against independent glyph exemplars from both digital copies.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/validation/fire_comparison_videos_v1"
LOCAL = BASE / "nist_footage/nist_fcd_kitchen_2018_real_timelapse.mp4"
LOCAL_SHA = "5bf83a69640563fa8fc686e5d227c44fd29dab2af89652f474a341f7d62b39c9"
OFFICIAL_SHA = "a964ecb08db0cdcf7361db29b876ee64b28e7618983492779e0053332feba2e1"
OFFICIAL_URL = "https://nist-el-nfrlhrr.s3.amazonaws.com/HRR/ASSET_FILES/CFS_Phase2/video/1531847148.mp4"


def transcript():
    """Integer hundredths of experimental minutes, before float conversion."""
    values = [-177]
    for i in range(1,149):
        values.append(values[-1]+(0 if i in (46,49,54,63,73) else 25))
    values += [3420] + [3422]*30 + [3423]*30 + [3425]*30 + [3427]*30 + [3428]*30 + [3430,3432]
    for i in range(302,504):
        values.append(values[-1]+(0 if i in (369,389) else 25))
    return values


def text_label(hundredths):
    return f"{hundredths/100:.2f}".rstrip("0").rstrip(".")


# Manually read exemplar labels spanning digits, punctuation and variable precision.
ANCHORS = {0:"-1.77",1:"-1.52",7:"-0.02",8:"0.23",9:"0.48",10:"0.73",11:"0.98",
           12:"1.23",16:"2.23",20:"3.23",24:"4.23",28:"5.23",32:"6.23",36:"7.23",
           40:"8.23",44:"9.23",54:"10.98",70:"14.73",90:"19.48",125:"28.23",
           149:"34.2",150:"34.22",250:"34.27",300:"34.3",301:"34.32",
           390:"56.07",490:"81.07",503:"84.32"}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def crops(path, original):
    before = "scale=1280:720:flags=lanczos," if original else ""
    y = 688 if original else 776
    buf=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-i",str(path),"-vf",
        f"{before}crop=62:24:666:{y},format=gray","-threads","1","-f","rawvideo","pipe:1"])
    return np.frombuffer(buf,np.uint8).reshape(504,24,62)


def char_windows(label):
    if label.startswith("-"):
        boxes=[(3,10),(10,19),(19,23),(23,32),(32,41),(41,50)]
    elif label.index(".")==1:
        boxes=[(4,14),(14,18),(18,27),(27,36),(36,45)]
    else:
        boxes=[(4,13),(13,23),(23,27),(27,36),(36,45),(45,54)]
    return zip(label.ljust(len(boxes)),boxes)


def glyph(frame, box):
    """Background- and translation-normalized white on-video glyph, not a font model."""
    lo,hi=box
    gray=frame.astype(float)
    bg=np.median(gray[[1,2,3,19,20]],axis=0)
    mask=np.clip((gray[4:18,lo:hi]-bg[lo:hi]-35.)/115.,0.,1.)
    xs=np.flatnonzero((mask>.42).any(axis=0))
    out=np.zeros((14,14))
    if xs.size:
        # Preserve shape/width; center the occupied horizontal bounding box.
        j,k=xs[0],xs[-1]+1
        left=(14-(k-j))//2
        out[:,left:left+k-j]=mask[:,j:k]
    return out


def validate(frames, labels):
    bank={}
    for i,s in ANCHORS.items():
        if labels[i]!=s:
            raise ValueError(f"Anchor label mismatch: frame {i}, expected {s}, transcript {labels[i]}")
        for c,box in char_windows(s):
            bank.setdefault(c,[]).append(glyph(frames[i],box))
    bank={k:np.array(v) for k,v in bank.items()}
    n=0
    for i,(frame,label) in enumerate(zip(frames,labels)):
        # Includes trailing blanks and minus/dot placement; two one-decimal labels.
        for pos,(c,box) in enumerate(char_windows(label)):
            patch=glyph(frame,box)
            scores={k:float(np.square(v-patch).sum(axis=(1,2)).min()) for k,v in bank.items()}
            read=min(scores,key=scores.get)
            if read!=c:
                raise ValueError(f"Unconfirmed frame {i}, cell {pos}, read {read!r}, expected {c!r}, {scores}")
            n+=1
    return {"frames_confirmed":len(labels),"glyph_windows_confirmed":n,"anchor_frames":len(ANCHORS)}


def extract(local,official,out):
    if sha(local)!=LOCAL_SHA or (official and sha(official)!=OFFICIAL_SHA):
        raise ValueError("Unexpected source movie hash")
    v=transcript()
    labels=list(map(text_label,v))
    checks={"named_local_movie":validate(crops(local,False),labels)}
    if official:
        checks["official_download"]=validate(crops(official,True),labels)
    frameprobe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
         "-show_frames","-show_entries","frame=best_effort_timestamp_time","-of","json",str(local)]))
    clock=[float(x["best_effort_timestamp_time"]) for x in frameprobe["frames"]]
    if len(clock)!=504 or not np.allclose(clock,np.arange(504)/30,rtol=0,atol=1e-6):
        raise ValueError("Unexpected local presentation timestamp clock")
    out.mkdir(parents=True,exist_ok=True)
    with (out/"clock.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["frame_index","playback_s","experiment_min","experiment_s",
                                    "printed_label_min","within_official_duration"])
        for i,val in enumerate(v):
            w.writerow([i,f"{clock[i]:.6f}",f"{val/100:.2f}",f"{val*.6:.1f}",labels[i],int(0<=val<=8308)])
    details=dict(source_url=OFFICIAL_URL,source_sha256=OFFICIAL_SHA,named_local_sha256=LOCAL_SHA,
        method="Human reading of all frame-numbered printed clocks, run-length encoded, verified by per-frame "
               "glyph matching, including decimal, minus and trailing blank; playback timestamps via ffprobe.",
        experiment_time_origin="Time from ignition as burned in by NIST (minutes); no PTS interpolation or stretching.",
        precision="Read to displayed hundredths of a minute (0.6 s resolution); 34.2/34.3 omit trailing zeros. "
                  "Camera acquisition/DAQ synchronization uncertainty is not specified.",
        official_run_duration_s=83.08*60,first_min=v[0]/100,last_min=v[-1]/100,total=len(v),
        unique_labels=len(set(v)),pre_ignition_frames=sum(x<0 for x in v),
        post_nominal_duration_frames=sum(x>8308 for x in v),duplicate_consecutive_frames=int(np.sum(np.diff(v)==0)),
        checks=checks,clock_csv_sha256=sha(out/"clock.csv"))
    (out/"clock_source.json").write_text(json.dumps(details,indent=2)+"\n")
    print(json.dumps(details,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local",type=Path,default=LOCAL)
    ap.add_argument("--official",type=Path,help="Optional additional crosscheck: original MP4 from the pinned public NIST URL")
    ap.add_argument("--out",type=Path,default=BASE/"kitchen_fireworld")
    a=ap.parse_args()
    extract(a.local,a.official,a.out)
