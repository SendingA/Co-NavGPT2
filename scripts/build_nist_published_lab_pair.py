"""Turn nine published, same-time NIST laboratory-camera/FDS figure pairs into a step movie."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"outputs/validation/fire_comparison_videos_v1/nist_lab_pair"
MEDIA="station_lab_camera_vs_fds_published_stills.mp4"
URL="https://nvlpubs.nist.gov/nistpubs/Legacy/NCSTAR/ncstar2v1.pdf"
SHA="150ea0eecb1c3487b805631805ef74efc8bb78adb20f157b190d1e881b701c8f"
GUIDE="https://www.nist.gov/video/non-sprinklered-computer-model-stage-area-fire-dynamics-simulator-fds-and-smokeview"
# (PDF page, crop at fixed 1280-px page width). Keep both original clocks and caption.
PAIRS=[(125,(90,117,1180,565)),(126,(118,103,1157,531)),(126,(118,583,1157,1014)),
       (127,(90,117,1180,565)),(127,(90,625,1180,1075)),(128,(118,103,1157,535)),
       (128,(118,583,1157,1017)),(129,(90,117,1180,565)),(129,(90,625,1180,1075))]


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def font(pt,bold=False):
    name="DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+name,pt)


def panel(src,i):
    seconds=10*(i+1)
    canvas=Image.new("RGB",(1280,720),"#132433")
    d=ImageDraw.Draw(canvas)
    d.text((38,17),"NIST laboratory mock-up  |  Camera versus FDS",font=font(34,True),fill="#ffffff")
    d.text((38,66),"The Station: unsprinklered platform experiment  •  Reported time after ignition",font=font(21),fill="#b8d7dd")
    d.text((1120,28),f"{seconds:02d} s",font=font(38,True),fill="#ffc477")
    d.text((48,112),"LEFT   Laboratory camera",font=font(23,True),fill="#ffffff")
    d.text((667,112),"RIGHT   Published FDS / Smokeview",font=font(23,True),fill="#ffffff")
    crop=src.crop(PAIRS[i][1]).convert("RGB")
    ratio=min(1220/crop.width,485/crop.height)
    crop=crop.resize((round(crop.width*ratio),round(crop.height*ratio)),Image.Resampling.LANCZOS)
    canvas.paste(crop,((canvas.width-crop.width)//2,150+(485-crop.height)//2))
    d.text((38,647),"Published still pairs at 10 s intervals; held for 1.5 s each. Not continuous footage or a FireWorld run.",font=font(21),fill="#f7f7f7")
    d.text((38,683),f"Republished courtesy of the National Institute of Standards and Technology.  NCSTAR 2, Vol. I (2005), Fig. 5-{3+i}.",font=font(18),fill="#b8d7dd")
    return canvas


def build(dest,local):
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/MEDIA).exists() or (dest/"source_record.json").exists():
        raise FileExistsError("Use a fresh destination")
    with TemporaryDirectory(dir=dest) as tmp:
        stage=Path(tmp)
        if local is None:
            local=stage/"report.pdf"
            with urlopen(URL,timeout=45) as r, local.open("xb") as f:
                for data in iter(lambda:r.read(1<<20),b""):
                    if f.tell()+len(data)>25_000_000:raise ValueError("Oversized PDF")
                    f.write(data)
        if sha(local)!=SHA:raise ValueError("Source report edition/bytes differ")
        sp.run(["pdftoppm","-f","125","-l","129","-scale-to-x","1280","-scale-to-y","-1",
                "-png",str(local),str(stage/"page")],check=True)
        pairs=[]
        for i,(page,box) in enumerate(PAIRS):
            with Image.open(stage/f"page-{page:03}.png") as img:
                panel(img,i).save(stage/f"frame_{i:02}.png")
            pairs.append(dict(figure=f"5-{i+3}",pdf_page=page,experiment_time_s=(i+1)*10,box=box))
        out=stage/MEDIA
        sp.run(["ffmpeg","-nostdin","-n","-v","error","-framerate","2/3","-i",str(stage/"frame_%02d.png"),
                "-vf","fps=24","-c:v","libx264","-threads","3","-crf","17","-preset","fast","-an","-pix_fmt","yuv420p",
                "-movflags","+faststart",str(out)],check=True)
        sp.run(["ffmpeg","-nostdin","-xerror","-v","error","-i",str(out),"-f","null","-"],check=True)
        info=json.loads(sp.check_output(["ffprobe","-v","error","-show_entries","stream=duration,nb_frames,width,height,codec_name",
                                         "-of","json",str(out)]))["streams"][0]
        if int(info["nb_frames"])!=324: raise ValueError(f"Unexpected playback length {info}")
        record=dict(source_report=URL,edition_sha256=SHA,official_case_commentary=GUIDE,
                    citation="W. Grosshandler, N. Bryner, D. Madrzykowski and K. Kuntz (2005), Report of the Technical Investigation of The Station Nightclub Fire, NIST NCSTAR 2, Vol. I, §5, Figures 5-3 through 5-11.",
                    experiment="NIST Large Fire Laboratory mock-up, unsprinklered configuration; not footage of the public incident, not NRC 03/05, not a FireWorld case.",
                    identity_evidence="The original report explicitly identifies left as videotape, right as Smokeview, paired at equal time since ignition (printed p. 5-9). No third-party credit on these NIST-labelled laboratory comparisons. Does not use incident/news imagery.",
                    terms="https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications",
                    attribution="Republished courtesy of the National Institute of Standards and Technology.",
                    changes="2026-11-23: extract all nine supplied laboratory-camera/FDS comparisons for 10–90 s, preserving image pairs, source time labels and captions; resize for screen and add explanatory header/footer. Each pair held for 1.5 playback seconds. No temporal interpolation, synthetic pixels from a generative model, or refitting.",
                    limitation="Published historical FDS/Smokeview output, not produced by FireNav. The report describes parameter selection using this unsprinklered mock-up; do not claim blind validation.",
                    pairs=pairs,output_sha256=sha(out),ffprobe=info)
        (stage/"source_record.json").write_text(json.dumps(record,indent=2)+"\n")
        out.rename(dest/MEDIA)
        (stage/"source_record.json").rename(dest/"source_record.json")
    return dest/MEDIA


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=DEST)
    ap.add_argument("--pdf",type=Path,help="Local copy of the pinned official report")
    a=ap.parse_args();print(build(a.out,a.pdf))
