"""Label a sourced NIST experimental timelapse as independent context, not NRC03/05."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "outputs/validation/fire_comparison_videos_v1/nist_footage"
RECORD = "https://www.nist.gov/el/fcd/kitchen-room-fire/kitchen-room-fire"
ASSET = "https://nist-el-nfrlhrr.s3.amazonaws.com/HRR/ASSET_FILES/CFS_Phase2/video/1531847148.mp4"
SOURCE_DOI = "https://doi.org/10.18434/mds2-2314"
SOURCE_TERMS = "https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications"
NAME = "nist_fcd_kitchen_2018_real_timelapse.mp4"
AGENT = {"User-Agent":"FireWorld-Research-Footage-Reproduction/1.0"}


def sha(path):
    obj = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1 << 20), b""):
            obj.update(block)
    return obj.hexdigest()


def info(path):
    return json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries",
        "stream=codec_name,width,height,nb_frames,duration,pix_fmt,avg_frame_rate:format=duration,size",
        "-of","json",str(path)]))


def build(dest):
    dest.mkdir(exist_ok=True, parents=True)
    if (dest/NAME).exists() or (dest/"footage_source.json").exists():
        raise FileExistsError(f"Existing video/source record in {dest}; choose a fresh --out.")
    with urlopen(Request(RECORD,headers=AGENT),timeout=25) as page:
        raw_page = page.read().decode()
    if ASSET not in re.findall(r'<source\s+src="([^"]+)"',raw_page):
        raise ValueError("Current official record does not identify the expected video source.")
    with TemporaryDirectory(dir=dest) as tmp:
        stage=Path(tmp)
        raw=stage/"original.mp4"
        with urlopen(Request(ASSET,headers=AGENT),timeout=60) as resp,raw.open("xb") as stream:
            n=int(resp.headers["Content-Length"])
            if not (0<n<70_000_000):
                raise ValueError(f"Unexpected source size {n}")
            for block in iter(lambda:resp.read(1 << 20),b""):
                stream.write(block)
        if raw.stat().st_size!=n:
            raise IOError("Incomplete source")
        source_info=info(raw)
        vf=("scale=1280:720:flags=lanczos,pad=1280:808:0:88:color=0x172435,"
            "drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
            "text='REAL EXPERIMENT  |  NIST / NFRL Kitchen Room Fire  (2018)':x=24:y=12:fontsize=28:fontcolor=white,"
            "drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:"
            "text='Official time-lapse and measured heat release rate. Separate experiment; not NRC Test 03/05 or HM3D.':"
            "x=24:y=52:fontsize=20:fontcolor=0xc5dcdf")
        subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-n","-i",str(raw),
            "-map","0:v:0","-vf",vf,"-c:v","libx264","-threads","3","-crf","18","-preset","fast","-an","-pix_fmt","yuv420p",
            "-metadata","title=Real NIST FCD Kitchen Room Fire (2018); not NRC Test 03/05",
            "-metadata","comment=NIST Fire Calorimetry Database, doi:10.18434/mds2-2314",
            "-movflags","+faststart",str(stage/NAME)],check=True)
        output_info = info(stage/NAME)
        if int(output_info["streams"][0]["nb_frames"]) != int(source_info["streams"][0]["nb_frames"]):
            raise ValueError("Timelapse frame count changed.")
        subprocess.run(["ffmpeg","-v","error","-xerror","-nostdin","-i",str(stage/NAME),"-f","null","-"],check=True)
        data = dict(
            case="Kitchen Room Fire",date="2018-07-17",source="National Institute of Standards and Technology, National Fire Research Laboratory, Fire Calorimetry Database",
            experiment_record=RECORD,embedded_media=ASSET,dataset_doi=SOURCE_DOI,data_terms=SOURCE_TERMS,
            interpretation="Authentic camera footage and measured heat-release-rate overlay from this exact FCD experiment, untouched within the scaled frame. This is not a video from NIST/NRC ICFMP Exercise 3; the experiment is not reproduced by FireWorld or FDS in this bundle.",
            time_basis="Original official time-compressed movie in full. Embedded event/graph times, not the player time, indicate experimental minutes. No manual time registration.",
            official_test_duration_min=83.08,
            edits=f"{date.today().isoformat()}: preserved complete original frame sequence and time-lapse cadence, scaled to 1280x720, added an 88-pixel context header above the original frame; silent AVC MP4. No cropping or color remapping requested.",
            source_sha256=sha(raw),source_ffprobe=source_info,output_sha256=sha(stage/NAME),output_ffprobe=output_info,
            benchmark_report="https://doi.org/10.6028/NIST.SP.1013-1",benchmark_report_note="SP 1013-1 reports that visible and infrared camera records were acquired but were not included. No public copy of the identified Test 03/05 moving imagery was verified for this collection.",
            matching_still_only="https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1086.pdf",
            matching_still_note="SP 1086 Fig. A-23, printed p. 118, identifies a Test 03 photograph. Courtesy credit to Francisco Joglar (SAIC); not redistributed here and not a moving image.")
        (stage/"footage_source.json").write_text(json.dumps(data,indent=2)+"\n")
        for f in (NAME,"footage_source.json"):
            (stage/f).rename(dest/f)
    return dest/NAME


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=DEST)
    print(build(ap.parse_args().out))
