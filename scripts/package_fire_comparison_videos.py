"""Index the encoded fire comparison movies and build a self-contained offline ZIP."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_STORED, ZipFile


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT = PROJECT / "outputs/validation/fire_comparison_videos_v1"
STATION = "nist_lab_pair/station_lab_camera_vs_fds_published_stills.mp4"
KITCHEN = "nist_footage/nist_fcd_kitchen_2018_real_timelapse.mp4"
KITCHEN_FW = "nist_footage/nist_fcd_kitchen_2018_real_vs_fireworld.mp4"
CLIPS = [
    (STATION, "1", "实验室实拍帧 vs 官方 FDS", "NIST 舞台实验室模型：同一实验时刻的相机图像与 FDS。按报告中已发表的帧逐张播放，不是连续录像，不含 FireWorld。"),
    (KITCHEN, "1", "真实厨房实验：实拍 + 同场热释放率", "NIST 2018 年厨房实验的延时录像，保留原片仪器叠图。与下方 NRC 算例不同，不是 FireWorld 的相机验证。"),
    ("nist_measurements/nist_nrc_03_instrument_comparison.mp4", "2", "NRC Test 03 · 开门", "实际热电偶与光学仪器记录、归档 FDS、新版 FireWorld 共用一条实验时间轴。这是校正工况，不是相机录像。"),
    ("nist_measurements/nist_nrc_01_instrument_comparison.mp4", "2", "NRC Test 01 · 闭门", "同一实验设施中未参与联合热参数拟合的工况。实验 30 分钟压缩展示，光路和 10 个高度的温升均有实测依据。"),
    ("hm3d/4ok3usBNeis_three_backends.mp4", "3", "HM3D · 4ok3usBNeis", "虚拟机器人同机位：官方 FDS、原版 FireWorld、新版 FireWorld。下方是同一色标的物理场与测点。"),
    ("hm3d/5cdEh9F2hJL_three_backends.mp4", "3", "HM3D · 5cdEh9F2hJL", "第二个真实扫描房间中的模拟渲染，不是真火实拍。两种 FireWorld 使用存档中的火焰通道，并未额外绘制明火。"),
]
HEADS = {"1":"NIST 实拍资料", "2":"现有 NIST/NRC 算例：实测 vs 两种模型", "3":"HM3D：同一虚拟相机、三种仿真后端"}
ESC = html.escape


def filehash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def package(root, zip_path, include_station=True, include_kitchen_fw=False):
    selected = [x for x in CLIPS if include_station or x[0] != STATION]
    if include_kitchen_fw:
        selected.insert(0,(KITCHEN_FW,"1","2018 厨房：实验实拍 vs FireWorld-NIST",
            "左侧保留同场录像；右侧是由该实验的实测热释放率驱动的 FireWorld 房间截面，不是与相机配准的 RGB 渲染。按每帧画内实验时钟对齐。"))
    groups={i:[] for i in HEADS}
    files, audit = set(), []
    for rel, section, title, desc in selected:
        src = root/rel
        probe = subprocess.check_output(["ffprobe","-v","error","-show_format","-show_streams",
                                         "-of","json",str(src)])
        info = json.loads(probe)
        stream = next(s for s in info["streams"] if s["codec_type"] == "video")
        if stream["codec_name"] != "h264" or stream["pix_fmt"] != "yuv420p":
            raise ValueError(f"non-portable movie: {src}")
        subprocess.run(["ffmpeg","-v","error","-xerror","-threads","2","-i",str(src),
                        "-map","0:v:0","-f","null","-"],check=True)
        duration = float(info["format"]["duration"])
        if duration <= 0 or int(stream["nb_frames"]) <= 1:
            raise ValueError(f"empty movie: {src}")
        files.add(src)
        poster = None
        if section == "3":
            poster=src.with_name(src.name.split("_")[0]+"_poster.jpg")
            if not poster.is_file():
                raise FileNotFoundError(poster)
            files.add(poster)
        if rel == KITCHEN_FW:
            aux = root/"kitchen_fireworld"
            sidecars = [src.with_suffix(".json"),aux/"physics_provenance.json",aux/"physical_time_check.json"]
            files.update([aux/p for p in ("clock.csv","clock_source.json","model_upper_temperature.csv",
                                           "measured_upper_tc.csv","measured_upper_tc_source.json")])
        elif rel==KITCHEN:
            sidecars=[src.with_name("footage_source.json")]
        else:
            sidecars=sorted(p for p in src.parent.iterdir() if p.suffix in (".json",".csv")
                            and (p.stem==src.stem or section=="1"))
        if not sidecars or not all(p.is_file() for p in sidecars):
            raise FileNotFoundError(f"no provenance sidecar for {src}")
        files.update(sidecars)
        links=" · ".join(f'<a href="{ESC(p.relative_to(root).as_posix())}">{ESC(p.name if rel==KITCHEN_FW else p.suffix[1:].upper())}</a>' for p in sidecars)
        opt=f' poster="{ESC(poster.relative_to(root).as_posix())}"' if poster else ""
        groups[section].append(f'<article><h3>{ESC(title)}</h3><p>{ESC(desc)}</p>'
              f'<video controls playsinline preload="metadata"{opt} src="{ESC(rel)}"></video>'
              f'<p class="meta">{duration:.1f} s · {stream["width"]} × {stream["height"]} · '
              f'<a href="{ESC(rel)}">直接打开 MP4</a> · {links}</p></article>')
        audit.append(dict(path=rel,description=desc,sha256=filehash(src),
                          width=stream["width"],height=stream["height"],duration_s=duration,
                          codec=stream["codec_name"],pixel_format=stream["pix_fmt"],
                          decoded_frames=int(stream["nb_frames"]),full_decode_pass=True))
    sections="".join(f"<section><h2>{HEADS[i]}</h2>{''.join(groups[i])}</section>" for i in HEADS)
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FireWorld · 火场对比视频</title><style>
body{margin:2rem auto;max-width:1050px;padding:0 1rem;font:17px/1.55 system-ui,sans-serif;color:#172a39;background:#f7f9fa}
article{background:white;padding:1rem 1.3rem;margin:1rem 0;border:1px solid #d3dee4;border-radius:.55rem} video{width:100%;background:#151c21}
h2{margin-top:2rem}h3{margin:0}.meta,footer{font-size:.88rem;color:#495b67}a{color:#005b85}
</style><h1>FireWorld · 火场对比视频</h1><p>这三类视频回答不同的问题：实验相机看到了什么；模型能否复现仪器记录；不同火场后端会让同一台虚拟相机看到什么。下载 ZIP 后请先解压，再打开本页。</p>"""
    footer = """<footer><h2>来源与边界</h2><p>NRC 系列确曾拍摄可见光和红外录像，但
<a href="https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1013-1.pdf">NIST SP 1013-1</a> 未附录像。
目前未核实与所示 Test 01/03 同场并可公开播放的原片，不拿别的实验代替。NIST 舞台实验另有
<a href="https://www.youtube.com/watch?v=IxiOXZ55hbc">实验室连续实拍</a> 和
<a href="https://www.nist.gov/video/non-sprinklered-computer-model-stage-area-fire-dynamics-simulator-fds-and-smokeview">官方 FDS 动画</a>；
<a href="https://www.nist.gov/el/fcd/kitchen-room-fire/kitchen-room-fire">NIST 厨房实验原始记录</a>另列。
HM3D 是虚拟观测，没有这些房间发生火灾时的实测录像。引用或再发布时请保留来源、遵守原素材使用条件。</p></footer></html>"""
    index = root/"index.html"
    index.write_text(page+sections+footer,encoding="utf-8")
    manifest=root/"video_inventory.json"
    manifest.write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    files.update([index,manifest])
    zip_path.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(zip_path,"w",ZIP_STORED) as archive:
        for f in sorted(files):
            archive.write(f,f.relative_to(root).as_posix())
    with ZipFile(zip_path) as archive:
        if archive.testzip() is not None or "index.html" not in archive.namelist():
            raise ValueError("incomplete gallery")
    return audit


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--zip",type=Path)
    p.add_argument("--with-kitchen-fireworld",action="store_true",help="Add the 2018 same-case FireWorld replay (new edition)")
    p.add_argument("--without-station",action="store_true",help="Exclude the optional matched laboratory still sequence")
    a=p.parse_args()
    dest=a.zip or PROJECT/"paper_figures"/("fire_comparison_videos_v2.zip" if a.with_kitchen_fireworld
                                            else "fire_comparison_videos_v1.zip")
    print(f"{len(package(a.root,dest,not a.without_station,a.with_kitchen_fireworld))} videos: {dest}")
