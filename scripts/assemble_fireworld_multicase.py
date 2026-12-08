"""Join two separately scored campaigns into a case table + curve book (no pooling)."""
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/validation/fireworld_multicase_v1"


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def extract():
    faa=read(OUT/"faa/case_summary.csv")
    nrc=json.loads((OUT/"transfer/summary.json").read_text())
    rows=[]
    for i,label in (("1","centre / baseline"),("2","corner"),("3","attached")):
        a={r["model"]:r for r in faa if r["case"]==i and r["subset"]=="all_six"}
        rows.append(dict(campaign="FAA B707",case=i,condition=label,paths="6",window_s="0-180",
                         validation_role="v2 training ceiling only" if i=="1" else "previously examined, no v2 fit",
                         observations=int(a["v2"]["n_readings"]),
                         fw_full_mae_pp=float(a["v2"]["mae_pp"]),fds_full_mae_pp=float(a["fds"]["mae_pp"]),
                         fw_full_bias_pp=float(a["v2"]["bias_pp"]),fds_full_bias_pp=float(a["fds"]["bias_pp"]),
                         fw_early_mae_pp=None,fds_early_mae_pp=None,
                         fw_timing_mae_hits_s=float(a["v2"]["timing_mae_hits_s"]),
                         fds_timing_mae_hits_s=float(a["fds"]["timing_mae_hits_s"]),
                         fw_hits=int(a["v2"]["hit"]),fds_hits=int(a["fds"]["hit"])))
    for i in nrc["cases"]:
        c=nrc["cases_info"][i]
        a={(r["model"],r["window"]):r for r in nrc["rows"] if r["case"]==i}
        v=a["fireworld_v2","full"];f=a["fds","full"]
        label={"01":"closed, low HRR","02":"closed, earlier cutoff","03":"open, reference",
               "07":"closed, repeat of 01","08":"closed, repeat of 02","09":"open, repeat of 03",
               "13":"closed, higher HRR","14":"open, displaced source","15":"open, displaced source",
               "17":"closed, fuel surrogate","18":"open, off-axis source"}[i]
        rows.append(dict(campaign="NIST/NRC",case=i,condition=label,paths="1",window_s=f"0-{c['duration_s']:.0f}",
                         validation_role=c["group"],observations=v["n"],
                         fw_full_mae_pp=v["mae_pp"],fds_full_mae_pp=f["mae_pp"],
                         fw_full_bias_pp=v["bias_pp"],fds_full_bias_pp=f["bias_pp"],
                         fw_early_mae_pp=a["fireworld_v2","early"]["mae_pp"],
                         fds_early_mae_pp=a["fds","early"]["mae_pp"],
                         fw_timing_mae_hits_s=v["onset_abs_error_s"],fds_timing_mae_hits_s=f["onset_abs_error_s"],
                         fw_hits=int(v["onset_class"]=="hit"),fds_hits=int(f["onset_class"]=="hit")))
    if len(rows)!=14 or len({(r["campaign"],r["case"]) for r in rows})!=14:
        raise ValueError("Incomplete case set")
    return rows


def cover(rows,path):
    fig=plt.figure(figsize=(8.27,11.69),facecolor="white")
    fig.text(.06,.945,"FireWorld validation  /  14 physical fire tests",fontsize=19,weight="bold",color="#134256")
    fig.text(.06,.916,"Target: measured light transmission per metre. Values below are full-window MAE (percentage points).",
             fontsize=9.4)
    fig.text(.06,.89,"Case-specific source and optical paths; frozen FireWorld v2 transport. No case refit.",
             fontsize=9.4)
    col=["Test","Condition","Paths","Window (s)","FW v2","FDS"]
    values=[[r["campaign"]+" "+r["case"],r["condition"],r["paths"],r["window_s"],
             "n/a" if r["fw_full_mae_pp"] is None else f'{r["fw_full_mae_pp"]:.2f}',
             "n/a" if r["fds_full_mae_pp"] is None else f'{r["fds_full_mae_pp"]:.2f}'] for r in rows]
    ax=fig.add_axes([.06,.34,.88,.51]);ax.axis("off")
    tab=ax.table(cellText=values,colLabels=col,colWidths=[.20,.31,.08,.16,.12,.12],bbox=[0,0,1,1],cellLoc="left",colLoc="left")
    tab.auto_set_font_size(False);tab.set_fontsize(9)
    for (j,k),cell in tab.get_celld().items():
        cell.set_edgecolor("white");cell.PAD=.06
        if j==0:
            cell.set_facecolor("#174557");cell.set_text_props(color="white",weight="bold")
        else:
            cell.set_facecolor(("#e2edf0" if j%2 else "#f0f6f7") if j<=3 else ("#eef0ee" if j%2 else "#f8f8f7"))
    fig.text(.06,.30,"How to read the curves",fontsize=13,weight="bold",color="#134256")
    block=("Pages 2–4: FAA Tests 1–3, six paths per test. Test 1 ceiling was used to train v2.\n"
           "Tests 2/3 were not used for fitting but were examined previously.\n\n"
           "Pages 5–15: NRC, one near-ceiling path per test. New heptane trajectories: 01/07/08/13/18.\n"
           "17 uses a nominal toluene source; reported separately. 02/03/09/14/15 are revisits.\n\n"
           "FW v2 here means the continuous smoke field. Native-grid checks are separate.\n"
           "FAA: 1 s sampling; NRC: 10 s sampling. Windows differ: do not pool all tests into one score.\n"
           "FDS is an archived simulation, not the physical target. No temperature or navigation claims.")
    fig.text(.06,.278,block,fontsize=9.3,va="top",linespacing=1.5)
    fig.savefig(path,format="pdf");plt.close(fig)


if __name__=="__main__":
    rows=extract()
    with (OUT/"case_comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        tmp=Path(tmp);first=tmp/"cover.pdf";cover(rows,first)
        staging=tmp/"assembled.pdf"
        subprocess.run(["pdfunite",str(first),str(OUT/"faa/all_cases.pdf"),str(OUT/"transfer/all_cases.pdf"),str(staging)],check=True)
        staging.replace(OUT/"all_14_cases.pdf")
    print("14 physical cases; CSV and paginated curve book written to",OUT)
