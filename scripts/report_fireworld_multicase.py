"""Offline three-way FAA case replay: measured light transmission, v2 and archived FDS.

Run from any directory with the project environment. Inputs are read-only; no fit,
network calls, or writes to a previously sealed experiment. Only this report's
own generated artifacts below outputs/validation/fireworld_multicase_v1/faa are used.
"""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import score_cargo_layer as src
from scripts.predict_cargo_layer import stage

OUT = ROOT / "outputs/validation/fireworld_multicase_v1/faa"
SEAL_SHA = "14d7e2b804aaed1301070a86ff330367158a12a0ebe2a567266181f98e5f70d4"
MODELS = ("v2", "fds")
LABEL = {"v2": "FireWorld v2", "fds": "Archived FDS"}
CASE = {"1": "baseline fire", "2": "corner fire", "3": "attached fire"}
NAMES = {"LT_Fwd": "Ceiling: forward, 1.30 m", "LT_Mid": "Ceiling: middle, 1.30 m",
         "LT_Aft": "Ceiling: aft, 1.30 m", "LT_High": "Height sweep: 1.02 m",
         "LT_Med": "Height sweep: 0.74 m", "LT_Low": "Height sweep: 0.33 m"}
SUBSETS = {"ceiling": src.CEILING, "height_sweep": src.HEIGHTS, "all_six": src.CHANNELS}


def write_csv(path, records):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tuple(records[0]))
        w.writeheader()
        w.writerows(records)


def close(a, b):
    if a is None:
        return b == ""
    return b != "" and math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def make_figures(i, traces, combined):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(11.6, 6.3), sharex=True, sharey=True)
    for ch, ax in zip(src.CHANNELS, axs.flat):
        t, z = traces[i, ch]
        for k, color, style, title in (
            ("measured", "#1d1e20", "-", "FAA physical measurement (ground truth)"),
            ("v2", "#c04b00", "--", "FireWorld v2 (continuous field)"),
            ("fds", "#2267a4", "-.", "NIST FDS (archive)"),
        ):
            ax.plot(t, z[k], color=color, ls=style, lw=1.8, label=title,
                    zorder=4 if k == "measured" else 2)
        ax.set_title(NAMES[ch], fontsize=11)
        ax.set_xlim(0, 180)
        ax.set_ylim(0, 108)
        ax.set_xticks(np.arange(0,181,30))
        ax.grid(alpha=.18)
    fig.suptitle(f"FAA Boeing 707 cargo compartment  |  Test {i}: {CASE[i]}", fontsize=15)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="upper center",ncol=3,
               bbox_to_anchor=(.5,.94),frameon=False,fontsize=10)
    fig.supxlabel("Seconds from ignition")
    fig.supylabel("Light transmission (% per metre)")
    fig.tight_layout(rect=(.025,.045,1,.87))
    combined.savefig(fig)
    fig.savefig(OUT/f"test{i}.pdf")
    fig.savefig(OUT/f"test{i}.png", dpi=160)
    plt.close(fig)


def run():
    if src.digest(src.SEAL) != SEAL_SHA:
        raise ValueError("Unexpected FAA prediction seal")
    src.verify()
    stage(True)  # Replay every old/new forward prediction; check bytes in memory, no refitting.

    source_index = json.loads(src.ARCHIVE.read_text())["cases"]
    with (src.DEST/"metrics.csv").open(newline="") as f:
        historical = {(r["case"],r["channel"],r["model"]):r for r in csv.DictReader(f)}
    records, aligned, traces, source_info = [], [], {}, {}
    for i in src.CASES:
        raw = {}
        source_info[i] = source_index[i]["sources"]
        for k, is_solver in (("measurement",False),("fds",True)):
            source = source_info[i][k]
            p = (ROOT/source["path"]).resolve()
            if not p.is_relative_to(ROOT) or src.digest(p) != source["sha256"]:
                raise ValueError(f"FAA {i}, {k}: unexpected raw reference")
            t, curves, issues = src.ref(p, is_solver)
            if issues:
                raise ValueError(f"FAA {i}, {k}: {issues}")
            raw[k] = t, curves
        tm, obs = raw["measurement"]
        tf, fds = raw["fds"]
        w = (tm >= 0) & (tm <= 180)
        t = tm[w]
        sealed = src.predictions(i)
        for ch in src.CHANNELS:
            tp, fw = sealed[ch]
            z = {"measured":obs[ch][w],
                 "v2":np.interp(t,tp,fw["v2"],left=np.nan,right=np.nan),
                 "fds":np.interp(t,tf,fds[ch],left=np.nan,right=np.nan)}
            common = np.logical_and.reduce([np.isfinite(y) for y in z.values()])
            for m in MODELS:
                r = src.stat(i,ch,m,t,z["measured"],z[m],z["fds"],common,"")
                old = historical[i,ch,m]
                if r["n"]!=int(old["n"]) or r["onset_class"]!=old["onset_class"] or not all(
                    close(r[p],old[p]) for p in ("mae_pp","bias_pp","fds_mae_pp",
                                                  "observed_onset_s","predicted_onset_s","onset_abs_error_s")):
                    raise ValueError(f"Raw replay != historical metric: Test {i} {ch} {m}")
                records.append(r)
            traces[i,ch] = t,z
            for j,s in enumerate(t):
                aligned.append({"case":i, "channel":ch, "time_s":float(s), "common":int(common[j]),
                                **{key:float(v[j]) if np.isfinite(v[j]) else None for key,v in z.items()}})

    summary = []
    for case_name, cases in [*((i,(i,)) for i in src.CASES),
                             ("2+3",("2","3")), ("1+2+3",src.CASES)]:
        for subset, channels in SUBSETS.items():
            stats = src.group_summary(records,cases,channels)
            for m in MODELS:
                a = stats[m]
                summary.append({"case":case_name, "subset":subset, "model":m, "n_cases":a["n_cases"],
                                "n_beams":a["n_beams"], "n_readings":a["n_matched_readings"],
                                "mae_pp":a["mae_pp"], "bias_pp":a["bias_pp"],
                                "timing_mae_hits_s":a["onset_abs_error_s"],
                                "mae_vs_fds_pp":a["fds_mae_pp"], **a["onset_counts"]})
    pixel_report = json.loads((src.DEST/"voxel_probe.json").read_text())
    if pixel_report["seal_sha256"] != SEAL_SHA:
        raise ValueError("Unexpected native-voxel diagnostic source")
    report = {"campaign":"FAA Boeing 707 cargo compartment, six optical paths, three fires",
              "window_s":[0,180], "optical_units":"% transmission per metre; absolute errors in percentage points",
              "ground_truth":"FAA experimental optical measurements; FDS is a comparator, not ground truth.",
              "sources":source_info, "seal_sha256":SEAL_SHA,
              "replay":"Recomputed all sealed forward traces in memory from frozen profiles and case inputs. Verified paired physical/FDS file hashes, rescored on measured timestamps, and checked every reported per-channel score vs the original archive metrics.",
              "design":"Test 1 ceiling channels were used to calibrate v2. Test 1 height channels, and all Test 2/3 channels, are excluded from the parameter fit. All are previously scored; this report is a retrospective replay. These fires vary source location, not room geometry or fuel.",
              "conditions":"Same optical paths; both use prescribed archived fuel mass loss. FireWorld primary uses 18.5 MJ/kg, soot 0.126 and mass extinction 7400 m2/kg. Archived FDS uses 21 MJ/kg, 0.125 and 8700 m2/kg: not completely identical material inputs.",
              "model":"Optional cargo-layer FireWorld v2 (continuous field, not a voxelized robot navigation run); NIST FDS archived build FDS-6.11.1-77-gc444053-master.",
              "metrics":"Real readings, including slight overshoot above 100, on common finite timestamps. FDS linearly interpolated only within its archive time range; no artificial shift. MAE and bias: equal weights per beam, then per case. Bias = model minus measurement. Sustained onset is earliest <=90%/m maintained at least 5s with <=1.01s between readings; timing MAE averages only matched crossings per case then cases. Counts retain misses and false crossings.",
              "summary":summary,
              "native_grid_ceiling_T2_T3_only":{"source":str((src.DEST/"voxel_probe.json").relative_to(ROOT)),
                  "grid_setup":pixel_report["setup"], "caveat":pixel_report["caveat"],
                  "macro_equal_case_and_beam":pixel_report["macro_equal_case_and_beam"]}}
    OUT.mkdir(parents=True,exist_ok=True)
    write_csv(OUT/"aligned.csv", aligned)
    write_csv(OUT/"beam_metrics.csv", records)
    write_csv(OUT/"case_summary.csv", summary)
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(OUT/"all_cases.pdf") as pdf:
        for i in src.CASES:
            make_figures(i,traces,pdf)
    print(f"Verified 3 forward case replays, 6 raw files and {len(records)} historical score rows; {OUT}")
    for i in src.CASES:
        take = [r for r in summary if r["case"]==i and r["subset"]=="all_six"]
        print("Test",i, " | ".join(f"{LABEL[r['model']]} {r['mae_pp']:.2f} pp" for r in take))


if __name__ == "__main__":
    run()
