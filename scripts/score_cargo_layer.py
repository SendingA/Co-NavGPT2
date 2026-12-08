"""Offline, post-seal paired scoring for the FAA cargo smoke-layer experiment.

No experimental/device CSV is opened on import or by --self-test. Official
readings are percent transmission per metre; +bias means too much visible light.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "outputs/validation/faa_cargo_layer_v2"
SEAL = DEST / "predictions_seal.json"
ARCHIVE = ROOT / "outputs/validation/faa_fuel_ablation_v1/results.json"
ARCHIVE_SHA = "d0941ddc6b7d7bd9bafadee094644eea02dcb4e20a99ec2afb0d4f432315c939"
CASES = ("1", "2", "3")
CEILING = ("LT_Fwd", "LT_Mid", "LT_Aft")
HEIGHTS = ("LT_High", "LT_Med", "LT_Low")
CHANNELS = CEILING + HEIGHTS
MODELS = ("v1_material", "v2", "v2_fds_inputs", "fds")
GROUPS = {"train_ceiling": (("1",), CEILING), "replay_ceiling": (("2","3"), CEILING),
          "unseen_heights": (("2","3"), HEIGHTS), "test1_heights": (("1",), HEIGHTS)}
HEAD = ("case","channel","model","status","n","mae_pp","bias_pp","observed_onset_s",
        "predicted_onset_s","onset_class","onset_abs_error_s","fds_mae_pp")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def verify():
    files = json.loads(SEAL.read_text())["files"]
    required = [Path(__file__).resolve()] + [DEST / f"test{i}_predictions.csv" for i in CASES]
    if not isinstance(files, dict) or any(str(p.relative_to(ROOT)) not in files for p in required):
        raise ValueError("Seal missing the scorer or one of the three predictions")
    for name, h in files.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or digest(path) != h:
            raise ValueError(f"Seal mismatch: {name}")
    if digest(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("Original raw-source inventory has changed")


def clean(x):
    try:
        f = float(x)
        return f if np.isfinite(f) and 0 <= f <= 110 else np.nan
    except (TypeError, ValueError):
        return np.nan


def checked_clock(raw, name):
    t = np.asarray(raw, dtype=float)
    if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError(f"Nonfinite, empty, reversed or duplicate clock: {name}")
    return t


def ref(path, is_fds):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    names = [v.strip() for v in rows[int(is_fds)]]
    units = [v.strip() for v in rows[1-int(is_fds)]]
    if names.count("Time") != 1 or units[names.index("Time")] != "s":
        raise ValueError(f"Incorrect clock name/units: {path.name}")
    data = [r for r in rows[2:] if any(x.strip() for x in r)]
    clock = checked_clock([r[names.index("Time")] for r in data], path.name)
    values, flags = {}, {}
    for ch in CHANNELS:
        if names.count(ch) != 1:
            flags[ch] = "missing column" if ch not in names else "ambiguous column"
        else:
            col = names.index(ch)
            if col >= len(units) or units[col] != "%/m":
                flags[ch] = f"unexpected units: {units[col:col+1]}"
            else:
                values[ch] = np.array([clean(r[col] if col < len(r) else None) for r in data])
    return clock, values, flags


def predictions(i):
    with (DEST / f"test{i}_predictions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if {r["channel"] for r in rows} != set(CHANNELS):
        raise ValueError("Sealed predictions do not cover all six predeclared channels")
    out = {}
    for ch in CHANNELS:
        sub = [r for r in rows if r["channel"] == ch]
        clock = checked_clock([r["time_s"] for r in sub], ch)
        if not np.array_equal(clock, np.arange(181)):
            raise ValueError("Predictions must have the full predeclared 1-s clock")
        vals = {m: np.array([float(r[m]) for r in sub]) for m in MODELS[:-1]}
        if any(not np.isfinite(v).all() or np.any((v < 0) | (v > 100+1e-8)) for v in vals.values()):
            raise ValueError("Invalid model transmission")
        out[ch] = (clock, vals)
    return out


def onset(t, v):
    start = last = None
    for s, val in zip(t, v):
        if not np.isfinite(val) or val > 90:
            start = last = None
            continue
        if last is None or s - last > 1.01 + 1e-8:
            start = s
        last = s
        if s - start >= 5.0 - 1e-8:
            return float(start)
    return None


def classify(a, b):
    if a is None:
        return "neither" if b is None else "false_crossing"
    return "miss" if b is None else "hit"


def stat(i, ch, model, t, obs, y, fds, mask, issue):
    n = int(mask.sum())
    row = dict.fromkeys(HEAD)
    row.update(case=i, channel=ch, model=model, n=n, status=issue or ("ok" if n else "no valid matches"))
    if not n:
        return row
    ao = onset(t, np.where(mask, obs, np.nan))
    am = onset(t, np.where(mask, y, np.nan))
    delta = y[mask] - obs[mask]
    row.update(mae_pp=float(np.abs(delta).mean()), bias_pp=float(delta.mean()), observed_onset_s=ao,
               predicted_onset_s=am, onset_class=classify(ao, am),
               onset_abs_error_s=abs(ao-am) if ao is not None and am is not None else None,
               fds_mae_pp=float(np.mean(np.abs(y[mask]-fds[mask]))))
    return row


def avg(items):
    return float(np.mean(items)) if items else None


def group_summary(metric, cases, chan):
    report = {}
    for m in MODELS:
        scoped = [r for r in metric if r["model"] == m and r["case"] in cases and r["channel"] in chan]
        usable = [r for r in scoped if r["n"]]
        entry = {"n_cases": len({r["case"] for r in usable}), "n_beams": len(usable),
                 "expected_beams": len(cases)*len(chan), "n_matched_readings": sum(r["n"] for r in usable),
                 "onset_counts": {k: sum(r["onset_class"] == k for r in usable)
                                  for k in ("hit", "miss", "false_crossing", "neither")}}
        for key in ("mae_pp","bias_pp","onset_abs_error_s","fds_mae_pp"):
            means = [avg([r[key] for r in usable if r["case"] == i and r[key] is not None]) for i in cases]
            entry[key] = avg([v for v in means if v is not None])
        report[m] = entry
    return report


def plot(traces, chan, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,3,figsize=(11.8,6.3),sharex=True,sharey=True)
    styles = {"observed": ("Experiment", "#202124", "-", 2),
              "v1_material": ("FireWorld v1, material", "#0072B2", "--", 1.7),
              "v2": ("FireWorld v2", "#D55E00", "-", 1.8), "fds": ("Archived FDS", "#8355ae", "-.", 1.6)}
    for row, i in enumerate(("2","3")):
        for col, ch in enumerate(chan):
            ax = axes[row,col]; t, vals, note = traces[i,ch]
            for k,(label,c,ls,lw) in styles.items():
                ax.plot(t, vals[k], label=label, color=c, ls=ls, lw=lw, zorder=4 if k=="observed" else 2)
            if note:
                ax.text(.02,.06,note,transform=ax.transAxes,fontsize=8,wrap=True)
            ax.set_title(f"Test {i} · {ch}"); ax.grid(alpha=.15)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=4,frameon=False)
    fig.supxlabel("Time (s)"); fig.supylabel("Light transmission (% per metre)")
    fig.tight_layout(rect=(.02,.04,1,.94))
    fig.savefig(DEST/f"{name}.png",dpi=170); fig.savefig(DEST/f"{name}.pdf"); plt.close(fig)


def run():
    verify()  # Must be the first operation that could grant access to any numerical outcomes.
    sources = json.loads(ARCHIVE.read_text())["cases"]
    details, rows, aligned, traces = {}, [], [], {}
    for i in CASES:
        pred = predictions(i)
        refs = {}
        for k in ("measurement","fds"):
            item = sources[i]["sources"][k]
            p = (ROOT / item["path"]).resolve()
            if not p.is_relative_to(ROOT) or digest(p) != item["sha256"]:
                raise ValueError(f"Source hash mismatch: case {i}, {k}")
            refs[k] = ref(p, k == "fds")
        t0, obs0, issues_o = refs["measurement"]; tf, f0, issues_f = refs["fds"]
        active = (t0 >= 0) & (t0 <= 180)
        t = t0[active]
        if not len(t):
            raise ValueError("No experiment timestamps in registered window")
        gaps = np.diff(t)
        details[i] = {"sources":sources[i]["sources"],"observation_clock_gaps_over_1p01_s":int((gaps>1.01).sum()),
                      "fds_clock_bounds_s":[float(tf[0]),float(tf[-1])],"channels":{}}
        for ch in CHANNELS:
            tx, vv = pred[ch]
            blank = np.full(len(t), np.nan)
            obs = obs0[ch][active] if ch in obs0 else blank
            f = np.interp(t, tf, f0[ch], left=np.nan, right=np.nan) if ch in f0 else blank
            vals = {k:np.interp(t,tx,v,left=np.nan,right=np.nan) for k,v in vv.items()}
            vals["fds"] = f
            mask = np.isfinite(obs) & np.logical_and.reduce([np.isfinite(y) for y in vals.values()])
            issues = [f"{who}: {di[ch]}" for who,di in (("measured",issues_o),("FDS",issues_f)) if ch in di]
            note = "; ".join(issues)
            details[i]["channels"][ch] = {"n_measured_clock":len(t), "n_common":int(mask.sum()),
                "n_excluded_observation_invalid":int((~np.isfinite(obs)).sum()),
                "n_excluded_fds_unavailable":int((~np.isfinite(f)).sum()),
                "n_measured_above_100_retained":int(((obs>100)&mask).sum()), "unit_or_column_issues":issues}
            for m,y in vals.items():
                rows.append(stat(i,ch,m,t,obs,y,f,mask,note))
            for j,s in enumerate(t):
                aligned.append({"case":i,"channel":ch,"time_s":float(s),"common":int(mask[j]),
                    **{k:(float(y[j]) if np.isfinite(y[j]) else None) for k,y in {"observed":obs,**vals}.items()}})
            traces[i,ch] = t,dict(observed=obs,**vals),note or ("" if mask.any() else "No matched observations")
    report = {"seal_sha256":digest(SEAL), "units":"% transmission per metre; errors in percentage points",
        "method":"0-180 s; evaluated on experimental timestamps with finite values in all 5 traces. No extrapolation or time shift. Raw values outside [0,110] and NaNs excluded; small >100 measurement noise retained. FDS linear interpolation, no bridging of nonfinite bracketing samples. Equal weight per available beam, then per available case. Onset = first <=90 maintained for 5 s, consecutive samples <=1.01 s apart. Onset error conditional on both crossing. Secondary v2_fds_inputs uses the same v2 layer/transport and historical FDS source inputs; shown in the tables, omitted from figures for clarity.",
        "interpretation":"Previously inspected ceiling-only tests 2/3 = retrospective replay; new heights are probes of the same fires, not independent fires or geometries. Archived FDS comparator is not experimental truth.",
        "cases":details,"by_case":{i:{"ceiling":group_summary(rows,(i,),CEILING),"heights":group_summary(rows,(i,),HEIGHTS)} for i in CASES},
        "groups":{g:group_summary(rows,cs,ch) for g,(cs,ch) in GROUPS.items()}}
    for n, data, cols in (("metrics",rows,HEAD),("aligned",aligned,("case","channel","time_s","common","observed",*MODELS))):
        with (DEST/f"{n}.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(data)
    (DEST/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    plot(traces, CEILING,"ceiling");plot(traces, HEIGHTS,"heights")
    print(json.dumps(report["groups"],indent=2,allow_nan=False))


def self_test():
    t=np.arange(10.); y=np.array([100.,95.,90.,90.,90.,90.,90.,90.,80.,60.])
    assert onset(t,y)==2 and onset(t[:7],y[:7]) is None
    gap=np.array([0.,1.,2.,4.,5.,6.,7.,8.,9.,10.]); assert onset(gap,y)==4
    assert onset(t,np.where(t==4,np.nan,y)) is None
    assert clean(100.35)==100.35 and np.isnan(clean(-999)) and np.isnan(clean(9999))
    assert np.isnan(np.interp([2],[1,3],[3,np.nan])[0])
    row=stat("1","LT_Fwd","v2",t,y,y-2,y-1,np.ones(len(t),bool),"")
    assert row["mae_pp"]==2 and row["bias_pp"]==-2 and row["fds_mae_pp"]==1
    extra=dict(row,case="2",mae_pp=8)
    assert group_summary([row,row,extra],("1","2"),("LT_Fwd",))["v2"]["mae_pp"]==5
    assert classify(9,None)=="miss" and classify(None,None)=="neither" and classify(None,2)=="false_crossing"
    print("Synthetic unit, sustained threshold, missingness, signed error and balanced macro checks passed")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--self-test",action="store_true")
    self_test() if ap.parse_args().self_test else run()
