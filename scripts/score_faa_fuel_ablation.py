"""Post-seal scorer of fixed B707 fuel ablation predictions (no fitting).

Run without arguments after running the prediction and sealing step. Importing
this module does not read experimental or solver data, local or remote.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.faa_resin_cases import CASES, CHANNELS, HOLDOUT, STATIC, get_case

DEST = ROOT / "outputs/validation/faa_fuel_ablation_v1"
PROTOCOL = DEST / "protocol.json"
SEAL = DEST / "predictions_seal.json"
ARMS = ("generic", "yield_only", "material")
MODELS = (*ARMS, "fds", "clear_air")
LABEL = {"observed": "Measurement", "generic": "Generic", "yield_only": "Yield only",
         "material": "Material", "fds": "Archived FDS", "clear_air": "Clear air"}
STYLE = {"observed": ("#202124", "-", 2.0), "generic": ("#0072B2", "--", 1.7),
         "yield_only": ("#009E73", "-.", 1.6), "material": ("#D55E00", "-", 1.8),
         "fds": ("#9467BD", "--", 1.3), "clear_air": ("#777777", ":", 1.1)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def pred_path(case):
    return DEST / f"test{case}_predictions.csv"


def verified_protocol():
    # Before even resolving the decks/URLs: require ALL local predictions and
    # the actual scoring code in the same manifest, not merely a valid subset.
    files = json.loads(SEAL.read_text())["files"]
    needed = [PROTOCOL, Path(__file__).resolve(), *(pred_path(i) for i in CASES)]
    if not isinstance(files, dict) or any(str(p.relative_to(ROOT)) not in files for p in needed):
        raise ValueError("Incomplete prediction seal (requires protocol, scorer and all predictions)")
    for name, expected in files.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError(f"Seal verification failed for {name}")
    protocol = json.loads(PROTOCOL.read_text())
    if ([str(i) for i in protocol["unopened_holdout_cases"]] != list(HOLDOUT)
            or list(map(str, protocol["known_diagnostic"])) != ["1"]
            or set(protocol["paired_arms"]) != set(ARMS)):
        raise ValueError("Case or arm definition does not match the registered protocol")
    return protocol


def get_raw(url, optional=False):
    # Compare an existing cache with bytes at the immutable commit; never use
    # unverified local files. Only 404 suppresses the optional FDS comparator.
    try:
        with urlopen(url, timeout=45) as resp:
            blob = resp.read()
    except HTTPError as exc:
        if optional and exc.code == 404:
            return None, {"url": url, "status": "HTTP 404"}
        raise
    out = STATIC / url.rsplit("/", 1)[1]
    hashed = sha256(blob).hexdigest()
    if out.exists():
        if digest(out) != hashed:
            raise ValueError("Cached source differs from pinned remote: " + str(out))
    else:
        with out.open("xb") as fp:
            fp.write(blob)
    return out, {"url": url, "sha256": hashed, "path": str(out.relative_to(ROOT))}


def reference(path, solver):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.reader(fp))
    names = [k.strip() for k in rows[int(solver)]]
    ix = [names.index(k) for k in ("Time", *CHANNELS)]
    units = [rows[1-int(solver)][i].strip() for i in ix]
    if units != ["s", *(["%/m"]*len(CHANNELS))]:
        raise ValueError(f"Unknown clock or transmission units in {path}: {units}")
    def value(row, i):
        try:
            return float(row[i])
        except (ValueError, IndexError):
            return np.nan
    data = np.array([[value(row, i) for i in ix] for row in rows[2:] if any(s.strip() for s in row)])
    ts = data[:, 0]
    if not np.isfinite(ts).all() or not np.all(np.diff(ts) > 0):
        raise ValueError(f"Invalid timestamps in {path}")
    return {k: (ts, data[:, j]) for j, k in enumerate(CHANNELS, 1)}


def predictions(path, declared_clock):
    with path.open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    if {r["channel"] for r in rows} != set(CHANNELS):
        raise ValueError(f"Unexpected beam list: {path}")
    out = {}
    for k in CHANNELS:
        part = [r for r in rows if r["channel"] == k]
        t = np.array([float(r["time_s"]) for r in part])
        vals = {a: np.array([float(r[a]) for r in part]) for a in ARMS}
        if not np.array_equal(t, declared_clock) or not all(np.isfinite(v).all() for v in vals.values()):
            raise ValueError(f"Missing, nonfinite, or unsorted predictions in {path}: {k}")
        out[k] = (t, vals)
    return out


def onset(clock, series):
    start = prev = None
    for t, v in zip(clock, series):
        if not np.isfinite(v) or v > 90:
            start = prev = None
            continue
        if prev is None or t - prev > 1.01 + 1e-9:
            start = t
        prev = t
        if t - start >= 5.0 - 1e-9:
            return float(start)
    return None


def compare(t, obs, y):
    valid = np.isfinite(obs) & np.isfinite(y)
    if not valid.any():
        return None
    # Apply the same availability mask to both onsets. NaNs reset runs.
    d = y[valid] - obs[valid]
    a = onset(t, np.where(valid, obs, np.nan))
    b = onset(t, np.where(valid, y, np.nan))
    how = ("hit" if b is not None else "miss") if a is not None else (
        "false_alarm" if b is not None else "true_negative")
    return {"n": int(valid.sum()), "from_s": float(t[valid][0]), "to_s": float(t[valid][-1]),
            "mae_pp": float(np.abs(d).mean()), "bias_pp": float(d.mean()),
            "observed_onset_s": a, "predicted_onset_s": b, "onset_class": how,
            "absolute_onset_error_s": None if how != "hit" else abs(b-a)}


def mean(xs):
    return float(np.mean(xs)) if xs else None


def summarize_beams(rows):
    errors = [r["absolute_onset_error_s"] for r in rows if r["onset_class"] == "hit"]
    return {"n_beams": len(rows), "mae_pp": mean([r["mae_pp"] for r in rows]),
            "bias_pp": mean([r["bias_pp"] for r in rows]),
            "onsets": {k: sum(r["onset_class"] == k for r in rows)
                       for k in ("hit", "miss", "false_alarm", "true_negative")},
            "mean_absolute_onset_error_paired_s": mean(errors)}


def write_csv(path, headers, records):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(records)


def run():
    protocol = verified_protocol()  # First data access gate
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(11.8, 6.15), sharex=True, sharey=True)
    metrics, aligned = [], []
    report = {"prediction_seal_sha256": digest(SEAL), "protocol_sha256": digest(PROTOCOL),
              "primary": protocol["primary"], "secondary": protocol["secondary"],
              "bias_convention": "prediction minus measurement (positive = too transparent)",
              "reference_sampling": "Finite raw observations, including >100, in [0,180]. Linear interpolation to observation times; no extrapolation, smoothing, or renormalization. FDS coverage is comparator-only.",
              "cases": {}, "heldout": {}}
    for i in CASES:
        case = get_case(i)
        pred = predictions(pred_path(i), case.times_s)
        obsfile, obsmeta = get_raw(case.experiment_url)
        fdsfile, fdsmeta = get_raw(case.fds_url, optional=True)
        obs_ref = reference(obsfile, False)
        fds_ref = reference(fdsfile, True) if fdsfile is not None else None
        case_report = {"description": case.description, "heldout": i in HOLDOUT,
                       "sources": {"measurement": obsmeta, "fds": fdsmeta},
                       "measurements": {}, "by_model": {}}
        report["cases"][i] = case_report
        for j, k in enumerate(CHANNELS):
            t, obs = obs_ref[k]
            tp, curves = pred[k]
            keep = (t >= 0) & (t <= 180) & (t >= tp[0]) & (t <= tp[-1])
            t, obs = t[keep], obs[keep]
            vals = {a: np.interp(t, tp, v, left=np.nan, right=np.nan) for a, v in curves.items()}
            vals["fds"] = np.interp(t, *fds_ref[k], left=np.nan, right=np.nan) if fds_ref else np.full(len(t), np.nan)
            vals["clear_air"] = np.full(len(t), 100.)
            if not np.isfinite(obs).any():
                raise ValueError(f"No measurements in window for case {i} {k}")
            case_report["measurements"][k] = {"n_finite": int(np.isfinite(obs).sum()),
                "n_above_100": int(np.sum(obs > 100)), "min": float(np.nanmin(obs)),
                "max": float(np.nanmax(obs)), "observed_onset_s": onset(t, obs)}
            for m, y in vals.items():
                stats = compare(t, obs, y)
                if stats is not None:
                    metrics.append({"case": i, "heldout": i in HOLDOUT, "channel": k, "model": m, **stats})
            for n, sec in enumerate(t):
                row = {m: (float(v[n]) if np.isfinite(v[n]) else None) for m, v in {"observed":obs, **vals}.items()}
                aligned.append({"case":i, "channel":k, "time_s":float(sec), **row})
            if i in HOLDOUT:
                ax = axs[HOLDOUT.index(i), j]
                for m, v in {"observed": obs, **vals}.items():
                    color, ls, lw = STYLE[m]
                    ax.plot(t, v, color=color, ls=ls, lw=lw, label=LABEL[m],
                            zorder=4 if m=="observed" else 2)
                ax.set_title(f"Test {i} ({case.description}) · {k}")
                ax.grid(alpha=.17)
        for m in MODELS:
            take = [r for r in metrics if r["case"] == i and r["model"] == m]
            case_report["by_model"][m] = summarize_beams(take)
    for m in MODELS:
        held = [r for r in metrics if r["case"] in HOLDOUT and r["model"] == m]
        agg = summarize_beams(held)
        case_means = [report["cases"][i]["by_model"][m] for i in HOLDOUT]
        for key in ("mae_pp", "bias_pp"):
            agg[key] = mean([r[key] for r in case_means if r[key] is not None])
        agg["n_cases"] = sum(bool(item["n_beams"]) for item in case_means)
        report["heldout"][m] = agg
    baseline = report["heldout"]["generic"]["mae_pp"]
    treated = report["heldout"]["material"]["mae_pp"]
    report["paired_material_minus_generic_mae_pp"] = treated - baseline
    report["relative_material_mae_reduction_percent"] = 100*(baseline-treated)/baseline if baseline else None
    plt.setp(axs, xlim=(0,180)); fig.supxlabel("Time (s)")
    fig.supylabel("Transmission (% per metre)")
    handles, labels = axs[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5,1.), ncol=6, frameon=False)
    fig.tight_layout(rect=(.02,.03,1,.94))
    fig.savefig(DEST/"holdouts.png", dpi=180)
    fig.savefig(DEST/"holdouts.pdf")
    plt.close(fig)
    write_csv(DEST/"metrics.csv", list(metrics[0]), metrics)
    write_csv(DEST/"aligned.csv", ("case", "channel", "time_s", "observed", *MODELS), aligned)
    (DEST/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["heldout"], indent=2))


if __name__ == "__main__":
    run()
