"""Audit direct spread observables and score the separate, *global* PMMA fire-growth comparator.

No flame fronts are inferred from HRR, video thumbnails, heat flux, or gas-phase flame height.
Run from any directory with Python + NumPy; --offline reuses the output's source cache.
"""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from html.parser import HTMLParser
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "outputs/validation/fireworld_three_physics_v1/spread"
REVS = dict(fds="c444053894debec107e7078c6c90c70ffaaf030c",
            exp="704e0d91f15088ae41c6a30a662a7524bf5ff4e8",
            out="882194950ce79028ece37ca425642227698654f5")
GROUP = "NIST_NRC_Parallel_Panels"
FCD = "https://www.nist.gov/el/fcd/vertical-upward-flamespread-parallel-panels/"
GRID = "PMMA_60_kW_2_cm"
TESTS = ("Test4_PMMA_R4", "Test5_PMMA_R5", "Test7_PMMA_R6")


def github(repo, path):
    return f"https://raw.githubusercontent.com/firemodels/{repo}/{REVS[repo]}/{path}"


class TextNodes(HTMLParser):
    def __init__(self):
        super().__init__()
        self.nodes = []

    def handle_data(self, data):
        if data.strip():
            self.nodes.append(data.strip())


def burner_off_minutes(page):
    html = TextNodes()
    html.feed(page)
    nodes = html.nodes
    table = nodes[nodes.index("Summary of Observed Test Events"):nodes.index("Table 5.")]
    i = table.index("Burner Off")
    return float(table[i-1])


def table(data, exp=False):
    rows = list(csv.reader(io.StringIO(data)))
    labels, units = (rows[0], rows[1]) if exp else (rows[1], rows[0])
    assert len(set(labels)) == len(labels) and len(labels) == len(units)
    arr = np.array(rows[2:], dtype=float)
    by = dict(zip(labels, arr.T))
    assert np.isfinite(by["Time"]).all() and (np.diff(by["Time"]) > 0).all()
    return by, dict(zip(labels, units))


def arrival(t, values, threshold, duration):
    """First sample of a continuous run at/above threshold lasting at least duration."""
    start = None
    for at, value in zip(t, values):
        if np.isfinite(value) and value >= threshold:
            if start is None:
                start = at
            if at - start >= duration:
                return float(start)
        else:
            start = None
    return None


def save_csv(file, rows):
    with file.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def run(output, offline):
    cache = output / "sources"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {}
    oldfile = output / "provenance.json"
    prior = json.loads(oldfile.read_text()) if oldfile.exists() else {}

    def get(name, url):
        dest = cache / name
        if not dest.exists():
            if offline:
                raise FileNotFoundError(dest)
            with urlopen(Request(url, headers={"User-Agent": "FireWorld-scientific-validation/1"}), timeout=45) as src:
                dest.write_bytes(src.read())
        data = dest.read_bytes()
        digest = sha256(data).hexdigest()
        if name in prior and (prior[name]["sha256"] != digest or prior[name]["url"] != url):
            raise ValueError(f"Cached input does not match manifest: {name}")
        manifest[name] = {"url": url, "sha256": digest}
        return data.decode("cp1252" if name == "nist_pmmapanel_readme.txt" else "utf-8-sig")

    mapping = list(csv.DictReader(io.StringIO(get("FDS_validation_dataplot_inputs.csv",
                github("fds", "Utilities/Python/FDS_validation_dataplot_inputs.csv")))))
    catalog = Counter(x["Dataname"] for x in mapping if x["Quantity"] == "Rate of Spread")
    pairs = [x for x in mapping if x["Dataname"] == "NIST/NRC Parallel Panels"]
    assert set(x["Quantity"] for x in pairs) == {"Heat Release Rate"}

    record = json.loads(get("nist_pmmapanel_record.json",
                           "https://data.nist.gov/rmm/records/mds2-2812"))["ResultData"][0]
    readme = get("nist_pmmapanel_readme.txt", "https://data.nist.gov/od/ds/mds2-2812/README.md")
    assert "after sustained flaming" in readme and "Photographs and video" in readme
    r1_url = FCD+"test1pmmar1"
    r1 = TextNodes()
    r1.feed(get("Test1_PMMA_R1.html", r1_url))
    assert "rhs panel does not ignite until 10 min after burner ignition" in " ".join(r1.nodes).lower()
    save_csv(output/"nist_panel_receiver_events.csv", [dict(
        case="Test1_PMMA_R1", receiver="right-hand PMMA panel", time_zero="propane burner ignition",
        observed_ignition=True, approximate_time_s=600, fds_s="", fireworld_s="", source=r1_url,
        scope="NIST test description, not a bracket or exact timestamp; no matched R1 receiver prediction; "
              "a directly exposed panel is not evidence of flame jumping between two objects.")])
    deck = get(GRID+".fds", github("fds", f"Validation/{GROUP}/FDS_Input_Files/{GRID}.fds"))
    assert "0.15,0.15,0.01,2.43, POINTS=50" in deck and "SPEC_ID='MMA'" in deck
    fds, fu = table(get(GRID+"_hrr.csv", github("out", f"{GROUP}/{GRID}_hrr.csv")))
    dev, du = table(get(GRID+"_devc.csv", github("out", f"{GROUP}/{GRID}_devc.csv")))
    version = get(GRID+"_git.txt", github("out", f"{GROUP}/{GRID}_git.txt")).strip()
    assert fu["Time"] == "s" and fu["HRR"] == "kW" and fu["MLR_PROPANE"] == "kg/s"
    assert "F=0.50" in deck and fds["MLR_PROPANE"][-1] > 0
    cases, hrr_rows, arrivals = [], [], []
    for test in TESTS:
        exp, eu = table(get(test+".csv", github("exp", f"{GROUP}/{test}.csv")), exp=True)
        assert eu == {"Time":"s", "HRR":"kW", **{f"HF{i}":"kW/m2" for i in range(1,13)}}
        off = burner_off_minutes(get(test+".html", FCD+test.lower().replace("_","")))
        # Shared, fixed-resolution calculation, no case-dependent time/scale fit; R6 used a different fill.
        ft, fh = fds["Time"], fds["HRR"]
        t = exp["Time"]
        idx = (t >= ft[0]) & (t <= ft[-1]) & np.isfinite(exp["HRR"])
        t, obs = t[idx], exp["HRR"][idx]
        pred = np.interp(t, ft, fh)
        assert len(t) >= 2 and np.allclose(np.diff(t), 10)
        err = pred-obs
        cases.append(dict(case=test, fds_grid_cm=2, measured_burner_off_s=round(off*60, 3),
            material_flame_established_by_off="yes_as_protocol_upper_bound_not_exact_onset",
            archive_paired_to_this_grid_in_plot=any(x["d1_Filename"].endswith(test+".csv") and
                                           x["d2_Filename"].endswith(GRID+"_hrr.csv") for x in pairs),
            observation_start_s=t[0], observation_end_s=t[-1], observed_samples=len(t),
            exp_peak_kw=max(obs), fds_peak_kw=max(pred), exp_t_peak_s=t[np.argmax(obs)],
            fds_t_peak_s=t[np.argmax(pred)], hrr_mae_kw=float(np.abs(err).mean()),
            hrr_bias_kw=float(err.mean()), hrr_peak_error_pct=float(100*(max(pred)-max(obs))/max(obs)),
            fds_minus_exp_tpeak_s=float(t[np.argmax(pred)]-t[np.argmax(obs)]),
            fireworld_hrr_kw="", independently_observed_front_times=0))
        hrr_rows.extend(dict(case=test, time_s=ts, exp_kw=x, fds_2cm_kw=y) for ts,x,y in zip(t,obs,pred))

    for n, z in enumerate(np.linspace(.01, 2.43, 50), 1):
        label = f"MLR-{n}"
        assert du["Time"] == "s" and du[label] == "kg/s/m2"
        for threshold in (0.0005, 0.001, 0.002):
            hit = arrival(dev["Time"], dev[label], threshold, 5)
            arrivals.append(dict(device=label, nominal_z_m=round(z, 6), threshold_kg_m2_s=threshold,
                sustain_s=5, fds_pyrolysis_onset_s=hit, observed_until_s=float(dev["Time"][-1]),
                status="observed_in_FDS" if hit is not None else "right_censored_in_FDS",
                measured_pyrolysis_onset_s="", fireworld_pyrolysis_onset_s=""))

    save_csv(output/"pmma_fire_growth_context.csv", cases)
    save_csv(output/"pmma_matched_hrr.csv", hrr_rows)
    save_csv(output/"fds_only_pyrolysis_onsets.csv", arrivals)
    summary = dict(
        direct_comparison=dict(campaign="NIST parallel panel PMMA; R4, R5, R6",
            measured_cases=len(TESTS), n_cases_with_tabulated_front_times=0,
            n_triply_matched_front_cases=0, n_triply_matched_secondary_ignition_cases=0,
            timing_mae_s=None, spread_rate_error=None, detection_scores=None,
            note="Null means not estimable, not no fires. No event clock for individual material locations or secondary target. "
                 "Time zero is the primary burner; cutoff is not the panel's ignition time."),
        source_inventory=dict(fds_archive_fingerprint=version, nist_data_doi=record["doi"],
            datasets_mapped_under_rate_of_spread=dict(catalog), n_parallel_panel_plot_rows=len(pairs),
            nist_pmmapanel_datafile_names=[x["filepath"] for x in record["components"]],
            scope="Counts describe the named official plot category and audited files, not all experiments or videos."),
        receiver_event=dict(case="Test1_PMMA_R1", nist_rhs_panel_reported_ignition_s_approx=600,
            matched_predictions=0, note="Separate test outside R4/R5/R6. Nominal whole minutes relative to burner "
            "start; target-specific, not a front trajectory, and source/target causal route is not identified."),
        fire_growth_context=dict(model="The same 2 cm FDS calculation for three experimental replicates, "
                "not three independent predictions. Only R5 is paired to the 2 cm case in the official plotting row.",
            units="kW; seconds from burner start; score unshifted on observed 10 s samples in overlap, no extrapolation.",
            forcing="FDS final burner ramp factor is 0.50 at 130 s; positive propane outflow persists to 600 s. "
                    "NIST shut off the burner after sustained panel flaming. Different burner fills in R4/R5 vs R6. "
                    "These are not exact matched forcing or a clean spread test.",
            fds_last_propane_kg_s=float(fds["MLR_PROPANE"][-1]),
            validation="Total HRR (including the burner) and time of peak are not local front/ignition measurements.",
            fireworld="Native normalized voxel fuel/flame and heat gain do not expose calorimetric HRR or panel MMA kg/m2/s; "
                      "no independently characterized PMMA/propane panel adapter in this comparison."),
        fds_pyrolysis_context=dict(thresholds_kg_m2_s=[.0005,.001,.002], min_duration_s=5,
            meaning="First sampled sustained local MMA surface mass flux; not a visible flame or measured ignition. "
                    "Device coordinates are the nominal deck line samples, not measured surface locations."),
        next="Annotate surface-attached sustained flaming at fixed material coordinates from calibrated, time-stamped video "
             "(independent labels and timing uncertainty); export the same observable from both models. Score onset MAE "
             "with hits/misses/false positives and censoring, front-position MAE in metres and segment-speed error. "
             "Do not use rendered gas-phase flame tips or whole-fire HRR as material front.")
    (output/"pmma_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    oldfile.write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    print(f"{len(cases)} NIST PMMA replicates, {len(hrr_rows)} common-time HRR pairs, "
          f"{len(arrivals)} FDS-only device/threshold rows; 0 measured pointwise fronts in these CSVs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    run(a.output, a.offline)
