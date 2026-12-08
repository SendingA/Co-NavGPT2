"""Independent matched-time audit of Test 03 (fan off) and held-out Test 05 (fan on).

Run after score_nist_nrc05_holdout.py. Compare the changes in measurements
and native predictions, not just their separate errors. No calibration.
"""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "outputs/validation"
PATHS = {case: VAL / f"nist_nrc_test{case}_fireworld" for case in ("03", "05")}
COLS = {"NIST": "measured_pct_per_m", "FDS": "fds_interp_pct_per_m",
        "FireWorld": "fireworld_pct_per_m"}


def table(path):
    with path.open(newline="") as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    result = {row["time_s"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate time in {path}")
    return result


def main():
    rows = {case: table(path / "aligned_three_way.csv") for case, path in PATHS.items()}
    times = sorted(rows["03"].keys() & rows["05"].keys())
    if not times:
        raise ValueError("No matched timestamps across both tests")
    report = {"units": "percentage points of visible light transmission (% per metre)",
              "convention": "Positive model minus measured means too transparent. Positive Test05 minus Test03 means Test05 is more transparent.",
              "matched_samples": len(times), "matched_window_s": [times[0], times[-1]],
              "windowing": "all: common valid timestamps; early/late intervals inclusive and chosen before unblinding.",
              "paired_changes_test05_minus_test03": {}, "fireworld_error_by_case": {},
              "note": "Different experimental runs, not a causal estimate of the fan effect."}
    for name, col in COLS.items():
        delta = {t: rows["05"][t][col] - rows["03"][t][col] for t in times}
        report["paired_changes_test05_minus_test03"][name] = {
            "mean_pp": mean(delta.values()), "mean_abs_pp": mean(map(abs, delta.values())),
            "max_abs_pp": max(map(abs, delta.values())),
            "early_mean_pp": mean(delta[t] for t in times if 0 <= t <= 300),
            "late_mean_pp": mean(delta[t] for t in times if 1200 <= t <= 1800)}
    for case in rows:
        err = {t: row[COLS["FireWorld"]] - row[COLS["NIST"]] for t, row in rows[case].items()}
        report["fireworld_error_by_case"][case] = {
            "mae_pp": mean(map(abs, err.values())),
            "early_mean_pp": mean(e for t, e in err.items() if 0 <= t <= 300),
            "late_mean_pp": mean(e for t, e in err.items() if 1200 <= t <= 1800)}
    src = {name: hashlib.sha256((path / "aligned_three_way.csv").read_bytes()).hexdigest()
           for name, path in PATHS.items()}
    report["input_aligned_csv_sha256"] = src
    raw_dir = ROOT / "data/raw/nist_nrc_test05_transmission"
    urls = {
        "NIST_NRC_Test_05_file_1.csv": ("exp/704e0d91f15088ae41c6a30a662a7524bf5ff4e8/NIST_NRC/"),
        "NIST_NRC_05_devc.csv": ("out/882194950ce79028ece37ca425642227698654f5/NIST_NRC/"),
        "NIST_NRC_05_git.txt": ("out/882194950ce79028ece37ca425642227698654f5/NIST_NRC/"),
        "NIST_NRC_05.fds": ("fds/c444053894debec107e7078c6c90c70ffaaf030c/Validation/NIST_NRC/FDS_Input_Files/"),
    }
    report["raw_test05_provenance"] = {
        name: {"url": "https://raw.githubusercontent.com/firemodels/" + url + name,
               "sha256": hashlib.sha256((raw_dir / name).read_bytes()).hexdigest()}
        for name, url in urls.items()}
    # Recompute all three primary held-out magnitude measures without importing
    # any implementation from the scorer before publishing this second audit.
    scored = json.loads((PATHS["05"] / "comparison_summary.json").read_text())["fireworld"]
    checked = report["fireworld_error_by_case"]["05"]
    for k, other in [("mae_pp", scored["mae_pp"]), ("early_mean_pp", scored["early"]["mean_bias_pp"]),
                     ("late_mean_pp", scored["late"]["mean_bias_pp"])]:
        if abs(checked[k] - other) > 1e-8:
            raise ValueError(f"Held-out statistic does not reproduce: {k}")
    out = PATHS["05"] / "cross_case_audit.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
