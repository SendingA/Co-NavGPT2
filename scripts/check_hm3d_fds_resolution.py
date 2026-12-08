"""Refine only FDS IJK on one registered HM3D case; write native, fixed-XYZ diagnostics."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

if __package__:
    from . import run_hm3d_fds_solver as solver
else:
    import run_hm3d_fds_solver as solver


def refine_deck(text, coarse_ijk):
    """Keep the exported physical geometry, device XYZ, sources and timestep policy untouched."""
    pattern = re.compile(r"(?im)^(\s*&MESH\s+IJK\s*=\s*)(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
    matches = list(pattern.finditer(text))
    if len(matches) != 1 or [int(x) for x in matches[0].groups()[1:]] != list(coarse_ijk):
        raise ValueError("Expected the single mesh of the registered case")
    return pattern.sub(lambda m: m[1] + ",".join(str(2 * n) for n in coarse_ijk), text)


def load_case(experiment, case_id):
    case = experiment / "cases" / case_id
    meta = json.loads((case / "case.json").read_text())
    deck = case / meta["deck_file"]
    if meta["case_id"] != case_id or meta["deck_sha256"] != solver.sha256(deck):
        raise ValueError(f"Case/deck provenance mismatch for {case_id}")
    return meta, deck


def refine(experiment, case_id, threads):
    meta, deck = load_case(experiment, case_id)
    folder = experiment / "resolution_check" / case_id
    content = refine_deck(deck.read_text(), meta["grid"]["fds_ijk"])
    folder.mkdir(exist_ok=False, parents=True)
    refined = folder / "fine.fds"
    refined.write_text(content)
    solver.run(refined, folder / "fine", threads=threads)


def read_numeric_table(path):
    with path.open(newline="") as f:
        next(f)  # official units row
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No data in {path}")
    return rows


def summarize_run(meta, out, expected_deck, factor):
    run = json.loads((out / "run_manifest.json").read_text())
    chid = run["chid"]
    if run["status"] != "completed" or run["deck_sha256"] != solver.sha256(expected_deck):
        raise ValueError(f"No matching completed solve in {out}")
    hrr = [(float(r["Time"]), float(r["HRR"])) for r in read_numeric_table(out / f"{chid}_hrr.csv")]
    schedule = meta["source"]["schedule_kw"]
    if hrr[0][0] != 0 or abs(hrr[-1][0] - meta["duration_s"]) > 1.e-4:
        raise ValueError("HRR does not cover the requested time interval")
    # Official FDS-6.11.2/Source/dump.f90 DUMP_HRR: Q_DOT_SUM is divided by the
    # elapsed time since the preceding HRR dump. Weight right-hand bin means.
    measured_kj = sum((t1 - t0) * q1 for (t0, _), (t1, q1) in zip(hrr, hrr[1:]))
    nominal_kj = sum((t1 - t0) * (q1 + q0) * .5 for (t0, q0), (t1, q1) in zip(schedule, schedule[1:]))
    steps = read_numeric_table(out / f"{chid}_steps.csv")[-1]
    dt_dx = meta["grid"]["voxel_m"] / factor
    # Approximate ambient air properties (kg/m3, kJ/kg/K), standard gravity.
    peak_nominal = max(q for _, q in schedule)
    rho, cp, kelvin, g = 1.2, 1.005, 273.15 + meta["ambient_c"], 9.81
    dstar = (peak_nominal / (rho * cp * kelvin * math.sqrt(g))) ** .4
    row = {
        "case_id": meta["case_id"], "dx_m": dt_dx,
        "mesh_cells": math.prod(meta["grid"]["fds_ijk"]) * factor**3,
        "duration_s": hrr[-1][0], "nominal_peak_kw": peak_nominal,
        "realized_peak_interval_mean_kw": max(q for _, q in hrr), "nominal_energy_kj": nominal_kj,
        "realized_energy_kj": measured_kj, "energy_delta_percent": 100 * (measured_kj / nominal_kj - 1),
        "nominal_dstar_m": dstar, "nominal_dstar_over_dx": dstar / dt_dx,
        "threads": run["threads"], "native_steps": int(steps["Time Step"]),
        "run_wall_s": run["wall_seconds"], "solver_logged_cpu_s": float(steps["CPU Time"]),
        "fds_version": run["fds_version"], "deck_sha256": run["deck_sha256"],
    }
    devices = read_numeric_table(out / f"{chid}_devc.csv")
    for probe in meta["probes"]:
        for tag, label in [("T", "peak_c"), ("K", "peak_inv_m")]:
            name = probe["id"]
            row[name + "_" + label] = max(float(r[name + "_" + tag]) for r in devices)
    return row


def save_rows(path, rows):
    if not rows:
        raise ValueError("No runs to summarize")
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(path)


def summarize(experiment, case_id=None):
    if case_id is None:
        rows = []
        for c in sorted((experiment / "cases").iterdir()):
            meta, deck = load_case(experiment, c.name)
            rows.append(summarize_run(meta, experiment / "runs" / c.name, deck, 1))
        save_rows(experiment / "fds_solver_summary.csv", rows)
    else:
        meta, deck = load_case(experiment, case_id)
        folder = experiment / "resolution_check" / case_id
        fine = folder / "fine.fds"
        if fine.read_text() != refine_deck(deck.read_text(), meta["grid"]["fds_ijk"]):
            raise ValueError("Fine deck differs from registered reference beyond IJK")
        rows = [summarize_run(meta, experiment / "runs" / case_id, deck, 1),
                summarize_run(meta, folder / "fine", fine, 2)]
        save_rows(folder / "coarse_fine.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("--experiment", type=Path, required=True)
    r.add_argument("--case-id", required=True)
    r.add_argument("--threads", type=int, default=2)
    s = sub.add_parser("summarize")
    s.add_argument("--experiment", type=Path, required=True)
    s.add_argument("--case-id", help="summarize refinement of one case, otherwise all baseline solves")
    args = p.parse_args()
    if args.action == "run":
        refine(args.experiment, args.case_id, args.threads)
    else:
        summarize(args.experiment, args.case_id)


if __name__ == "__main__":
    main()
