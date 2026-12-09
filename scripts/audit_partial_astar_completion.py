"""Verify the eight historical dual-module A* cells; never write navigation data."""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile

try:
    from .summarize_fire_combinations import EVENT, METRICS, metric_summary
    from .risk_metric_adjustments import RISK_ADJUSTMENT_NOTE, adjusted_risk_metrics
except ImportError:  # invoked as python scripts/audit_partial_astar_completion.py
    from summarize_fire_combinations import EVENT, METRICS, metric_summary
    from risk_metric_adjustments import RISK_ADJUSTMENT_NOTE, adjusted_risk_metrics


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs/benchmarks/multimodal_oracle_a4_t025_hard_objectnav_person_4global_2local_200ep_s1_20260831"
ORIGINAL_MATRIX = ROOT/"outputs/fire_combination_results_20261102/dual_module_matrix.csv"
MATRIX_SHA = "d7138de5d230fefa9633a6c25ef75215920086dbc420d25b2ca02862157a6dfc"
PREFIX = {"objectnav": {"nearest": 123, "co_ut": 161, "fill": 163, "random": 194},
          "person": {"nearest": 124, "co_ut": 128, "fill": 121, "random": 167}}
TARGET = 200
CONTRACT = "fireworld-risk-v4"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def committed(path, n, *, final=False):
    # A live writer may already have appended the next row, or be part-way through it.
    with path.open(encoding="utf-8") as fh:
        rows = [json.loads(next(fh, "") or "null") for _ in range(n)]
        check(all(isinstance(r, dict) for r in rows), f"missing committed rows: {path}")
        if final:
            check(not fh.read().strip(), f"unexpected rows past final checkpoint: {path}")
    return rows


def key(row):
    return Path(row["scene_id"]).name, str(row["episode_id"])


def validate(cp, rows, plans):
    n = len(rows)
    check(0 < n <= TARGET and cp["episodes_completed"] == n and cp["episodes_planned"] == TARGET,
          "episode totals do not agree")
    check(cp["precision"] == "exact" and cp["metric_contract"] == CONTRACT, "wrong metric contract")
    check([r["episode_number"] for r in rows] == list(range(1, n+1)), "ordinals are not contiguous")
    check(len({key(r) for r in rows}) == n, "duplicate scene/episode identity")
    check(key(rows[-1]) == (Path(cp["last_scene_id"]).name, str(cp["last_episode_id"])),
          "last checkpoint identity mismatch")
    metric_keys = set(cp["metric_sums"])
    check(set(cp["metrics"]) == metric_keys, "checkpoint averages and sums have different keys")
    for r in rows:
        sid = key(r)[0].split(".")[0]
        check(r["risk_source"] == "oracle" and sid in plans and plans[sid] == r["fire_plan_id"],
              f"risk source or fire plan mismatch at ordinal {r['episode_number']}")
        check(set(r["metrics"]) == metric_keys and all(math.isfinite(v) for v in r["metrics"].values()),
              f"invalid metric map at ordinal {r['episode_number']}")
    for name in sorted(metric_keys):
        value = sum(r["metrics"][name] for r in rows)
        check(math.isclose(value, cp["metric_sums"][name], rel_tol=1e-12, abs_tol=1e-10)
              and math.isclose(value/n, cp["metrics"][name], rel_tol=1e-12, abs_tol=1e-10),
              f"checkpoint sums or averages disagree for {name}")


def count_segment(events, records, num_agents, permit_trailing):
    """Match risk events to the *committed* ordinal interval of one attempt only."""
    stopped = [r for r in records if r["diagnostic"]["early_stop"]]
    check(all(r["metrics"]["risk/critical_steps"] == int(r["diagnostic"]["early_stop"])
              for r in records), "unexpected early-stop metric contract")
    check(len(stopped) <= len(events) <= len(stopped) + int(permit_trailing),
          f"{len(events)} log events vs {len(stopped)} committed severe episodes")
    agents_total = 0
    for (step, agents), r in zip(events, stopped):
        check(step + 1 == r["metrics"]["num_steps"], f"event step mismatch at ordinal {r['episode_number']}")
        ids = [int(a) for a in agents]
        check(0 < len(ids) <= num_agents and len(set(ids)) == len(ids)
              and all(0 <= a < num_agents for a in ids), "invalid severe-event agent identifiers")
        agents_total += len(ids)
    return agents_total


def severe_agents(run, status, rows, num_agents, *, annotate_records=False):
    hi = len(rows)
    history = run / "status_history.jsonl"
    attempts = [json.loads(line) for line in history.read_text().splitlines() if line.strip()] if history.is_file() else []
    attempts.append(status)
    check([s["attempt"] for s in attempts] == list(range(1, status["attempt"]+1)), "attempt history has a gap")
    starts = [(s.get("resume") or {}).get("start_episode", 1) for s in attempts]
    check(starts[0] == 1 and starts == sorted(starts) and starts[-1] <= hi+1, "invalid attempt boundaries")
    count = 0
    for i, (s, start, end) in enumerate(zip(attempts, starts, starts[1:] + [hi+1])):
        path = run / ("stdout.log" if i == len(attempts)-1 else f"attempts/attempt_{s['attempt']:02d}_stdout.log")
        # A pre-start failure still has to have an archived log (possibly empty).
        text = path.read_text(errors="replace")
        events = [(int(m[1]), ast.literal_eval(m[2])) for m in EVENT.finditer(text)]
        segment = rows[start-1:end-1]
        count += count_segment(events, segment, num_agents, s.get("status") != "completed")
        if annotate_records:
            # count_segment verified these events against committed rows and
            # their exact step/agent IDs; ignore any trailing uncommitted event.
            event_counts = iter(len(agents) for _, agents in events)
            for r in segment:
                r["audited_critical_agent_steps"] = next(event_counts) if r["diagnostic"]["early_stop"] else 0
    return count


def audit_cell(study, report, master, dataset, planner, baseline_only):
    rid = f"{dataset}__fire-oracle__G-{planner}__L-astar__s-1__n-200"
    run = study/"runs"/rid
    man = read(run/"manifest.json")
    status = read(run/"status.json")
    check(man["run_id"] == rid == status["run_id"] and rid in master["run_ids"], "unexpected manifest/status ID")
    check(man["run"] == dict(condition="fire-oracle", dataset_id=dataset, episodes=200,
                             global_planner=planner, local_planner="astar", seed=1), "wrong run spec")
    payload = {k:v for k,v in man.items() if k != "fingerprint"}
    check(hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
          == man["fingerprint"], "manifest fingerprint mismatch")
    flags = dict(zip(man["command"][2::2], man["command"][3::2]))
    expected = {"--risk_enabled":"1","--risk_source":"oracle","--depth_use_clean":"1","--use_thermal_perception":"1",
                "--risk_hard_constraints_enabled":"1","--fire_world":"1","--fire_world_fire_type":"multi_origin",
                "--fire_world_intensity":"medium","--fire_clock_mode":"step","--local_planner":"astar",
                "--max_episodes":"200","--seed":"1","--num_agents":"2","--nav_mode":planner}
    check(all(flags.get(k) == v for k,v in expected.items()), "wrong study flags")
    check(float(flags["--risk_alpha"]) == 4 and float(flags["--risk_frontier_value_tolerance"]) == .25
          and float(flags["--risk_flame_safety_distance_m"]) == 0, "risk config mismatch")
    check(flags.get("--risk_early_stop_enabled","1") == "1" and
          float(flags.get("--risk_critical_threshold", .8)) == float(flags.get("--risk_early_stop_threshold", .8)),
          "unexpected early-stop threshold contract")
    plans = master["preflight"]["fire_assets"]["plans"]
    live = run/"navigation/metrics"
    cp = read(live/"resume_state.json")
    complete = cp["episodes_completed"] == TARGET and status["status"] == "completed" and status.get("return_code") == 0
    rows = committed(live/"episode_metrics.jsonl", cp["episodes_completed"], final=complete)
    validate(cp, rows, plans)
    pre = PREFIX[dataset][planner]
    if baseline_only:
        check(len(rows) == pre and status["attempt"] == 1, "baseline-only audit requires the untouched historical run")
    else:
        old = report/"prefix"/rid
        old_cp = read(old/"resume_state.json")
        old_rows = committed(old/"episode_metrics.jsonl", pre)
        validate(old_cp, old_rows, plans)
        check(old_rows == rows[:pre], "original committed prefix changed")
    if status["status"] == "completed":
        check(complete and status.get("observed_episodes") == TARGET, "invalid completed launcher status")
    counts = severe_agents(run, status, rows, int(flags["--num_agents"]))
    metrics = metric_summary(rows)
    metrics["sher_10k"] = counts * 10000 / (int(flags["--num_agents"]) * metrics["total_joint_steps"])
    adjusted = adjusted_risk_metrics(metrics, risk_enabled=flags["--risk_enabled"], risk_source=flags["--risk_source"])
    return dict(dataset=dataset, global_planner=planner, local_planner="astar", original=pre,
                episodes=len(rows), target=TARGET, status=status["status"], attempt=status["attempt"],
                final=complete, **{k:metrics[k] for k in METRICS}, critical_agent_steps=counts,
                ahe_episode_macro_pct=metrics["ahe_episode_macro_pct"], **adjusted,
                total_joint_steps=int(metrics["total_joint_steps"]), run_id=rid,
                checkpoint_updated_at=cp["updated_at"])


def publish(path, text):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        stream.write(text)
        temporary = stream.name
    os.replace(temporary, path)


def csv_payload(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def recorded_path(path):
    path = path.resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def updated_matrix(results, study):
    """Refresh exactly the eight target cells; preserve the rest of the November matrix."""
    expected = {(d,p,"astar") for d,ps in PREFIX.items() for p in ps}
    key3 = lambda r: (r["dataset"], r["global_planner"], r["local_planner"])
    by_key = {key3(r):r for r in results}
    check(len(results) == len(by_key) and set(by_key) == expected, "wrong replacement matrix scope")
    check(all(r["final"] and r["episodes"] == TARGET and r["status"] == "completed" for r in results),
          "refusing to build final matrix from partial results")
    check(hashlib.sha256(ORIGINAL_MATRIX.read_bytes()).hexdigest() == MATRIX_SHA,
          "historical source matrix changed")
    with ORIGINAL_MATRIX.open(encoding="utf-8-sig", newline="") as fh:
        old = list(csv.DictReader(fh))
    check(len(old) == len({key3(r) for r in old}) == 30, "unexpected original matrix")
    seen = set()
    for row in old:
        k = key3(row)
        if k not in expected:
            continue
        new = by_key[k]
        check(row["run_id"] == new["run_id"] and row["study"] == STUDY.name
              and row["completion"] == "partial" and int(row["episodes_completed"]) == new["original"],
              f"unexpected original run for {k}")
        seen.add(k)
        run = study/"runs"/new["run_id"]
        paths = {"run_dir":run, "manifest_path":run/"manifest.json", "checkpoint_path":run/"navigation/metrics/resume_state.json",
                 "episode_records_path":run/"navigation/metrics/episode_metrics.jsonl", "stdout_path":run/"stdout.log"}
        row.update({field:recorded_path(path) for field,path in paths.items()})
        row.update(episodes_completed=TARGET, recorded_status="completed", attempt=new["attempt"], return_code=0,
                   completion="complete", validity="v4_observed", last_checkpoint_at=new["checkpoint_updated_at"],
                   sher_audit="severe_agent_and_zero_based_step_verified_across_attempt_logs",
                   task_metric_source="checkpointed_episode_jsonl")
        row.update({name:new[name] for name in (*METRICS,"ahe_episode_macro_pct","critical_agent_steps","total_joint_steps")})
    check(seen == expected, "incomplete matrix update")
    for row in old:
        row.update(adjusted_risk_metrics(row, risk_enabled=row["risk_enabled"], risk_source=row["risk_source"]))
    return old


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--report-dir", type=Path, default=None, help="report folder containing prefix/")
    parser.add_argument("--output-dir", type=Path, help="export destination (defaults to report folder; existing files are never overwritten)")
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--baseline-only", action="store_true", help="verify untouched August checkpoints without prefix copies")
    opts.add_argument("--export-final", "--export", action="store_true",
                      help="export only after all eight cells finish, otherwise exit 3")
    args = parser.parse_args(argv)
    report = args.report_dir or args.study/"reports/astar_resume_20261123"
    master = read(args.study/"study_manifest.json")
    results = []
    for dataset, planners in PREFIX.items():
        for planner in planners:
            try:
                row = audit_cell(args.study, report, master, dataset, planner, args.baseline_only)
            except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
                parser.exit(2, f"{dataset}/{planner}: audit failed: {exc}\n")
            results.append(row)
            print(f"{dataset:9} {planner:8} {row['episodes']:3}/{TARGET}  "
                  f"original {row['original']:3}, +{row['episodes']-row['original']:2}  {row['status']}")
    total = sum(r["episodes"] for r in results)
    print(f"{sum(r['final'] for r in results)}/8 final; {total}/1600 committed; {1600-total} remaining.")
    if args.export_final:
        if not all(r["final"] for r in results):
            print("No final tables written: some cells remain incomplete.")
            return 3
        matrix = updated_matrix(results, args.study)  # validate all three outputs before publishing
        report = args.output_dir or report
        for name in ("final_metrics.csv", "dual_module_matrix.csv", "completion_audit.json"):
            if (report/name).exists():
                parser.error(f"{report/name} already exists; use a fresh --output-dir")
        report.mkdir(parents=True, exist_ok=True)
        publish(report/"final_metrics.csv", csv_payload(results))
        publish(report/"dual_module_matrix.csv", "\ufeff" + csv_payload(matrix))
        publish(report/"completion_audit.json", json.dumps(
            dict(completed_at=datetime.now(timezone.utc).isoformat(), study=str(args.study.resolve()),
                 historical_matrix=dict(path=recorded_path(ORIGINAL_MATRIX), sha256=MATRIX_SHA,
                                        replaced_cells=len(results), unchanged_cells=len(matrix)-len(results)),
                 severe_event_logs_by_run={r["run_id"]:[
                     recorded_path(args.study/"runs"/r["run_id"]/f"attempts/attempt_{i:02d}_stdout.log")
                     for i in range(1,r["attempt"])] + [recorded_path(args.study/"runs"/r["run_id"]/"stdout.log")]
                     for r in results},
                 checks=["historical semantic prefix", "complete ordinal ranges", "unique scene/episode pairs",
                         "registered fire plan IDs", "per-metric exact sums", "severe agent events aligned by attempt"],
                 metrics="as in summarize_fire_combinations: step-weighted AHE; SHER per 10k agent steps",
                 risk_adjustment=RISK_ADJUSTMENT_NOTE,
                 cells=results), indent=2, allow_nan=False) + "\n")
        print(report/"final_metrics.csv")
        print(report/"dual_module_matrix.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
