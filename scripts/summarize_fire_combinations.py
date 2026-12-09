#!/usr/bin/env python3
"""Audit recorded fire experiments and export module/planner combination tables.

Reads existing manifests, checkpoints, compact episode records and event logs.
Never launches experiments or modifies their source artifacts. Uses stdlib only.
"""
from __future__ import annotations

import argparse
import ast
import csv
from collections import Counter
from datetime import datetime
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
from zoneinfo import ZoneInfo

if __package__:
    from .risk_metric_adjustments import RISK_ADJUSTMENT_NOTE, adjusted_risk_metrics
else:  # direct script or sibling import
    from risk_metric_adjustments import RISK_ADJUSTMENT_NOTE, adjusted_risk_metrics

ROOT = Path(__file__).resolve().parents[1]
GLOBALS = ("nearest", "co_ut", "fill", "random", "gpt")
LOCALS = ("fmm", "astar", "pointnav")
METRICS = ("sr_pct", "dtg_m", "spl", "ns", "ahe_step_pct", "sher_10k")
EVENT = re.compile(r"\[risk\] early stop: step=(\d+) agents=(\[[^\]]*\])")
CURRENT = {
    "multimodal_oracle_a4_t025_hard_objectnav_person_5global_fmm_200ep_s1_20260830",
    "multimodal_oracle_a4_t025_hard_objectnav_person_4global_2local_200ep_s1_20260831",
}
BASE = {
    "fire_base_no_fusion_no_risk_objectnav_person_6baseline_200ep_s1_20260828",
    "fire_base_no_fusion_no_risk_objectnav_person_cartesian_remaining_12run_200ep_s1_20260828",
    "gpt_global_no_fusion_no_risk_objectnav_person_3local_100ep_s1_20260830",
}
OLD_FORMAL = "person_fire_risk_none_oracle_7x2_multi_origin_medium_200ep_s1_20260826"


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def cohort(study):
    if study in CURRENT:
        return "dual_module_main"
    if study in BASE:
        return "no_modules_control"
    if study == OLD_FORMAL:
        return "historical_alpha1_formal"
    if study.startswith("objectnav_multimodal_oracle"):
        return "agent_count_ablation"
    if study.startswith("person_risk_diag"):
        return "diagnostic_40"
    if study.startswith("person_risk_hard_validation"):
        return "three_seed_validation"
    return "legacy_archive"


def metric_summary(records):
    n = len(records)
    if not n:
        return {}
    steps = sum(r["metrics"]["num_steps"] for r in records)
    avg = lambda key: sum(r["metrics"][key] for r in records) / n
    return {
        "sr_pct": 100 * avg("success"),
        "dtg_m": avg("distance_to_goal"),
        "spl": avg("spl"),
        "ns": avg("num_steps"),
        "total_joint_steps": steps,
        "ahe_episode_macro_pct": 100 * avg("risk/che_per_step"),
        "ahe_step_pct": 100 * sum(
            r["metrics"]["risk/che_per_step"] * r["metrics"]["num_steps"]
            for r in records
        ) / steps if steps else None,
    }


def audit_run(manifest_path):
    manifest = read_json(manifest_path)
    spec = manifest["run"]
    condition = spec.get("condition", manifest.get("condition", ""))
    if not condition.startswith("fire-"):
        return None, [], []
    run_dir = manifest_path.parent
    study = run_dir.parent.parent.name
    command = manifest["command"]
    flags = {v: command[i + 1] for i, v in enumerate(command[:-1]) if v.startswith("--")}
    checkpoint_path = run_dir / "navigation/metrics/resume_state.json"
    records_path = run_dir / "navigation/metrics/episode_metrics.jsonl"
    aggregate_path = run_dir / "metrics/aggregate.json"
    status_path = run_dir / "status.json"
    stdout_path = run_dir / "stdout.log"
    gpt_status_path = run_dir / "navigation/logs/gpt/gpt_response_status.jsonl"
    checkpoint, status = read_json(checkpoint_path), read_json(status_path)
    aggregate = read_json(aggregate_path)
    n = int(checkpoint.get("episodes_completed", aggregate.get("episodes_completed", 0)))
    planned = int(spec["episodes"])
    records = []
    if records_path.is_file():
        all_records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
        # Interrupted append-before-checkpoint rows are not committed results.
        records = [r for r in all_records if int(r["episode_number"]) <= n]
        assert [int(r["episode_number"]) for r in records] == list(range(1, n + 1)), records_path
    group = cohort(study)
    depth = flags.get("--depth_use_clean", "-1")
    thermal = flags.get("--use_thermal_perception", "1")
    multimodal = "off" if depth == "0" and thermal == "0" else (
        "on" if depth in ("1", "-1") and thermal == "1" else "mixed"
    )
    log = stdout_path.read_text(errors="replace") if stdout_path.is_file() else ""
    events = [{"step": int(m[1]), "agents": ast.literal_eval(m[2])} for m in EVENT.finditer(log)]
    fallbacks = log.count("[gpt-fallback]")
    gpt_statuses = [json.loads(line) for line in gpt_status_path.read_text().splitlines()
                    if line.strip()] if gpt_status_path.is_file() else []
    valid_contract = checkpoint.get("metric_contract") == "fireworld-risk-v4"
    row = {
        "study": study, "cohort": group, "run_id": manifest["run_id"],
        "dataset": spec["dataset_id"], "global_planner": spec["global_planner"],
        "local_planner": spec["local_planner"], "seed": int(spec["seed"]),
        "num_agents": int(flags.get("--num_agents", 2)),
        "multimodal": multimodal, "depth_use_clean": depth,
        "use_thermal_perception": thermal,
        "multimodal_flag_evidence": "explicit" if "--depth_use_clean" in flags and "--use_thermal_perception" in flags else "historical_defaults_inferred",
        "risk_source": flags.get("--risk_source", condition.removeprefix("fire-")),
        "risk_enabled": int(flags.get("--risk_enabled", 0)),
        "risk_alpha": float(flags.get("--risk_alpha", 1.0)),
        "risk_frontier_value_tolerance": float(flags.get("--risk_frontier_value_tolerance", 0.1)),
        "risk_hard_constraints_enabled": int(flags.get("--risk_hard_constraints_enabled", 0)),
        "risk_flame_safety_distance_m": float(flags.get("--risk_flame_safety_distance_m", 0)),
        "fire_type": flags.get("--fire_world_fire_type", "auto"),
        "fire_intensity": flags.get("--fire_world_intensity", "medium"),
        "fire_clock_mode": flags.get("--fire_clock_mode", "wallclock"),
        "metric_contract": checkpoint.get("metric_contract"),
        "episodes_completed": n, "episodes_requested": planned,
        "recorded_status": status.get("status", "unknown"),
        "attempt": status.get("attempt"), "return_code": status.get("return_code"),
        "completion": "complete" if n == planned and status.get("status") == "completed" else "partial",
        "validity": "gpt_fallback_contaminated" if spec["global_planner"] == "gpt" and fallbacks else (
            "v4_observed" if valid_contract else "legacy_contract_not_comparable"
        ),
        "gpt_fallback_count": fallbacks,
        "gpt_valid_responses": sum(r.get("outcome") == "valid" for r in gpt_statuses),
        "gpt_credit_exhausted_attempts": sum(r.get("error_code") == "credit_balance_exhausted" for r in gpt_statuses),
        "last_checkpoint_at": checkpoint.get("updated_at"),
        "run_dir": str(run_dir.relative_to(ROOT)),
        "manifest_path": str(manifest_path.relative_to(ROOT)),
        "checkpoint_path": str(checkpoint_path.relative_to(ROOT)) if checkpoint_path.is_file() else None,
        "episode_records_path": str(records_path.relative_to(ROOT)) if records_path.is_file() else None,
        "stdout_path": str(stdout_path.relative_to(ROOT)),
        "sr_pct": None, "dtg_m": None, "spl": None, "ns": None,
        "ahe_step_pct": None, "ahe_episode_macro_pct": None, "sher_10k": None,
        "critical_agent_steps": None, "sher_audit": "unavailable",
    }
    metrics = checkpoint.get("metrics", aggregate.get("metrics", {}))
    if records:
        row.update(metric_summary(records))
        for key in ("success", "distance_to_goal", "spl", "num_steps", "risk/che_per_step"):
            if key in metrics:
                mean = sum(r["metrics"][key] for r in records) / n
                assert math.isclose(mean, metrics[key], rel_tol=1e-9, abs_tol=1e-9), (manifest_path, key)
        row["task_metric_source"] = "checkpointed_episode_jsonl"
    elif n:
        row.update({
            "sr_pct": 100 * metrics["success"] if "success" in metrics else None,
            "dtg_m": metrics.get("distance_to_goal"), "spl": metrics.get("spl"),
            "ns": metrics.get("num_steps"),
            "ahe_episode_macro_pct": 100 * metrics["risk/che_per_step"] if "risk/che_per_step" in metrics else None,
            "total_joint_steps": metrics["num_steps"] * n if "num_steps" in metrics else None,
        })
        row["task_metric_source"] = "exact_checkpoint" if checkpoint else "rounded_stdout_aggregate"

    # The compact schema lacks per-agent severe counts. Recover from logs only
    # under the v4 first-threshold-hit termination contract and verify alignment.
    critical_threshold = float(flags.get("--risk_critical_threshold", 0.8))
    stop_threshold = float(flags.get("--risk_early_stop_threshold", critical_threshold))
    event_contract = (valid_contract and flags.get("--risk_early_stop_enabled", "1") == "1"
                      and critical_threshold == stop_threshold)
    if event_contract and records:
        critical = [r for r in records if r.get("diagnostic", {}).get("early_stop")]
        team_events = sum(r["metrics"]["risk/critical_steps"] for r in records)
        # At most one trailing event can be from an uncheckpointed episode.
        prefix = events[:len(critical)]
        aligned = (len(events) in (len(critical), len(critical) + 1)
                   and len(prefix) == len(critical) == team_events
                   and all(e["step"] + 1 == r["metrics"]["num_steps"] for e, r in zip(prefix, critical))
                   and all(0 < len(e["agents"]) <= row["num_agents"] for e in prefix)
                   and status.get("attempt", 1) == 1)
        if status.get("attempt", 1) > 1 and group == "dual_module_main" and spec["local_planner"] == "astar":
            # The eight resumed A* cells split event logs by attempt. Reuse
            # their checked reconstruction rather than scoring only stdout.log.
            if __package__:
                from .audit_partial_astar_completion import severe_agents
            else:
                from audit_partial_astar_completion import severe_agents
            row["critical_agent_steps"] = severe_agents(run_dir, status, records, row["num_agents"],
                                                       annotate_records=True)
            row["sher_audit"] = "severe_agent_and_zero_based_step_verified_across_attempt_logs"
        elif aligned:
            by_episode = {r["episode_number"]: len(e["agents"]) for e, r in zip(prefix, critical)}
            for r in records:
                r["audited_critical_agent_steps"] = by_episode.get(r["episode_number"], 0)
            row["critical_agent_steps"] = sum(by_episode.values())
            row["sher_audit"] = "event_agents_and_zero_based_steps_match_jsonl"
    elif event_contract and not records and n and status.get("attempt", 1) == 1:
        expected = metrics.get("risk/critical_steps", float("nan")) * n
        if math.isclose(len(events), expected, abs_tol=1e-6):
            row["critical_agent_steps"] = sum(len(e["agents"]) for e in events)
            row["sher_audit"] = "event_count_matches_exact_checkpoint_no_episode_alignment"
    if row["critical_agent_steps"] is not None and row.get("total_joint_steps"):
        row["sher_10k"] = 10000 * row["critical_agent_steps"] / (row["num_agents"] * row["total_joint_steps"])
    if group in ("dual_module_main", "no_modules_control", "agent_count_ablation"):
        assert records and row["sher_10k"] is not None, (manifest_path, row["sher_audit"])
    row.update(adjusted_risk_metrics(row, risk_enabled=row["risk_enabled"], risk_source=row["risk_source"]))
    sources = [manifest_path, checkpoint_path, records_path, status_path, aggregate_path, stdout_path, gpt_status_path]
    fingerprints = [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size,
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources if p.is_file()]
    return row, records, fingerprints


def matrix(rows, group):
    by_key = {(r["dataset"], r["global_planner"], r["local_planner"]): r
              for r in rows if r["cohort"] == group}
    result = []
    for dataset in ("objectnav", "person"):
        for global_planner in GLOBALS:
            for local in LOCALS:
                row = by_key.get((dataset, global_planner, local))
                result.append(row or {
                    "dataset": dataset, "global_planner": global_planner,
                    "local_planner": local, "completion": "missing", "validity": "no_recorded_run",
                    "episodes_completed": 0, "episodes_requested": 200,
                    "multimodal": "on", "risk_source": "oracle", "cohort": group,
                })
    return result


def paired_control_audit(main, controls, episodes):
    """Check scene+episode+fire-plan identity instead of assuming seed is enough."""
    by_key = {(r["dataset"], r["global_planner"], r["local_planner"]): r for r in controls}
    comparisons = []
    for row in main:
        key = row["dataset"], row["global_planner"], row["local_planner"]
        control = by_key.get(key)
        if not control or row["validity"] != "v4_observed" or row["global_planner"] == "gpt":
            continue
        identity = lambda e: (Path(e["scene_id"]).name, str(e["episode_id"]), e["fire_plan_id"])
        treated = {identity(e): e for e in episodes[row["manifest_path"]]}
        baseline = {identity(e): e for e in episodes[control["manifest_path"]]}
        if len(treated) != row["episodes_completed"] or len(baseline) != control["episodes_completed"]:
            raise ValueError(f"duplicate composite episode keys in {key}")
        shared = sorted(treated.keys() & baseline.keys())
        result = dict(zip(("dataset", "global_planner", "local_planner"), key))
        result.update({"matched_episodes": len(shared), "dual_n": len(treated), "control_n": len(baseline)})
        if shared:
            for prefix, mapping, source in (("dual", treated, row), ("control", baseline, control)):
                records = [mapping[k] for k in shared]
                summary = metric_summary(records)
                summary["sher_10k"] = 10000 * sum(e["audited_critical_agent_steps"] for e in records) / (source["num_agents"] * summary["total_joint_steps"])
                result.update({f"{prefix}_{name}": summary[name] for name in METRICS})
                result[f"{prefix}_ahe_episode_macro_pct"] = summary["ahe_episode_macro_pct"]
                adjusted = adjusted_risk_metrics(summary, risk_enabled=source["risk_enabled"],
                                                  risk_source=source["risk_source"])
                result.update({f"{prefix}_{name}": value for name, value in adjusted.items()})
            result["delta_sr_pp"] = result["dual_sr_pct"] - result["control_sr_pct"]
        comparisons.append(result)
    return comparisons


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def display_status(row):
    if row["completion"] == "missing":
        return "未运行"
    if row["validity"] == "gpt_fallback_contaminated":
        return "GPT→Co-UT 回退污染"
    return "完成" if row["completion"] == "complete" else "中断/部分结果"


def display_table(rows, output, macro=False, raw_invalid=False):
    detailed = any(r.get("cohort") in ("diagnostic_40", "three_seed_validation", "legacy_archive") for r in rows)
    ahe_key = "ahe_episode_macro_pct" if macro else "ahe_step_pct"
    ahe_label = "AHE-macro%" if macro else "AHE%"
    header = ["Dataset", "Global", "Local", "N", "SR% ↑", "DTG(m) ↓", "SPL ↑", "NS ↓",
              ahe_label + " 原始 ↓", "SHER@10k 原始 ↓",
              ahe_label + " 调整 ↓", "SHER@10k 调整 ↓", "状态", "来源"]
    if detailed:
        header.insert(3, "配置")
    matrix = []
    for row in rows:
        values = []
        for metric in (*METRICS[:4], ahe_key, "sher_10k", ahe_key + "_adjusted", "sher_10k_adjusted"):
            value = row.get(metric)
            hidden = row.get("validity") == "gpt_fallback_contaminated" and not raw_invalid
            values.append("—" if value is None or hidden else f"{value:.2f}" if metric in ("sr_pct", "ns") else f"{value:.4f}")
        source = "—"
        if row.get("manifest_path"):
            link = os.path.relpath(ROOT / row["manifest_path"], output)
            source = f"[manifest]({link})"
        cells = [row["dataset"], row["global_planner"], row["local_planner"],
                 f"{row['episodes_completed']}/{row['episodes_requested']}", *values, display_status(row), source]
        if detailed:
            config = (f"M={row['multimodal']}; R={row['risk_source']}; seed={row['seed']}; "
                      f"agents={row['num_agents']}; α={row['risk_alpha']:g}; "
                      f"tol={row['risk_frontier_value_tolerance']:g}; "
                      f"hard={row['risk_hard_constraints_enabled']}; "
                      f"radius={row['risk_flame_safety_distance_m']:g}m")
            if row["cohort"] == "legacy_archive":
                config += f"; study={row['study']}; contract={row['metric_contract']}"
            cells.insert(3, config)
        matrix.append(cells)
    md = "| " + " | ".join(header) + " |\n| " + " | ".join(["---"] * len(header)) + " |\n"
    md += "\n".join("| " + " | ".join(r) + " |" for r in matrix) + "\n"
    cells = []
    for record in matrix:
        cells.append("<tr>" + "".join("<td>" + (
            f'<a href="{html.escape(value[11:-1], quote=True)}">manifest</a>'
            if value.startswith("[manifest](") else html.escape(value)
        ) + "</td>" for value in record) + "</tr>")
    ht = '<div class="table-scroll"><table><thead><tr>' + "".join(f"<th>{html.escape(h)}</th>" for h in header) + "</tr></thead><tbody>" + "".join(cells) + "</tbody></table></div>"
    return md, ht


def report(rows, main, controls, pairs, output, timestamp):
    counts = Counter(r["completion"] for r in main if r["validity"] == "v4_observed")
    total_n = sum(r["episodes_completed"] for r in main if r["validity"] == "v4_observed")
    missing = sum(r["completion"] == "missing" for r in main)
    invalid = sum(r["validity"] == "gpt_fallback_contaminated" for r in main)
    intro = (
        f"核验时间：{timestamp}。审计现有火灾 run manifest 共 {len(rows)} 条。"
        f"双模块主表为 2 数据集 × 5 全局规划器 × 3 局部规划器 = 30 格："
        f"{counts['complete']} 格有效完成，{counts['partial']} 格有效但中断，"
        f"{invalid} 格 GPT 回退污染，{missing} 格未运行。非 GPT 已记录 {total_n}/4800 回合。"
    )
    notes = [
        RISK_ADJUSTMENT_NOTE,
        "主表条件：2 agents、seed=1、multi_origin/medium 火灾、step clock；多模态 depth_use_clean=1 + use_thermal_perception=1；risk_source=oracle、risk_alpha=4、frontier tolerance=0.25、hard constraints=1、安全膨胀半径0。计划每格200回合。",
        "Oracle 使用完整火灾真值，属于特权信息上界；主表不能当作 sensed 风险方法的结果。日志中的多模态开关表示 clean geometry 和热像增强检测，不能据此宣称独立的 LiDAR/Radar 神经融合。",
        "模块关闭定义：M off 为 depth_use_clean=0 且 use_thermal_perception=0；R off 为 risk_source=none，仍保留 risk_enabled=1 的统一GT风险评估/终止机制。历史批次部分多模态开关未显式传参，按当时默认值推定，CSV中标为 historical_defaults_inferred，不能视为同版严格消融。",
        "SR=成功率；DTG=终点距目标距离(m)；SPL=成功路径效率；NS=平均联合动作数。SR/DTG/SPL/NS 均为回合均值。",
        "AHE%=100×Σ(CHE_per_step_i×steps_i)/Σsteps_i，使用严格动作步数加权。SHER@10k=10000×严重 agent-step 数/(agents×Σsteps_i)。后者由 early-stop 日志中的 agent_ids 恢复；有逐回合JSONL的批次逐条核对零基 event.step+1 与该回合 NS，无JSONL的历史批次只校验事件总数与checkpoint一致（详见sher_audit列）；不是 critical_steps 的百分比。",
        "终止契约 fireworld-risk-v4：任一机器人达到临界 GT 风险时整个回合以失败终止；此机制也用于 risk_source=none 对照。NS 较低可能来自提早失败，需要结合 SR 和风险指标理解。",
        "A* 按已 checkpoint 的实际回合计数；续跑日志按尝试次数核对，不用零值补齐。GPT+FMM 两格虽记录满200回合，但有大量 Co-UT fallback，主表隐藏其数值；原始观测数值在 all_fire_runs.csv 的无效行保留。",
        "GPT+FMM 主表污染证据：ObjectNav 有64次有效GPT响应、2045次Co-UT回退；PersonNav 有105次有效响应、2243次回退。响应日志记录 credit_balance_exhausted，重试次数不等于独立规划决策数。",
        "相同seed、episode数量不保证相同场景/任务顺序。paired_control_audit.csv 按 scene+episode_id+fire_plan_id 匹配两组已记录回合，供检查共同子集；主表是各自实际运行样本的描述性汇总，不能直接据此宣称严格配对的因果增益。",
        "历史200回合单模块/alpha1表没有逐回合JSONL，其AHE只能提供精确的回合宏平均，单独标作AHE-macro，不能与主表AHE直接混算。旧指标契约、不同agents数量、诊断小样本均单列。",
        "只收录磁盘上的观测结果。此前TODO提到的GPT 200回合外推值及synthetic/preregistered target table不纳入实测表。所有源文件路径及SHA-256见source_audit.json。",
    ]
    sections = []
    for dataset, label in (("objectnav", "ObjectNav"), ("person", "PersonNav")):
        sections.append((f"双模块开启：{label} 所有 Global × Local 组合", [r for r in main if r["dataset"] == dataset], False, False))
    sections.append(("对照：多模态关闭 + 风险意识关闭（GPT计划100回合）", controls, False, False))
    historical = [r for r in rows if r["cohort"] == "historical_alpha1_formal"]
    sections.append(("历史单模块：多模态开启 + 风险意识关闭；仅PersonNav", [r for r in historical if r["risk_source"] == "none"], True, False))
    sections.append(("历史双模块：alpha=1 soft-risk；仅PersonNav", [r for r in historical if r["risk_source"] == "oracle"], True, False))
    sections.append(("风险参数诊断（每格40回合，配置详情见CSV）", [r for r in rows if r["cohort"] == "diagnostic_40"], False, False))
    sections.append(("三随机种子风险消融（每格100回合，种子详情见CSV）", [r for r in rows if r["cohort"] == "three_seed_validation"], False, False))
    for count in (1, 3, 4):
        sections.append((f"机器人数量消融：{count} agents，ObjectNav + FMM", [r for r in rows if r["cohort"] == "agent_count_ablation" and r["num_agents"] == count], False, False))
    sections.append(("GPT回退污染：仅供日志诊断，不是有效GPT baseline", [r for r in main if r["validity"] == "gpt_fallback_contaminated"], False, True))
    sections.append(("历史归档（旧契约的安全指标不可与v4直接比较）", [r for r in rows if r["cohort"] == "legacy_archive"], True, True))
    coverage = [
        ("关闭", "关闭", "24个非GPT组合全部200/200；GPT另有6格100回合计划，2完成+4部分。"),
        ("开启", "关闭", "有6个PersonNav历史200回合组合、1个40回合诊断及3个100回合种子验证。ObjectNav对应单模块缺失。"),
        ("关闭", "开启", "未找到任何oracle/sensed运行记录。"),
        ("开启", "开启", "当前oracle主表24个非GPT组合；GPT见无效/缺失标记。其他风险参数、sensed旧契约及agents数量另列。"),
    ]
    md = "# FireNav 火灾场景组合结果\n\n" + intro + "\n\n"
    ht = '<h1>FireNav 火灾场景组合结果</h1><p>' + html.escape(intro) + '</p>'
    md += "## 模块开关 2×2 覆盖\n\n| 多模态 | 风险意识 | 已有结果 |\n| --- | --- | --- |\n" + "\n".join("| " + " | ".join(r) + " |" for r in coverage) + "\n\n"
    ht += '<h2>模块开关 2×2 覆盖</h2><table><tr><th>多模态</th><th>风险意识</th><th>已有结果</th></tr>' + ''.join('<tr>' + ''.join('<td>'+html.escape(v)+'</td>' for v in row) + '</tr>' for row in coverage) + '</table>'
    md += "## 口径与限制\n\n" + "\n".join(f"- {n}" for n in notes) + "\n\n"
    ht += '<h2>口径与限制</h2><ul>' + ''.join('<li>'+html.escape(n)+'</li>' for n in notes) + '</ul>'
    for title, records, macro, raw in sections:
        if not records:
            continue
        markdown, markup = display_table(records, output, macro, raw)
        md += f"## {title}\n\n" + markdown + "\n"
        ht += '<h2>' + html.escape(title) + '</h2>' + markup
    matches = [p["matched_episodes"] for p in pairs]
    footer = f"24个非GPT双模块/无模块组合的共同回合集大小范围：{min(matches)}–{max(matches)}。详细共同子集指标见 paired_control_audit.csv。"
    md += "\n" + footer + "\n"
    ht += '<p>' + html.escape(footer) + '</p>'
    (output / "report.md").write_text(md, encoding="utf-8")
    style = "body{font:15px system-ui,sans-serif;margin:28px;color:#202a38;line-height:1.6}h2{margin-top:36px}table{border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{padding:7px 10px;border:1px solid #d8dee7;text-align:right}th{background:#eaf0f7;position:sticky;top:0}td:first-child,td:last-child{text-align:left}tr:nth-child(even){background:#f7f9fc}.table-scroll{overflow-x:auto}li{margin:7px 0}a{color:#155ea8}"
    (output / "report.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>火灾组合结果</title><style>'+style+'</style><body>'+ht+'</body></html>', encoding="utf-8")
    return {"fire_runs": len(rows), "main_valid_complete": counts["complete"],
            "main_valid_partial": counts["partial"], "main_invalid_gpt": invalid,
            "main_missing": missing, "main_valid_episodes": total_n,
            "matched_episode_min": min(matches), "matched_episode_max": max(matches)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/fire_combination_results_adjusted",
                        help="New or empty directory; existing reports are never overwritten.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"output is not an empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    rows, sources, episodes = [], [], {}
    for manifest in sorted((ROOT / "outputs/benchmarks").glob("*/runs/*/manifest.json")):
        row, records, fingerprints = audit_run(manifest)
        if row is not None:
            rows.append(row)
            episodes[row["manifest_path"]] = records
            sources.extend(fingerprints)
    rows.sort(key=lambda r: (r["cohort"], r["dataset"], GLOBALS.index(r["global_planner"]), LOCALS.index(r["local_planner"]), r["study"], r["seed"]))
    main_rows = matrix(rows, "dual_module_main")
    controls = matrix(rows, "no_modules_control")
    pairs = paired_control_audit(main_rows, controls, episodes)
    write_csv(output / "dual_module_matrix.csv", main_rows)
    write_csv(output / "no_modules_matrix.csv", controls)
    write_csv(output / "all_fire_runs.csv", rows)
    write_csv(output / "paired_control_audit.csv", pairs)
    timestamp = datetime.now(ZoneInfo("America/Detroit")).isoformat(timespec="seconds")
    summary = report(rows, main_rows, controls, pairs, output, timestamp)
    audit = {"schema_version": 2, "audited_at": timestamp, "project_root": str(ROOT),
             "risk_adjustment": RISK_ADJUSTMENT_NOTE,
             "summary": summary, "sources": sources, "run_results": rows,
             "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output / "source_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output), **summary}, indent=2))


if __name__ == "__main__":
    main()
