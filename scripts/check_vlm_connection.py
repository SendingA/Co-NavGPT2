#!/usr/bin/env python3
"""Safely inspect VLM settings, or explicitly test two synthetic image requests.

The default is offline. Only --live contacts the configured endpoint. No scene
observations, dataset files, images, or intermediate response logs are saved.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys
import time
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.vlm_config import get_vlm_settings, redact_vlm_secrets


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true",
        help="send two synthetic red/blue image requests to the configured endpoint",
    )
    parser.add_argument(
        "--env-file", type=Path,
        help="explicit VLM configuration file; otherwise use CONAV_VLM_ENV_FILE or .env.vlm",
    )
    parser.add_argument(
        "--output", type=Path,
        help="optionally save only the final credential-free JSON report",
    )
    return parser


def _synthetic_images():
    # Pillow is deliberately imported only in live mode. Image bytes never
    # leave memory except as the two requests' explicit image payloads.
    from PIL import Image

    images = []
    for colour in ((240, 20, 20), (20, 20, 240)):
        buffer = BytesIO()
        Image.new("RGB", (128, 128), colour).save(buffer, format="JPEG")
        images.append(buffer)
    return images


def _jsonable(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _local_validation(assignment, expected):
    schema_valid = (
        isinstance(assignment, dict)
        and set(assignment) == {"robot_0", "robot_1", "reason"}
        and isinstance(assignment["reason"], str)
        and all(
            isinstance(assignment[key], str)
            and assignment[key] in ("frontier_0", "frontier_1")
            for key in ("robot_0", "robot_1")
        )
    )
    matches = bool(schema_valid and all(
        assignment[key] == value for key, value in expected.items()
    ))
    return {"schema_valid": bool(schema_valid), "expected_assignment_match": matches}


def _run_case(chat, settings, name, message, expected):
    statuses = []
    result = {
        "path": name,
        "status": "failed",
        "model_requested": settings.model,
        "model_returned": None,
        "base_url": settings.base_url,
        "api_mode": settings.api_mode,
        "request_attempts": 1,
        "assignment": None,
        "expected_assignment": expected,
        "usage": None,
        "local_validation": _local_validation(None, expected),
    }
    started = time.perf_counter()
    # Capture production status records in memory instead of writing JSONL.
    # The ordinary raw-reply prints are also suppressed, including on failure.
    with (
        mock.patch.object(chat, "GPT_MAX_ATTEMPTS", 1),
        mock.patch.object(chat, "_emit_gpt_response_status", statuses.append),
        redirect_stdout(StringIO()),
        redirect_stderr(StringIO()),
    ):
        try:
            assignment = chat.chat_with_gpt4v(
                message, num_agents=2, num_frontiers=2,
            )
            result["assignment"] = assignment
            result["local_validation"] = _local_validation(assignment, expected)
            if all(result["local_validation"].values()):
                result["status"] = "passed"
            else:
                result["error"] = "Response failed local schema or expected-choice validation"
        except (Exception, SystemExit) as error:
            result["error_type"] = type(error).__name__
            result["error"] = str(error)
    result["latency_seconds"] = round(time.perf_counter() - started, 6)
    if statuses:
        last = statuses[-1]
        # Never include raw content, refusal text, image payloads, or headers.
        for key in (
            "model_returned", "usage", "finish_reason", "status_code", "error_type",
            "error_code",
        ):
            if key in last:
                result[key] = _jsonable(last[key])
        result["response_outcome"] = last.get("outcome")
        # Upstream error bodies may echo a request (including image data).
        # Keep only the status/category, never that raw diagnostic body.
    return redact_vlm_secrets(result)


def _live_checks(settings, report):
    # chat_utils calls get_args() during import. Keep this script's flags out
    # of that legacy parser, then restore the caller's argv automatically.
    with (
        mock.patch.object(sys, "argv", ["check_vlm_connection"]),
        redirect_stdout(StringIO()),
        redirect_stderr(StringIO()),
    ):
        chat = importlib.import_module("utils.chat_utils")
        images = _synthetic_images()

    schema_instruction = (
        "Return only a JSON object with exactly robot_0, robot_1, and reason. "
        "Each robot value must be frontier_0 or frontier_1; reason must be a "
        "short string. The two images are ordered frontier_0 then frontier_1. "
    )
    normal = chat.message_prepare(
        schema_instruction
        + "For this synthetic visual check, assign robot_0 to the red image "
        "and robot_1 to the blue image. Identify their colours from the images.",
        images,
        "synthetic colour target",
        num_agents=2,
    )
    risk = chat.risk_message_prepare(
        schema_instruction
        + "For this synthetic risk check, assign BOTH robots to the frontier "
        "with lower route_max_risk in the hazard report. Both robots may "
        "share the same frontier. This is the blue image; avoid the red image.",
        images,
        "synthetic low-risk colour target",
        risk_context={
            "hazard_report": [
                {"frontier_id": 0, "hard_blocked": True, "route_max_risk": 0.95},
                {"frontier_id": 1, "hard_blocked": False, "route_max_risk": 0.05},
            ],
        },
        num_agents=2,
    )
    for name, message, expected in (
        ("normal", normal, {"robot_0": "frontier_0", "robot_1": "frontier_1"}),
        ("risk", risk, {"robot_0": "frontier_1", "robot_1": "frontier_1"}),
    ):
        report["tests"].append(_run_case(chat, settings, name, message, expected))
        report["request_attempts"] += 1
    report["status"] = (
        "passed" if all(case["status"] == "passed" for case in report["tests"])
        else "failed"
    )


def main(argv=None):
    args = create_parser().parse_args(argv)
    report = {
        "mode": "live" if args.live else "configuration_only",
        "status": "failed",
        "request_attempts": 0,
        "tests": [],
        "input_data": "Only two in-memory synthetic red/blue JPEG images; no scene data",
        "images_saved": False,
        "intermediate_logs_saved": False,
    }
    exit_code = 0
    try:
        if args.env_file is not None:
            # Make the chosen file visible to production chat_utils as well.
            os.environ["CONAV_VLM_ENV_FILE"] = str(args.env_file.expanduser().resolve())
        settings = get_vlm_settings(require_api_key=bool(args.live))
        report["configuration"] = {
            "base_url": settings.base_url,
            "model_requested": settings.model,
            "timeout_seconds": settings.timeout_seconds,
            "api_mode": settings.api_mode,
            "reasoning_effort": settings.reasoning_effort,
            "max_output_tokens": settings.max_output_tokens,
            "api_key_configured": bool(settings.api_key),
        }
        if args.live:
            _live_checks(settings, report)
        else:
            report["status"] = "configuration_valid"
            report["note"] = "No requests sent; use --live to test the configured endpoint"
        if report["status"] == "failed":
            exit_code = 1
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["error"] = "Check interrupted"
        exit_code = 130
    except (Exception, SystemExit) as error:
        report["status"] = "failed"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        exit_code = 1

    report = redact_vlm_secrets(_jsonable(report))
    if args.output is not None:
        try:
            output = args.output.expanduser().resolve()
            config_path = Path(os.environ.get(
                "CONAV_VLM_ENV_FILE", str(PROJECT_ROOT / ".env.vlm"),
            )).expanduser().resolve()
            if output == config_path or output.name.startswith(".env"):
                raise ValueError("Refusing to overwrite a credential configuration file")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        except Exception as error:
            report["status"] = "failed"
            report["output_error"] = redact_vlm_secrets(str(error))
            exit_code = 1
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
