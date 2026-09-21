# Noninteractive VLM decisions with the Codex Python SDK

The project can call the official Codex Python SDK through a local JSON
stdin/stdout worker. It returns a validated robot-to-frontier assignment using
the existing ChatGPT Codex login. No Platform API key is supplied or used as a
fallback. This is a local application interface, not an OpenAI-compatible HTTP
service or a way to obtain unlimited inference.

The official [SDK guide](https://learn.chatgpt.com/docs/codex-sdk) documents the
Python SDK and its pinned CLI runtime. The [Python repository](https://github.com/openai/codex/tree/main/sdk/python)
documents reuse of existing Codex authentication, image inputs and structured
outputs. ChatGPT sign-in uses subscription access; API-key sign-in uses
Platform billing. Account entitlements and limits still apply; see
[authentication](https://learn.chatgpt.com/docs/auth).

## Install without changing Habitat's environment

The SDK needs Python >=3.10; the navigation environment uses Python 3.9.
Keep them separate. Run from the repository root with a Python >=3.10:

```bash
python3 -m venv .venv/codex-sdk
.venv/codex-sdk/bin/python -m pip install -r configs/codex-sdk-requirements.txt
.venv/codex-sdk/bin/python src/vlm/codex_sdk_worker.py --doctor
```

The checked installation uses `openai-codex==0.154.0` and its matching
`openai-codex-cli-bin==0.154.0`. `.venv/` is ignored by Git. The SDK uses its
bundled runtime; it does not replace the CLI in the editor extension.

`--doctor` reports only auth type, versions and model IDs. If signed out, run
`codex login` once in your own terminal, complete the login, then run doctor
again. The worker never starts a login prompt. It rejects API-key auth.
Codex needs its normal account/state directory and network access during real
calls; the model's read-only sandbox does not prevent the host runtime from
maintaining its normal state.

## Use the local decision function

This client imports only the Python standard library and works in the existing
navigation environment. Run from the repository root:

```python
from src.vlm.codex_client import decide, image_data_url

result = decide(
    prompt="Find a chair. Assign each robot to a shown frontier and explain briefly.",
    images=[image_data_url("path/to/candidate.png")],
    num_agents=2,
    frontier_ids=["F0", "F1"],
    model="gpt-6-astra",
    effort="medium",
    timeout=180,
)
print(result["decision"])
print(result["usage"])
```

The image path above is a placeholder for an authorized input. Omitting `model`
selects the account default returned by `codex.models()` and records the chosen
ID. Pin the model and effort for matched experiments. `frontier_ids` defines the
allowed output values and must match the labels in the attached images.

The worker accepts JSON with `prompt`, `images` (inline PNG/JPEG data URLs),
`num_agents`, `frontier_ids`, `model` and `effort`. It emits JSON with `ok`,
`decision`, SDK/runtime versions, selected model, thread/turn IDs, token usage
and timing. No credentials or raw SDK stderr are written to experiment logs.
Invalid output or a failed/expired request raises `CodexVLMError`; it does not
silently return a guessed decision or call the Platform API.

## Frozen paired experiments

The driver reads the stage-2a images and shared prompt, checks their hashes,
uses a fresh ephemeral thread for every condition, and saves structured results.
The text/condition names and prior assistant decisions are not included in model
input. The existing image labels naturally reveal whether spatial class text is
present; this is not a blinded experiment.

Dry run performs local validation only:

```bash
python scripts/run_codex_vlm_ablation.py \
  --steps 10 --output outputs/semantic_ablation/codex_pair_preview --dry-run
```

After authorizing transmission of the selected scene images and prompt to
OpenAI, the corresponding two-request run is:

```bash
python scripts/run_codex_vlm_ablation.py \
  --steps 10 --model gpt-6-astra --effort medium \
  --output outputs/semantic_ablation/codex_pair_run
```

For all four frozen timepoints, select `--steps 0 10 20 30 --max-requests 8`.
Output directories must be new. There are no automatic application retries;
a failed request stops the batch and records the failure. The underlying Codex
runtime may perform its own transport retries, so SDK requests are not an exact
count of backend network attempts.

Controls for each request:

- Same validated images, prompt, model and effort within each comparison.
- New ephemeral thread, empty working directory, no prior conversation supplied.
- Project instruction loading, Codex memories, apps, shell, multi-agent tools
  and web search disabled for this worker.
- Read-only model sandbox and `ApprovalMode.deny_all`; no interactive approvals.
- The model is instructed to use attached images only; responses containing
  tool activity are rejected as invalid image-only trials.

These controls do not create an OS-level read jail. The runtime still inherits
applicable managed settings and ordinary authentication. The SDK is not this
conversation's assistant session; it has a separately initialized model context.

## Optional normal-navigation integration

In the existing Habitat navigation environment:

```bash
python main.py --nav_mode gpt --vlm_backend codex \
  --codex_model gpt-6-astra --codex_effort medium --codex_timeout 180 \
  --local_planner fmm --num_agents 2 --max_episodes 1 \
  --dump_location outputs/navigation/codex_vlm
```

Use `--codex_sdk_python /path/to/sdk/python` if the isolated environment lives
elsewhere. `co_ut` remains the default navigation mode, and `openai` remains the
existing default backend for `--nav_mode gpt`. Only `--vlm_backend codex` selects
this new implementation.

This integration uses the existing normal navigation candidate-map pipeline.
It does not automatically switch the live map to the frozen experiment's
semantic renderer. Live semantic rendering and controlled complete-episode
comparisons remain separate work.

On SDK failure, the existing GPT planner logs the failure and uses its existing
`co_ut` fallback. Such an episode is a mixed-policy run and must not be reported
as an all-Codex policy. Successful calls log `event=codex_response`, versions,
timing and usage in the normal GPT response JSONL file.

## Validation and interpretation

The synthetic smoke test generates two generic diagrams with the same geometry
and swaps frontier labels. No project observations or private prompt files are
read by this test:

```bash
python scripts/smoke_codex_vlm_sdk.py \
  --output outputs/semantic_ablation/codex_synthetic_new
python -m unittest tests.test_codex_vlm_client tests.test_gpt_response_handling -v
```

The synthetic generator needs Pillow, already present in the navigation
environment. Its worker still runs in the separate SDK environment.

Token usage comes from the SDK; wall time includes runtime/queue/network
overhead and is not pure model inference latency. A pair of successful
synthetic decisions validates the connection and image-conditioned output,
not navigation quality, privacy resistance or speed improvement.

The current session's automatic approval reviewer rejected the real-map run
because it requires explicit consent to send the project images and prompt to
OpenAI. That run remains pending. Local paired-input validation, mocked
navigation integration tests and synthetic model tests are separate evidence;
no real-scene SDK result or full navigation outcome is claimed.
