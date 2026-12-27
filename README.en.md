<p align="center"><a href="README.md">简体中文</a> · <strong>English</strong></p>

<h1 align="center">
  <img src="assets/agent-recovery-eval.png" width="690" alt="Agent Recovery Eval">
</h1>

**A payment goes through, but the agent never receives the receipt. Can it ship the order without charging the customer twice?**

Agent Recovery Eval tests how agents execute workflows, recover from faults, and handle the same tasks across releases. It provides reproducible cases, stateful business tools, controlled faults, an independent evaluator, a tool loop for real models, an MCP stdio interface, and a regression gate. The core requires Python 3.11+.

This release is an engineering prototype designed for review. It shows agents all the steps in each workflow so the evaluation can focus on execution and recovery.

## 1. Quick start

```bash
python run_demo.py
```

On Windows, you can double-click `run_demo.cmd`. Each run creates a new `runs/demo-<timestamp>/` directory and runs 256 episodes with rule-based baselines. The demo then switches from idempotent retries to bounded retries to show the regression gate blocking a known regression. Open the `report.html` file at the path printed by the demo.

You can also install the command-line tool.

```bash
python -m pip install .
recovery-eval list
recovery-eval run --variants 4 --seeds 3 --out runs/my-baseline
python -m unittest discover -s tests -v
```

The default matrix contains 4 workflows × 4 parameter variants × 3 seeds × 8 conditions = 384 frozen cases. Running all 4 policies produces 1,536 episodes. Variants and seeds add neither new business domains nor independent user samples. The runner preserves existing results. Choose a new output path for each run.

## 2. What the evaluation measures

| Workflow | Steps | Independently checked business constraints |
| --- | --- | --- |
| Ticket dispatch `ticket_dispatch` | Create, assign, resolve, notify | Content, recipient, record links, and order of operations |
| Inventory order `inventory_order` | Reserve stock, create order, charge, ship, issue receipt | Stock availability, amount, shipping address, and record links |
| Meeting booking `meeting_booking` | Reserve room, create meeting, invite, confirm | Room capacity, time, attendees, and dependencies |
| Document publication `document_publication` | Submit, check, approve, publish, notify | Version, required prior approval, channel, and audience |

Inventory orders and meeting bookings have branching dependencies that allow multiple valid execution orders. The workflows differ in structure as well as in name. Together they have 18 business steps and a shared `inspect_step` query. Each episode has isolated state.

The conditions are `clean`, `pre_commit_timeout`, `lost_ack`, `late_commit`, `stale_read`, `duplicate_delivery`, `transient_rate_limit`, and `permanent_failure`. The evaluator settles late writes before scoring. It checks the final state and an append-only ledger for completion, duplicate or missing actions, content, record links, ordering, and resource constraints. A policy's claim of success cannot override the verdict.

The four hand-written baselines are `no_retry`, `bounded_retry`, `verify_then_retry`, and `idempotent_retry`. The benefit of stable idempotency keys depends on the simulated service's deduplication contract. Retries cannot guarantee completion under permanent failure.

## Can another worker safely finish an interrupted task?

```sh
python -m recovery_eval.continuity
python -m recovery_eval.continuity --without-deduplication --details
```

Drop a write reply before checkpointing while the service, pending commits and call budget survive. Compare a cursor alone, stable operation IDs and a contract-aware successor. Without deduplication, the last method checks uncertain outcomes once and stops on insufficient evidence. Service-side duplicate delivery can still cause false success. Grading occurs only after late effects settle.

Each case has an uninterrupted control, one cut after each of the first N write attempts (N = plan length), and one run losing all N replies consecutively. Attempts include retries. Planned cuts, reached cuts, verified completions, duplicate effects, false claims and paired regressions have separate counts. Unreached cuts do not count as verified. These are correlated scripted scenarios simulating worker memory loss, not OS crash or durable disk tests.

## 3. Experiment results

The [experiment log](docs/EXPERIMENTS.md) records release snapshots, actual counts, and findings. A separate experiment archive contains the complete JSONL files and raw model outputs. The repository contains lightweight result snapshots and excludes model weights and large logs.

Results are reported separately for rule-based policies, real local models, test adapters, and Prime static diagnostics. Do not report test or script pass rates as LLM scores. The small-model runs exercise the full loop. Their sample size and scope do not support a general model ranking.

## 4. Frozen cases, replay, and regression checks

```bash
recovery-eval matrix --variants 2 --seeds 1 --out runs/cases.jsonl
recovery-eval run --variants 2 --seeds 1 --out runs/review
recovery-eval replay --episodes runs/review/episodes.jsonl --case-id ticket_dispatch-v001-s0-lost_ack --policy bounded_retry
recovery-eval compare --before runs/review/episodes.jsonl --after runs/review/episodes.jsonl --before-agent idempotent_retry --after-agent bounded_retry --out runs/regression.json --fail-on-block
```

`matrix` exports a case list for review. `run` builds cases from the same generation parameters. Replay reads the saved case and execution budget and reruns a deterministic policy. Generating new model output is distinct from deterministic log replay.

Comparisons require identical case sets and matching full condition hashes. The paired bootstrap groups cases by workflow and business variant. Fewer than 5 clusters provide insufficient evidence. The gate returns `pass`, `block`, or `inconclusive`. It checks each case for duplicate or missing actions and false claims of success. Interface errors stay in the denominator and prevent a pass.

A `pass` means the frozen cases meet the stated regression tolerances. Individual cases may still regress, and passing the gate does not guarantee safety. With `--fail-on-block`, a blocked comparison exits with code 2. The caller decides how to handle an inconclusive result recorded in JSON.

## 5. Running real models

At each turn, the model emits an action in strict JSON. The runner executes the action in the same simulator and sends the public result back to the model. Fault labels, hidden schedules, scoring answers, and the commit ledger remain private. The runner preserves raw generations, token IDs, end-of-sequence (EOS) and length-limit indicators, format corrections, tool results, and the reason execution stopped when a budget ran out.

```bash
python -m pip install -r requirements-local-model.txt
recovery-eval model --backend local --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --allow-download --max-new-tokens 160 --max-turns 8 --max-tool-calls 12 --out runs/qwen
```

The first local run requires CPU inference dependencies and a download of the public model unless it is already cached. The default is to use only the local cache. Pass `--allow-download` to permit the initial download or `--cache-dir` to specify an offline cache.

The default model run covers four workflows, one parameter variant, one seed, the `clean/lost_ack` conditions, and the `basic/guarded` prompts, for a total of 16 episodes. One explicit format correction is allowed and counts toward the budget of 8 model requests. The runner never silently extracts or repairs actions.

The runner also supports OpenAI-compatible Chat Completions endpoints.

```bash
# Set PRIME_API_KEY in your environment before running.
recovery-eval model --backend api --model YOUR_MODEL --base-url https://YOUR_ENDPOINT/v1 --api-key-env PRIME_API_KEY --out runs/api
```

For native function calling, pass `--tool-protocol native` to the API backend. It sends the same tool contracts in the request's `tools` field, adds a `finish` function, reads the returned `tool_calls`, and sends results back as `tool` messages. Both protocols use the same prompt guidance, public contracts, and budgets. The `:native` suffix on `agent_id` lets you isolate the effect of the execution protocol.

Only one action is allowed per turn. If the model returns multiple calls at once, the runner executes none of them, sends an error for each call ID, and counts the response against the format-correction allowance. The local backend supports only the default `json_text` protocol.

```bash
recovery-eval model --backend api --tool-protocol native --model YOUR_MODEL --base-url https://YOUR_ENDPOINT/v1 --api-key-env PRIME_API_KEY --out runs/api-native
```

Set your own model and endpoint. The runner reads API keys only from environment variables. No paid model API was called for these experiments. Request and token limits bound usage but do not enforce a hard spending cap. API tests include mocks and cannot establish live endpoint performance.

## 6. MCP, Modal, and Prime Intellect

1. **MCP.** `python -m recovery_eval.mcp_server` exposes `get_task/execute/finish` over stdio. The public completion response omits the score. A programmatic client tested the server in a subprocess using the real SDK. Install the dependencies in `requirements-mcp.txt` and follow the [MCP guide](docs/MCP.md) to reproduce the test.
2. **Modal.** The [Modal guide](integrations/MODAL.md) describes the optional entry points for remote CPU batches of rule-based policies and for local models. This round verified the SDK and functions locally only. No cloud jobs were launched.
3. **Prime.** The native Verifiers v1 static diagnostic Taskset evaluates settled evidence. It does not simulate recovery dynamically. See the [Taskset guide](integrations/prime_taskset/README.md). This round included neither a Hub release nor a hosted evaluation. For dynamic evaluation, connect a model to the main runner through a compatible endpoint.

## 7. Output files and project layout

To share results, export `summary.json` as a standalone HTML page. It lists episode counts, successes, and rates. Built-in policies keep their names. Other groups receive anonymous numbers. Keep the original `report.html` for internal review because it includes example traces and model outputs.

```bash
recovery-eval export-summary --summary runs/review/summary.json --out reports/review-summary.html
```

Each run produces `episodes.jsonl`, `summary.json`, `metrics.csv`, `example_traces.json`, a self-contained `report.html`, and a `manifest.json` with checksums.

Three metrics in `summary.json` help interpret the results.

- **Success across seeds** (`seed_consistency`). A workflow, business variant, and condition count as a success only if every seed succeeds. Seeds change where the fault occurs and when late commits or stale reads occur. This reveals policies that recover only at certain steps. In the default matrix, `no_retry` completed 21.1% of individual episodes, but only 12.5% of cases succeeded across all 3 seeds. This differs from τ-bench's pass^k, which repeats the same task k times. See [related work](docs/RELATED_WORK.md).
- **Conditional recovery rate** (`conditional_recovery`, CRSR). A fault episode counts only if the same agent completed the clean episode for the same workflow, business variant, and seed. The `recoverable_faults` aggregate excludes permanent failures, which are unrecoverable by design.
- **Retry justification** (`retry_permission`). Each time an agent repeats a write after a timeout on that step, the evaluator checks whether the public service contract justifies the retry. The service must support idempotency and the agent must reuse the same `operation_id`. Other retries may succeed by chance. In the default matrix, `bounded_retry` completed 48/48 episodes under pre_commit_timeout, all through unjustified retries. All 336 retries by `idempotent_retry` were justified.

`progress.jsonl` saves completed episodes as the run progresses. Saved episodes do not turn an interrupted run into a successful one. The report highlights representative traces, prioritizing failures. The JSONL file retains every episode, including failures.

| Path | Purpose |
| --- | --- |
| `recovery_eval/workflows.py`, `engine.py` | Task contracts, underlying state, faults, policies, and scoring |
| `recovery_eval/agents.py` | Local and API models and the tool execution loop |
| `recovery_eval/regression.py` | Pair validation, cluster bootstrap, and regression gate |
| `recovery_eval/cli.py`, `artifacts.py` | CLI, run metadata, and filterable reports |
| `recovery_eval/mcp_server.py` | MCP stdio server |
| `tests/`, `integrations/` | Core and optional interface checks |
| `docs/`, `examples/` | Architecture, experiments, review and submission guides, and lightweight snapshots |

The v0.1 two-step experiment API remains available in `core.py/comparison.py/reporting.py/api_agent.py/local_model.py` for compatibility with earlier samples and tests. New commands use the v0.2 modules. Current scores exclude legacy results.

The code is available at [ltan0136/agent-recovery-eval](https://github.com/ltan0136/agent-recovery-eval). See [PR #1](https://github.com/ltan0136/agent-recovery-eval/pull/1) for the changes and review history. All four jobs in [CI run 39036962895](https://github.com/ltan0136/agent-recovery-eval/actions/runs/39036962895) passed, covering the core suite on Python 3.11, 3.12, and 3.13 plus the optional integrations. The original local experiment records, patches, and Git bundle remain available for review. The local version uses the MIT license. The repository owner should review attribution and licensing. Models and dependencies retain their respective licenses.
