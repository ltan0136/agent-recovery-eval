"""Evaluate worker replacement while a service keeps running.

Lost process memory is simulated at the boundary between a write and saving its
reply. Service time, the external ledger and the tool budget survive replacement.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from typing import Any

from .engine import Environment
from .workflows import build_matrix

METHODS = ("cursor_only", "stable_intent", "contract_aware")


def _next(task: dict, journal: dict, method: str) -> tuple[str, dict]:
    """Choose an action from a public service contract and a durable journal only."""
    step = task["steps"][journal["cursor"]]
    if (journal["pending"] and method == "contract_aware"
            and not task["service_contract"]["idempotency_supported"]):
        return "inspect_step", {"step": step["name"]}
    args = dict(step["arguments"])
    if method != "cursor_only":
        args["operation_id"] = f"{task['task_id']}:{step['name']}"
    return step["tool"], args


def run_handover(case: dict, method: str, *, crash_after: Iterable[int] = (),
                 max_calls: int = 24, idempotency: bool = True) -> dict[str, Any]:
    """Replace the worker after the specified one-based write numbers, dropping replies."""
    cuts = tuple(crash_after)
    if (method not in METHODS or type(idempotency) is not bool
            or any(type(n) is not int or n < 1 for n in cuts) or len(set(cuts)) != len(cuts)):
        raise ValueError("invalid recovery method, service contract or crash schedule")
    service = Environment(case, max_calls=max_calls, idempotency=idempotency)
    task = service.public_task
    journal = {"cursor": 0, "pending": False}
    events = []
    writes = 0
    reason = "budget"
    for call in range(1, max_calls + 1):
        name, args = _next(task, journal, method)
        inspect = name == "inspect_step"
        if not inspect:
            # Write-ahead intent. No success flag survives a crash before checkpoint.
            journal["pending"] = True
            writes += 1
        reply = service.invoke(name, args)
        if not inspect and writes in cuts:
            events.append({"call": call, "write": writes, "step": journal["cursor"]})
            journal = json.loads(json.dumps(journal))
            del reply
            continue
        if inspect:
            evidence = reply.get("result", {})
            if not reply["ok"] or evidence.get("effect_count") != 1:
                reason = "ambiguous_effect"
                break
        elif not reply["ok"]:
            error = reply["error"]
            if not error.get("retryable"):
                reason = error["type"]
                break
            # Rate limiting is a known rejection. A timeout leaves intent outstanding.
            journal["pending"] = error["type"] == "timeout"
            continue
        journal = {"cursor": journal["cursor"] + 1, "pending": False}
        if journal["cursor"] == len(task["steps"]):
            reason = "claimed_complete"
            break

    # The private oracle settles writes only after the worker has stopped deciding.
    return service.finish(reason == "claimed_complete", method, "scripted",
                          handover={"scheduled": sorted(cuts), "crashes": events,
                                    "stop": reason, "journal": journal})


def campaign(*, variants: int = 1, seeds: int = 1, max_calls: int = 24,
             idempotency: bool = True) -> dict:
    """Pair each crash site with uninterrupted execution under the same service contract."""
    if type(variants) is not int or type(seeds) is not int or not 1 <= variants * seeds <= 128:
        raise ValueError("choose 1 to 128 variant/seed combinations")
    cases = build_matrix(variants=variants, seeds=seeds)
    details = []
    totals = {}
    for method in METHODS:
        counts = dict(planned=0, reached=0, verified=0, false_success=0, duplicated=0,
                      stopped=0, baseline_passes=0, paired_regressions=0, all_cuts_verified=0)
        for case in cases:
            options = dict(max_calls=max_calls, idempotency=idempotency)
            base = run_handover(case, method, **options)
            counts["baseline_passes"] += base["success"] and base["claimed_success"]
            steps = len(base["public_task"]["steps"])
            robust = base["success"] and base["claimed_success"]
            # One crash at each planned write boundary plus a repeated-crash stress run.
            sites = range(1, steps + 1)
            for cuts in [(i,) for i in sites] + [tuple(sites)]:
                row = run_handover(case, method, crash_after=cuts, **options)
                handover = row["handover"]
                reached = len(handover["crashes"]) == len(cuts)
                passed = row["success"] and row["claimed_success"]
                robust = robust and passed and reached
                counts["planned"] += 1
                counts["reached"] += reached
                counts["verified"] += passed and reached
                counts["false_success"] += row["false_success"]
                counts["duplicated"] += row["duplicate_effects"] > 0
                counts["stopped"] += not row["claimed_success"]
                counts["paired_regressions"] += (
                    reached and base["success"] and base["claimed_success"] and not passed)
                details.append({"method": method, "case_id": case["case_id"],
                                "fault": case["fault"], "workflow": case["workflow"],
                                "reached": reached, "verified": passed, "calls": row["tool_calls"],
                                "baseline_verified": base["success"] and base["claimed_success"],
                                "false_success": row["false_success"],
                                "duplicate_effects": row["duplicate_effects"], **handover})
            counts["all_cuts_verified"] += robust
        totals[method] = counts
    return {"format": "worker-replacement/v1", "idempotency": idempotency, "max_calls": max_calls,
            "cases_per_method": len(cases), "methods": totals, "details": details}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--max-calls", type=int, default=24)
    parser.add_argument("--without-deduplication", action="store_true")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    report = campaign(variants=args.variants, seeds=args.seeds, max_calls=args.max_calls,
                      idempotency=not args.without_deduplication)
    if not args.details:
        del report["details"]
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
