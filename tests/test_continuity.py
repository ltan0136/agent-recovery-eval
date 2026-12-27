import unittest

from recovery_eval.continuity import campaign, run_handover
from recovery_eval.workflows import build_matrix


def order(fault="clean"):
    return build_matrix("inventory_order", variants=1, seeds=1, faults=fault)[0]


class ReplacementTests(unittest.TestCase):
    def test_crash_after_charge_preserves_one_effect_with_stable_intent(self):
        case = order()
        old = run_handover(case, "cursor_only", crash_after=[3])
        new = run_handover(case, "stable_intent", crash_after=[3])
        self.assertGreater(old["duplicate_effects"], 0)
        self.assertTrue(new["success"])
        self.assertEqual(new["duplicate_effects"], 0)
        self.assertEqual(new["handover"]["crashes"][0]["step"], 2)
        self.assertEqual(new["tool_calls"], 6)

    def test_pending_commits_settle_even_when_worker_stops(self):
        row = run_handover(order("late_commit"), "contract_aware",
                           idempotency=False, crash_after=[1])
        self.assertEqual(row["handover"]["stop"], "ambiguous_effect")
        self.assertFalse(row["claimed_success"])
        self.assertEqual(len(row["ledger"]), 1)
        self.assertEqual(row["tool_calls"], 2)

    def test_no_deduplication_requires_positive_evidence(self):
        good = run_handover(order(), "contract_aware", idempotency=False, crash_after=[2, 4])
        self.assertTrue(good["success"])
        self.assertEqual(good["tool_calls"], 7)
        for fault in ("stale_read", "pre_commit_timeout", "duplicate_delivery"):
            row = run_handover(order(fault), "contract_aware", idempotency=False, crash_after=[1])
            self.assertFalse(row["claimed_success"])
            self.assertEqual(row["handover"]["stop"], "ambiguous_effect")

    def test_replacing_workers_never_refreshes_the_budget(self):
        row = run_handover(order(), "contract_aware", crash_after=[1, 2, 3], max_calls=3)
        self.assertEqual(row["tool_calls"], 3)
        self.assertEqual(row["handover"]["stop"], "budget")
        self.assertEqual(len(row["handover"]["crashes"]), 3)
        self.assertEqual(len(row["ledger"]), 1)
        with self.assertRaises(ValueError):
            run_handover(order(), "stable_intent", crash_after=[1, 1])

    def test_campaign_counts_unreached_cuts_and_distinct_cases(self):
        report = campaign()
        for method, summary in report["methods"].items():
            rows = [d for d in report["details"] if d["method"] == method]
            self.assertEqual(len(rows), summary["planned"])
            self.assertEqual(summary["verified"], sum(d["verified"] and d["reached"] for d in rows))
            self.assertLess(summary["reached"], len(rows))
            self.assertEqual(report["cases_per_method"], len({d["case_id"] for d in rows}))
        self.assertGreater(report["methods"]["cursor_only"]["paired_regressions"], 0)
        self.assertEqual(report["methods"]["stable_intent"]["paired_regressions"], 0)
