import unittest

import numpy as np
import pandas as pd

from diagnose_door_candidate_overlap import CANDIDATES, OUTCOMES, action_comparison, outcome_runs
from diagnose_door_candidate_overlap import pair_predictions, summarize_pair, summarize_three


def fixture():
    return pd.DataFrame({"timestamp_utc": pd.date_range("2026-11-01T10:00:00Z", periods=4, freq="30s"),
                         "day": "2026-11-01", "cohort": "development", "fold": 0,
                         "door_label": [0, 0, 1, 1], "occupancy_count": 1,
                         "old_blend_prediction": [0, 0, 0, 0], "old_blend_score": [0.2] * 4,
                         "gas_background_prediction": [0, 1, 1, 0], "gas_background_score": [0.2, 0.8, 0.8, 0.2],
                         "boosting_background_prediction": [0, 1, 0, 1], "boosting_background_score": [0.2, 0.8, 0.2, 0.8]})


class CandidateOverlapTests(unittest.TestCase):
    def test_four_outcomes(self):
        paired = pair_predictions(fixture(), "old_blend", "gas_background")
        self.assertEqual(paired.outcome.tolist(), OUTCOMES)
        summary = summarize_pair(paired)
        for name in OUTCOMES:
            self.assertEqual(summary[name], 1)
        self.assertEqual(summary["first_accuracy"], 0.5)
        self.assertEqual(summary["second_accuracy"], 0.5)
        self.assertEqual(summary["either_correct_oracle_ceiling_NOT_a_model"], 0.75)
        self.assertEqual(summary["agreement_coverage"], 0.5)
        self.assertEqual(summary["accuracy_when_models_agree"], 0.5)

    def test_symmetry(self):
        first = summarize_pair(pair_predictions(fixture(), "old_blend", "gas_background"))
        second = summarize_pair(pair_predictions(fixture(), "gas_background", "old_blend"))
        for name in ["both_correct", "both_wrong", "agreement_coverage", "either_correct_oracle_ceiling_NOT_a_model"]:
            self.assertEqual(first[name], second[name])
        self.assertEqual(first["first_only_correct"], second["second_only_correct"])

    def test_no_agreement_and_empty_inputs(self):
        frame = fixture()
        frame["gas_background_prediction"] = 1 - frame.old_blend_prediction
        summary = summarize_pair(pair_predictions(frame, "old_blend", "gas_background"))
        self.assertEqual(summary["agreement_coverage"], 0)
        self.assertTrue(np.isnan(summary["accuracy_when_models_agree"]))
        empty = summarize_pair(pair_predictions(frame.iloc[:0], "old_blend", "gas_background"))
        self.assertEqual(empty["rows"], 0)
        self.assertTrue(np.isnan(empty["first_accuracy"]))

    def test_agreement_precision_not_truth_coverage(self):
        summary = summarize_pair(pair_predictions(fixture(), "old_blend", "gas_background"))
        self.assertEqual(summary["agreement_coverage_when_true_open"], 0.5)
        self.assertTrue(np.isnan(summary["agreed_open_prediction_precision"]))
        self.assertEqual(summary["agreed_closed_prediction_precision"], 0.5)

    def test_three_way_shared_failures(self):
        frame = fixture()
        summary = summarize_three(frame)
        self.assertEqual(summary["all_three_correct"], 1)
        self.assertEqual(summary["all_three_wrong"], 0)
        self.assertEqual(summary["at_least_one_correct_oracle_ceiling_NOT_a_model"], 1)
        frame.loc[3, "boosting_background_prediction"] = 0
        self.assertEqual(summarize_three(frame)["all_three_wrong"], 1)

    def test_runs_reset_at_gap_date_truth_and_outcome(self):
        frame = pd.concat([fixture().iloc[:1]] * 9, ignore_index=True)
        frame["timestamp_utc"] = pd.date_range("2026-11-01T10:00Z", periods=9, freq="30s")
        frame["door_label"] = 1
        frame.loc[3:, "timestamp_utc"] += pd.Timedelta(minutes=2)
        frame.loc[6:, "door_label"] = 0
        paired = pair_predictions(frame, "old_blend", "gas_background")
        runs = outcome_runs(paired)
        self.assertEqual([row["readings"] for row in runs], [3, 3, 3])
        self.assertEqual([row["span_seconds_first_to_last"] for row in runs], [60, 60, 60])
        self.assertEqual([row["outcome"] for row in runs], ["both_wrong", "both_wrong", "both_correct"])

    def test_action_pairing_does_not_invent_confirmations(self):
        rows = []
        for alias, candidate in CANDIDATES.items():
            for number in [0, 1]:
                confirmed = alias != "boosting_background" if number == 0 else alias == "boosting_background"
                rows.append({"candidate": candidate, "event_id": f"E{number}", "day": "2026-11-01",
                             "anchor_utc": f"2026-11-01T1{number}:00Z", "new_state": "open", "cohort": "development",
                             "status": "confirmed_3_readings" if confirmed else "not_confirmed_within_available_15min",
                             "confirmation_seconds": 90 if confirmed else np.nan,
                             **{f"confirmed_{minutes}min": confirmed for minutes in [2, 5, 15]}})
        details, summary = action_comparison(pd.DataFrame(rows))
        self.assertEqual(len(details), 6)
        pair = summary[(summary["first"] == "old_blend") & (summary["second"] == "boosting_background")]
        self.assertTrue(pair.first_only_confirmed.eq(1).all())
        self.assertTrue(pair.second_only_confirmed.eq(1).all())
        self.assertTrue(pair.neither_confirmed.eq(0).all())


if __name__ == "__main__":
    unittest.main()
