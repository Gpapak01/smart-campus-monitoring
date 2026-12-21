import unittest

import numpy as np
import pandas as pd

from compare_occupancy_equal_blend import BLEND, make_predictions
from compare_occupancy_revisions import transition_results
from verify_occupancy_equal_blend import independent_actions, independent_metrics


def matrix():
    return pd.DataFrame({"scenario": "original", "timestamp_utc": pd.date_range("2026-11-01T10:00:00Z", periods=6, freq="30s"),
        "SEQ": np.arange(6), "day": "2026-11-01", "label": [0, 0, 1, 1, 1, 1], "interval": "I1", "evidence": "original",
        "door_context": "closed", "fold": 1, "A_score": [.8, .8, .2, .1, .7, .5], "B_score": [.6, .1, .4, .7, .3, .5],
        "A_prediction": [1, 1, 0, 0, 1, 0], "B_prediction": [1, 0, 0, 1, 0, 0]})


class OccupancyEqualBlendTests(unittest.TestCase):
    def test_exact_equal_rule_and_empty_ties(self):
        predictions = make_predictions(matrix())
        blend = predictions[predictions.candidate.eq(BLEND)]
        np.testing.assert_allclose(blend.occupied_score_uncalibrated, [.7, .45, .3, .4, .5, .5])
        np.testing.assert_array_equal(blend.prediction, [1, 0, 0, 0, 0, 0])
        self.assertEqual(len(predictions), 18)

    def test_member_scores_and_decisions_unchanged(self):
        original = matrix()
        predictions = make_predictions(original)
        for member in ["A", "B"]:
            frame = predictions[predictions.candidate.eq(member)]
            np.testing.assert_array_equal(frame.occupied_score_uncalibrated, original[f"{member}_score"])
            np.testing.assert_array_equal(frame.prediction, original[f"{member}_prediction"])

    def test_agreement_preserved_even_if_both_wrong(self):
        original = matrix()
        result = make_predictions(original).query("candidate == @BLEND")
        agrees = original.A_prediction.eq(original.B_prediction)
        np.testing.assert_array_equal(result.prediction.to_numpy()[agrees], original.loc[agrees, "A_prediction"])
        self.assertEqual(result.prediction.iloc[0], 1)
        self.assertEqual(original.label.iloc[0], 0)

    def test_swap_symmetry_and_prefix_invariance(self):
        original = matrix()
        swapped = original.rename(columns={"A_score": "B_score", "B_score": "A_score", "A_prediction": "B_prediction", "B_prediction": "A_prediction"})
        first = make_predictions(original).query("candidate == @BLEND").reset_index(drop=True)
        second = make_predictions(swapped).query("candidate == @BLEND").reset_index(drop=True)
        pd.testing.assert_frame_equal(first, second)
        prefix = make_predictions(original.iloc[:3]).query("candidate == @BLEND").reset_index(drop=True)
        pd.testing.assert_frame_equal(prefix, first.iloc[:3])

    def test_invalid_scores_decisions_labels_and_duplicates_rejected(self):
        for changed in [matrix().assign(A_score=np.nan), matrix().assign(B_score=np.inf), matrix().assign(A_score=-1),
            matrix().assign(B_score=1.1), matrix().assign(A_prediction=0), matrix().assign(label=2),
            pd.concat([matrix(), matrix().iloc[:1]]), matrix().iloc[:0]]:
            with self.assertRaises(ValueError):
                make_predictions(changed)

    def test_separate_scenarios_do_not_count_as_duplicate_times(self):
        original = matrix()
        predictions = make_predictions(pd.concat([original, original.assign(scenario="plus_recalled_locked")]))
        self.assertEqual(len(predictions), 36)

    def test_no_extra_temporal_delay_is_added(self):
        original = matrix().assign(A_score=.8, B_score=.8, A_prediction=1, B_prediction=1)
        predictions = make_predictions(original).query("candidate == @BLEND")
        self.assertEqual(predictions.timestamp_utc.min(), original.timestamp_utc.min())
        self.assertEqual(predictions.prediction.iloc[0], 1)

    def test_existing_action_confirmation_and_already_target_rule(self):
        original = matrix().assign(A_score=[.2, .2, .8, .8, .8, .8], B_score=[.2, .2, .8, .8, .8, .8],
            A_prediction=[0, 0, 1, 1, 1, 1], B_prediction=[0, 0, 1, 1, 1, 1])
        predictions = make_predictions(original).query("candidate == @BLEND")
        events = pd.DataFrame([{"timing_confidence": "reading_anchor", "event_type": "enter", "anchor_utc": "2026-11-01T10:01:00Z",
            "occupancy_count_after": "1", "event_id": "E1", "experiment_date": "2026-11-01"}])
        response = transition_results(predictions, events)[0]
        self.assertEqual(response["status"], "confirmed_3_readings")
        self.assertEqual(response["confirmation_seconds"], 60)
        changed = predictions.copy()
        changed.loc[changed.timestamp_utc.eq(pd.Timestamp("2026-11-01T10:00:30Z")), "prediction"] = 1
        self.assertEqual(transition_results(changed, events)[0]["status"], "already_new_state_before_action_not_a_detection")
        independent = independent_actions(predictions, events).iloc[0]
        self.assertEqual(independent.status, response["status"])
        self.assertEqual(independent.confirmation_seconds, response["confirmation_seconds"])
        self.assertEqual(independent_actions(changed, events).status.iloc[0], "already_new_state_before_action_not_a_detection")

    def test_independent_metric_denominators(self):
        rows = matrix().assign(prediction=[0, 1, 0, 0, 0, 1])
        scores = independent_metrics(rows)
        self.assertEqual(scores["empty_recall"], .5)
        self.assertEqual(scores["occupied_recall"], .25)
        self.assertEqual(scores["balanced_accuracy"], .375)
        self.assertEqual(scores["false_empty_runs_at_least_3_readings"], 1)
        self.assertEqual(scores["false_empty_runs_per_occupied_hour"], 30)
        self.assertEqual(scores["empty_precision"], .25)

    def test_independent_metric_run_gap_and_single_class(self):
        rows = matrix().assign(label=1, prediction=0)
        rows.loc[2:, "timestamp_utc"] += pd.Timedelta(minutes=2)
        scores = independent_metrics(rows)
        self.assertTrue(np.isnan(scores["balanced_accuracy"]))
        self.assertEqual(scores["false_empty_runs_at_least_3_readings"], 1)
        self.assertEqual(scores["false_empty_fraction_when_occupied"], 1)


if __name__ == "__main__":
    unittest.main()
