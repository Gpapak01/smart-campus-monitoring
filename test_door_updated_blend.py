import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from compare_door_updated_blend import BLEND, MEMBERS, PRIMARY, blend_scores, ensure_new_destination, make_predictions


def fixture_wide():
    frame = pd.DataFrame({"timestamp_utc": pd.date_range("2026-11-01T10:00Z", periods=4, freq="30s"),
                          "day": "2026-11-01", "cohort": "development", "fold": 0,
                          "door_label": [0, 1, 0, 1], "occupancy_count": 1})
    for code in PRIMARY:
        frame[f"{code}_score"] = [0.2, 0.8, 0.4, 0.6]
        frame[f"{code}_prediction"] = [0, 1, 0, 1]
        frame[f"{code}_score_kind"] = "uncalibrated_open_probability"
    frame["D_score"] = [0.8, 0.9, 0.1, 0.2]
    frame["D_prediction"] = [1, 1, 0, 0]
    return frame


class UpdatedBlendTests(unittest.TestCase):
    def test_exact_members_and_fixed_recipe(self):
        self.assertEqual(MEMBERS, ["logistic_regression__gas_particles__raw", "logistic_regression__gas__background"])
        frame = fixture_wide()
        original = frame.copy(deep=True)
        result = make_predictions(frame)
        combined = result[result.candidate.eq(BLEND)]
        np.testing.assert_allclose(combined.score, [0.5, 0.85, 0.25, 0.4])
        np.testing.assert_array_equal(combined.prediction, [0, 1, 0, 0])
        self.assertEqual(len(result), 24)
        self.assertFalse(result.duplicated(["candidate", "timestamp_utc"]).any())
        pd.testing.assert_frame_equal(frame, original)

    def test_prefix_symmetry_and_agreement(self):
        frame = fixture_wide()
        scores, decisions = blend_scores(frame.B_score, frame.D_score)
        reverse_scores, reverse_decisions = blend_scores(frame.D_score, frame.B_score)
        np.testing.assert_array_equal(scores, reverse_scores)
        np.testing.assert_array_equal(decisions, reverse_decisions)
        prefix = make_predictions(frame.iloc[:2])
        np.testing.assert_array_equal(prefix[prefix.candidate.eq(BLEND)].score, scores[:2])
        agreed = frame.B_prediction.eq(frame.D_prediction)
        np.testing.assert_array_equal(decisions[agreed], frame.loc[agreed, "B_prediction"])

    def test_rejects_bad_scores_and_native_margins(self):
        for bad in [np.nan, np.inf, -0.1, 1.1]:
            frame = fixture_wide()
            frame.loc[0, "D_score"] = bad
            with self.assertRaises(ValueError):
                make_predictions(frame)
        frame = fixture_wide()
        frame["D_score_kind"] = "svm_decision_margin_not_probability"
        with self.assertRaises(ValueError):
            make_predictions(frame)

    def test_rejects_duplicate_empty_and_unknown_labels(self):
        frame = fixture_wide()
        for bad in [pd.concat([frame, frame.iloc[:1]]), frame.iloc[:0], frame.assign(door_label=np.nan)]:
            with self.assertRaises(ValueError):
                make_predictions(bad)

    def test_rejects_changed_member_decisions(self):
        frame = fixture_wide()
        frame.loc[0, "B_prediction"] = 1
        with self.assertRaises(ValueError):
            make_predictions(frame)

    def test_protects_existing_results(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "results"
            ensure_new_destination(destination)
            destination.mkdir()
            with self.assertRaises(FileExistsError):
                ensure_new_destination(destination)


if __name__ == "__main__":
    unittest.main()
