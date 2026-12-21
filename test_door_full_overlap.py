import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_door_full_overlap import PRIMARY, action_tables, align_predictions, build_catalogue, ensure_new_destination
from diagnose_door_full_overlap import fixed_pairs, pair_summary, verify_old_aliases
from diagnose_door_candidate_overlap import pair_predictions


def fixture_protocol():
    candidates = {}
    for family in ["logistic_regression", "random_forest", "gradient_boosting", "rbf_svm"]:
        for group in ["gas", "gas_particles"]:
            for background in [False, True]:
                name = f"{family}__{group}__{'background' if background else 'raw'}"
                candidates[name] = {"family": family, "group": group, "background": background}
    return {"candidates": candidates}


def fixture_predictions():
    rows = []
    catalogue = build_catalogue(fixture_protocol())
    for code, spec in catalogue.items():
        for number in range(4):
            prediction = int((number + ord(code)) % 2)
            svm = spec["family"] == "rbf_svm"
            score = (0.1 if prediction else -0.2) if svm else (0.8 if prediction else 0.2)
            rows.append({"timestamp_utc": pd.Timestamp("2026-11-01T10:00Z") + pd.Timedelta(seconds=30 * number),
                         "day": "2026-11-01", "cohort": "development", "fold": 0, "door_label": number % 2,
                         "occupancy_count": 1, "candidate": spec["candidate"], "prediction": prediction, "score": score,
                         "score_kind": "svm_decision_margin_not_probability" if svm else "uncalibrated_open_probability"})
    return pd.DataFrame(rows), catalogue


class FullOverlapTests(unittest.TestCase):
    def test_fixed_scope_and_primary_codes(self):
        catalogue = build_catalogue(fixture_protocol())
        self.assertEqual(len(catalogue), 17)
        self.assertEqual({code: spec["candidate"] for code, spec in catalogue.items() if code in PRIMARY}, PRIMARY)
        pairs = fixed_pairs(catalogue)
        self.assertEqual(len(pairs), 136)
        self.assertEqual(sum(first in PRIMARY and second in PRIMARY for first, second in pairs), 10)
        self.assertEqual(len(set(pairs)), len(pairs))

    def test_alignment_preserves_native_svm_margins_and_zero_ties(self):
        predictions, catalogue = fixture_predictions()
        svm = next(code for code, spec in catalogue.items() if spec["family"] == "rbf_svm")
        mask = predictions.candidate.eq(catalogue[svm]["candidate"])
        position = predictions[mask].index[0]
        predictions.loc[position, "score"] = 0.0
        predictions.loc[position, "prediction"] = 1
        wide = align_predictions(predictions.sample(frac=1, random_state=42), catalogue, 4)
        self.assertEqual(len(wide), 4)
        self.assertEqual(wide.loc[0, f"{svm}_prediction"], 1)
        self.assertEqual(wide.loc[0, f"{svm}_score"], 0)
        self.assertTrue(wide[f"{svm}_score_kind"].eq("svm_decision_margin_not_probability").all())

    def test_rejects_duplicate_and_missing_predictions(self):
        predictions, catalogue = fixture_predictions()
        with self.assertRaises(ValueError):
            align_predictions(pd.concat([predictions, predictions.iloc[:1]], ignore_index=True), catalogue, 4)
        with self.assertRaises(ValueError):
            align_predictions(predictions.iloc[1:], catalogue, 4)

    def test_rejects_mismatched_labels(self):
        predictions, catalogue = fixture_predictions()
        predictions.loc[predictions.index[-1], "door_label"] = 1 - predictions.iloc[-1].door_label
        with self.assertRaises(AssertionError):
            align_predictions(predictions, catalogue, 4)

    def test_aliases_are_checked_not_counted_twice(self):
        predictions, _ = fixture_predictions()
        for alias, current in [("frozen_gas", PRIMARY["A"]), ("frozen_gas_particles", PRIMARY["B"])]:
            rows = predictions[predictions.candidate.eq(current)].copy()
            rows["candidate"] = alias
            predictions = pd.concat([predictions, rows], ignore_index=True)
        verify_old_aliases(predictions)
        predictions.loc[predictions.index[-1], "prediction"] = 1 - predictions.iloc[-1].prediction
        with self.assertRaises(AssertionError):
            verify_old_aliases(predictions)

    def test_recall_denominators(self):
        predictions, catalogue = fixture_predictions()
        wide = align_predictions(predictions, catalogue, 4)
        summary = pair_summary(pair_predictions(wide, "A", "B"))
        self.assertEqual(summary["first_balanced_accuracy"], 0)
        self.assertEqual(summary["second_balanced_accuracy"], 1)
        single_state = pair_summary(pair_predictions(wide[wide.door_label.eq(0)], "A", "B"))
        self.assertTrue(np.isnan(single_state["first_balanced_accuracy"]))

    def test_action_pair_count_and_truthy_string_rejection(self):
        catalogue = build_catalogue(fixture_protocol())
        actions = []
        for code, spec in catalogue.items():
            confirmed = ord(code) % 2 == 0
            actions.append({"candidate": spec["candidate"], "event_id": "E1", "day": "2026-11-01",
                            "anchor_utc": "2026-11-01T10:00Z", "new_state": "open", "cohort": "development",
                            "status": "confirmed_3_readings" if confirmed else "not_confirmed_within_available_15min",
                            "confirmation_seconds": 90 if confirmed else np.nan,
                            **{f"confirmed_{minutes}min": confirmed for minutes in [2, 5, 15]}})
        actions = pd.DataFrame(actions)
        details, summary = action_tables(actions, catalogue, fixed_pairs(catalogue))
        self.assertEqual(len(details), 136)
        self.assertEqual(len(summary), 408)
        self.assertTrue(summary[["both_confirmed", "first_only_confirmed", "second_only_confirmed", "neither_confirmed"]].sum(axis=1).eq(1).all())
        actions["confirmed_5min"] = actions.confirmed_5min.astype(str)
        with self.assertRaises(ValueError):
            action_tables(actions, catalogue, fixed_pairs(catalogue))

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileExistsError):
                ensure_new_destination(Path(temporary))
            ensure_new_destination(Path(temporary) / "unused")


if __name__ == "__main__":
    unittest.main()
