import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.svm import SVC

from compare_occupancy_classifier_families import FAMILY_SETTINGS, FAMILIES, REPRESENTATIONS, build_specifications, fit_predict
from compare_occupancy_history import METADATA, predict_fold
from compare_occupancy_joint_thermal import build_specifications as joint_specifications
from compare_occupancy_particle_additions import build_specifications as addition_specifications
from compare_occupancy_particle_sets import build_specifications as particle_specifications
from compare_occupancy_sensor_groups import build_specifications as group_specifications, select_candidate
from compare_occupancy_history import feature_sets
from test_occupancy_history import reference_columns


class OccupancyClassifierFamilyTests(unittest.TestCase):
    def setUp(self):
        features = feature_sets(reference_columns())
        parent = joint_specifications(addition_specifications(particle_specifications(), features), group_specifications(features))
        self.parent = parent
        self.specifications = build_specifications(parent)
        values = np.linspace(-2, 2, 60)
        self.training = pd.DataFrame({"signal": values, "label": (values > 0).astype(int), "day": "2026-10-17"})
        self.validation = pd.DataFrame({"signal": [-3.0, -0.5, 0.5, 3.0], "label": [0, 0, 1, 1], "day": "2026-10-18"})
        for frame in [self.training, self.validation]:
            for column in METADATA:
                if column not in frame:
                    frame[column] = "synthetic"

    def spec(self, family):
        return {"family": family, "columns": ["signal"]}

    def test_exact_eight_and_unchanged_feature_order(self):
        self.assertEqual(len(self.specifications), 8)
        for representation, reference in REPRESENTATIONS.items():
            for family in FAMILIES:
                spec = self.specifications[f"{family}__{representation}"]
                self.assertEqual(spec["columns"], self.parent[reference]["columns"])
                self.assertEqual(spec["history"], "15min")
                self.assertEqual(spec["feature_count"], 7 if representation == "pm1" else 37)

    def test_bad_feature_counts_rejected(self):
        changed = {name: dict(spec) for name, spec in self.parent.items()}
        changed["15min__pm1"]["columns"] = ["duplicate"] * 7
        with self.assertRaises(ValueError):
            build_specifications(changed)

    def test_fixed_families_training_only_preprocessing_and_scores(self):
        for family in FAMILIES:
            pipeline, predicted = fit_predict(self.training, self.validation, self.spec(family))
            for key, value in FAMILY_SETTINGS[family].items():
                self.assertEqual(pipeline.named_steps["model"].get_params()[key], value)
            np.testing.assert_array_equal(predicted.prediction, pipeline.predict(self.validation[["signal"]]))
            self.assertEqual("scaler" in pipeline.named_steps, family in {"logistic_regression", "rbf_svm"})
            self.assertAlmostEqual(pipeline.named_steps["imputer"].statistics_[0], 0)
            if family == "rbf_svm":
                self.assertTrue(predicted.occupied_score_uncalibrated.isna().all())
                self.assertTrue(np.isfinite(predicted.decision_margin).all())
                self.assertTrue(predicted.score_kind.eq("svm_decision_margin_not_probability").all())
            else:
                self.assertTrue(predicted.decision_margin.isna().all())
                self.assertTrue(predicted.occupied_score_uncalibrated.between(0, 1).all())

    def test_logistic_exact_previous_helper(self):
        _, current = fit_predict(self.training, self.validation, self.spec("logistic_regression"))
        previous = predict_fold(self.training, self.validation, ["signal"])
        np.testing.assert_array_equal(current.prediction, previous.prediction)
        np.testing.assert_allclose(current.occupied_score_uncalibrated, previous.occupied_score_uncalibrated, rtol=1e-12, atol=1e-12)

    def test_disjoint_dates_and_two_classes_required(self):
        for training, validation in [(self.training, self.validation.assign(day="2026-10-17")),
                                     (self.training.assign(label=1), self.validation)]:
            with self.assertRaises(ValueError):
                fit_predict(training, validation, self.spec("logistic_regression"))

    def test_unknown_family_and_nonfinite_data_rejected(self):
        with self.assertRaises(ValueError):
            fit_predict(self.training, self.validation, self.spec("arbitrary"))
        with self.assertRaises(ValueError):
            fit_predict(self.training, self.validation.assign(signal=np.nan), self.spec("rbf_svm"))

    def test_svm_native_zero_margin_not_rethresholded(self):
        with patch.object(SVC, "predict", return_value=np.ones(4, dtype=int)), patch.object(SVC, "decision_function", return_value=np.zeros(4)):
            _, predicted = fit_predict(self.training, self.validation, self.spec("rbf_svm"))
        self.assertTrue(predicted.prediction.eq(1).all())
        self.assertTrue(predicted.decision_margin.eq(0).all())

    def test_selector_uses_all_eight_and_fixed_tiebreak(self):
        scores = pd.DataFrame([{"candidate": candidate, "inner_fold": fold, "balanced_accuracy": 0.5}
                               for candidate in self.specifications for fold in range(3)])
        selected, ranking = select_candidate(scores, self.specifications)
        self.assertEqual(selected, "gradient_boosting__pm1")
        self.assertEqual(len(ranking), 8)
        with self.assertRaises(ValueError):
            select_candidate(scores.iloc[:-1], self.specifications)


if __name__ == "__main__":
    unittest.main()
