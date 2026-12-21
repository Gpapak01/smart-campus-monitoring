import unittest

from compare_occupancy_history import feature_sets
from compare_occupancy_joint_thermal import ARCHIVED, REFERENCES, TARGET, build_specifications
from compare_occupancy_particle_additions import build_specifications as addition_specifications
from compare_occupancy_particle_sets import build_specifications as particle_specifications
from compare_occupancy_sensor_groups import build_specifications as group_specifications
from test_occupancy_history import reference_columns


class OccupancyJointThermalTests(unittest.TestCase):
    def setUp(self):
        self.features = feature_sets(reference_columns())
        self.additions = addition_specifications(particle_specifications(), self.features)
        self.groups = group_specifications(self.features)
        self.specifications = build_specifications(self.additions, self.groups)

    def test_exact_single_new_condition_and_three_controls(self):
        self.assertEqual(set(self.specifications), set(REFERENCES) | {TARGET})
        self.assertNotIn(ARCHIVED, self.specifications)
        self.assertTrue(all(spec["history"] == "15min" for spec in self.specifications.values()))

    def test_controls_preserve_feature_order(self):
        for name in REFERENCES[:2]:
            self.assertEqual(self.specifications[name]["columns"], self.additions[name]["columns"])
        self.assertEqual(self.specifications[REFERENCES[2]]["columns"], self.groups[REFERENCES[2]]["columns"])

    def test_exact_counts_and_unchanged_temperature_prefix(self):
        self.assertEqual([self.specifications[name]["feature_count"] for name in REFERENCES], [7, 22, 44])
        columns = self.specifications[TARGET]["columns"]
        self.assertEqual(len(columns), 37)
        self.assertEqual(len(set(columns)), 37)
        self.assertEqual(columns[:22], self.additions[REFERENCES[1]]["columns"])
        self.assertTrue(all(column.startswith(("BME_H__", "SEN_H__")) or column == "SEN_minus_BME_H" for column in columns[22:]))

    def test_whitelist_and_both_sensor_contrasts(self):
        target = self.specifications[TARGET]
        self.assertEqual(set(target["measurements"]), {"PM1", "BME_T", "SEN_T", "BME_H", "SEN_H"})
        self.assertIn("SEN_minus_BME_T", target["columns"])
        self.assertIn("SEN_minus_BME_H", target["columns"])
        for column in target["columns"]:
            self.assertTrue(column.split("__")[0] in target["measurements"] or column in {"SEN_minus_BME_T", "SEN_minus_BME_H"})

    def test_target_is_exact_existing_group_union(self):
        expected = set(self.additions[REFERENCES[1]]["columns"]) | set(self.additions["15min__pm1__plus_humidity"]["columns"])
        self.assertEqual(set(self.specifications[TARGET]["columns"]), expected)
        self.assertEqual(len(self.specifications[TARGET]["columns"]), len(self.groups[REFERENCES[2]]["columns"]) - 7)

    def test_missing_humidity_feature_rejected(self):
        changed = {name: dict(spec) for name, spec in self.additions.items()}
        changed["15min__pm1__plus_humidity"]["columns"] = changed["15min__pm1__plus_humidity"]["columns"][:-1]
        with self.assertRaises(ValueError):
            build_specifications(changed, self.groups)

    def test_duplicated_or_forbidden_feature_rejected(self):
        for extra in ["SEN_minus_BME_T", "SEQ"]:
            changed = {name: dict(spec) for name, spec in self.additions.items()}
            columns = list(changed["15min__pm1__plus_humidity"]["columns"])
            columns[-1] = extra
            changed["15min__pm1__plus_humidity"]["columns"] = columns
            with self.assertRaises(ValueError):
                build_specifications(changed, self.groups)


if __name__ == "__main__":
    unittest.main()
