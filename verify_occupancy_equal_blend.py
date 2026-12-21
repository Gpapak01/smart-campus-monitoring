import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from prepare_experiment_labels import ROOT, checksum


DESTINATION = ROOT / "models/occupancy_equal_blend_v1"
BLEND = "fixed_equal_pm1_and_thermal_blend"
KEYS = ["scenario", "timestamp_utc", "SEQ", "day", "label", "interval", "evidence", "door_context", "fold"]


def independent_metrics(rows):
    actual = rows.label.to_numpy(int)
    predicted = rows.prediction.to_numpy(int)
    empty, occupied = actual == 0, actual == 1
    empty_recall = (predicted[empty] == 0).mean() if empty.any() else np.nan
    occupied_recall = (predicted[occupied] == 1).mean() if occupied.any() else np.nan
    times = rows.timestamp_utc.astype("int64").to_numpy()
    breaks = np.ones(len(rows), dtype=bool)
    breaks[1:] = (np.diff(times) > 45_000_000_000) | (actual[1:] != actual[:-1]) | (predicted[1:] != predicted[:-1]) | (rows.day.to_numpy()[1:] != rows.day.to_numpy()[:-1])
    starts = np.flatnonzero(breaks)
    lengths = np.diff(np.append(starts, len(rows)))
    wrong_runs = int(((lengths >= 3) & (actual[starts] == 1) & (predicted[starts] == 0)).sum())
    return {"balanced_accuracy": (empty_recall + occupied_recall) / 2, "accuracy": (actual == predicted).mean(),
        "empty_recall": empty_recall, "occupied_recall": occupied_recall, "false_empty_fraction_when_occupied": 1 - occupied_recall,
        "false_empty_runs_at_least_3_readings": wrong_runs,
        "false_empty_runs_per_occupied_hour": wrong_runs / (occupied.sum() / 120) if occupied.any() else np.nan,
        "empty_rows": int(empty.sum()), "occupied_rows": int(occupied.sum()), "days": rows.day.nunique(),
        "empty_precision": (actual[predicted == 0] == 0).mean() if (predicted == 0).any() else 0,
        "occupied_precision": (actual[predicted == 1] == 1).mean() if (predicted == 1).any() else 0}


def independent_actions(rows, events):
    output = []
    for event in events.to_dict("records"):
        if event["timing_confidence"] != "reading_anchor" or event["event_type"] not in ["enter", "exit", "leave_temporarily"] or not event["anchor_utc"]:
            continue
        anchor = pd.Timestamp(event["anchor_utc"])
        target = int(int(event["occupancy_count_after"]) > 0)
        elapsed = (rows.timestamp_utc - anchor).dt.total_seconds().to_numpy()
        before = np.flatnonzero((elapsed >= -60) & (elapsed < 0))
        after = np.flatnonzero((elapsed >= 0) & (elapsed < 300))
        truth, predictions = rows.label.to_numpy(int), rows.prediction.to_numpy(int)
        if not len(before) or not len(after) or not (truth[before] == 1 - target).all() or truth[after[0]] != target or elapsed[after[0]] > 45:
            continue
        after = after[truth[after] == target]
        correct = predictions[after] == target
        first = elapsed[after[np.flatnonzero(correct)[0]]] if correct.any() else np.nan
        status, delay = "not_confirmed_within_5min", np.nan
        if predictions[before[-1]] == target:
            status = "already_new_state_before_action_not_a_detection"
        else:
            intervals = np.diff(elapsed[after])
            endings = np.flatnonzero(correct[2:] & correct[1:-1] & correct[:-2] & (intervals[1:] <= 45) & (intervals[:-1] <= 45)) + 2
            if len(endings):
                status, delay = "confirmed_3_readings", elapsed[after[endings[0]]]
        output.append({"event_id": event["event_id"], "day": event["experiment_date"], "new_state": "occupied" if target else "empty",
            "status": status, "confirmation_seconds": delay, "first_correct_seconds": first, "available_after_seconds": elapsed[after[-1]]})
    return pd.DataFrame(output)


def verify():
    protocol = json.loads((DESTINATION / "protocol.json").read_text(encoding="utf-8"))
    manifest_path = DESTINATION / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for folder, entries in [(ROOT, protocol["source_hashes"]), (DESTINATION, manifest["outputs"])]:
        for name, digest in entries.items():
            assert checksum(folder / name) == digest, name
    assert protocol["weights"] == [.5, .5] and protocol["fits"] == 0 and not protocol["tuning_performed"]
    source = pd.read_csv(ROOT / "reports/occupancy_model_overlap_v1/aligned_predictions.csv.gz", float_precision="round_trip", keep_default_na=False)
    source.timestamp_utc = pd.to_datetime(source.timestamp_utc, format="mixed", utc=True)
    predictions = pd.read_csv(DESTINATION / "predictions.csv.gz", float_precision="round_trip", keep_default_na=False)
    predictions.timestamp_utc = pd.to_datetime(predictions.timestamp_utc, format="mixed", utc=True)
    assert len(source) == 21938 and len(predictions) == 65814 and set(predictions.candidate) == {"A", "B", BLEND}
    for candidate in ["A", "B", BLEND]:
        rows = predictions[predictions.candidate.eq(candidate)].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows[KEYS], source[KEYS])
        scores = (source.A_score.to_numpy() + source.B_score.to_numpy()) / 2 if candidate == BLEND else source[f"{candidate}_score"].to_numpy()
        np.testing.assert_array_equal(rows.occupied_score_uncalibrated, scores)
        np.testing.assert_array_equal(rows.prediction, scores > .5)
    for partition in protocol["fold_partitions"]:
        rows = source[source.scenario.eq(partition["scenario"]) & source.fold.eq(partition["outer_fold"])]
        assert len(rows) == partition["validation_rows"] and set(rows.day) == set(partition["outer_validation_days"])
    tables = {name: pd.read_csv(DESTINATION / f"{name}.csv") for name in ["comparison", "per_day", "per_fold", "door_context", "per_interval", "equal_day_summary", "event_response", "event_summary", "corrections", "paired_differences", "event_comparison"]}
    checked_metrics = 0
    for name, extra in [("comparison", []), ("per_day", ["day"]), ("per_fold", ["fold"]), ("door_context", ["door_context"])]:
        groups = ["scenario", "candidate", *extra]
        assert len(tables[name]) == predictions.groupby(groups).ngroups
        for keys, rows in predictions.groupby(groups, sort=False):
            selector = np.ones(len(tables[name]), dtype=bool)
            for column, value in zip(groups, keys):
                selector &= tables[name][column].eq(value).to_numpy()
            saved = tables[name].loc[selector]
            assert len(saved) == 1
            for column, value in independent_metrics(rows).items():
                np.testing.assert_allclose(saved[column].iloc[0], value, atol=1e-12, rtol=1e-12, equal_nan=True)
            checked_metrics += 1
    expected_intervals = []
    for (scenario, candidate, interval), rows in predictions.groupby(["scenario", "candidate", "interval"], sort=False):
        expected_intervals.append({"scenario": scenario, "candidate": candidate, "interval": interval, "day": rows.day.iloc[0], "evidence": rows.evidence.iloc[0],
            "state": "occupied" if rows.label.iloc[0] else "empty", "rows": len(rows), "correct_fraction": (rows.prediction == rows.label).mean()})
    expected_intervals = pd.DataFrame(expected_intervals)
    interval_keys = ["scenario", "candidate", "interval"]
    pd.testing.assert_frame_equal(tables["per_interval"].sort_values(interval_keys).reset_index(drop=True), expected_intervals.sort_values(interval_keys).reset_index(drop=True), atol=1e-12, rtol=1e-12)
    equal = tables["per_day"].groupby(["scenario", "candidate"], sort=False).balanced_accuracy.agg(days_with_both_classes="count", equal_day_mean_balanced_accuracy="mean").reset_index()
    pd.testing.assert_frame_equal(tables["equal_day_summary"], equal, atol=1e-12, rtol=1e-12)
    events = pd.read_csv(ROOT / "data/events/prepared_v1/event_audit.csv", dtype="string", keep_default_na=False)
    expected_actions = []
    for (scenario, candidate), rows in predictions.groupby(["scenario", "candidate"], sort=False):
        expected_actions.append(independent_actions(rows, events).assign(scenario=scenario, candidate=candidate))
    expected_actions = pd.concat(expected_actions, ignore_index=True)
    pd.testing.assert_frame_equal(tables["event_response"], expected_actions[tables["event_response"].columns], atol=1e-9, rtol=1e-12)
    event_summary = expected_actions.groupby(["scenario", "candidate", "new_state"], sort=False).agg(
        eligible_actions=("event_id", "size"), confirmed_within_5min=("status", lambda values: (values == "confirmed_3_readings").sum()),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum())).reset_index()
    pd.testing.assert_frame_equal(tables["event_summary"], event_summary)
    checked_corrections = 0
    for record in tables["corrections"].to_dict("records"):
        rows = predictions[predictions.scenario.eq(record["scenario"])]
        blend = rows[rows.candidate.eq(BLEND)].reset_index(drop=True)
        member = rows[rows.candidate.eq(record["reference"])].reset_index(drop=True)
        mask = np.ones(len(blend), dtype=bool) if record["state"] == "all" else blend.label.eq(0 if record["state"] == "empty" else 1).to_numpy()
        correct_blend = (blend.prediction == blend.label).to_numpy()[mask]
        correct_member = (member.prediction == member.label).to_numpy()[mask]
        assert record["rows"] == mask.sum()
        assert record["corrected_errors"] == (correct_blend & ~correct_member).sum()
        assert record["introduced_errors"] == (~correct_blend & correct_member).sum()
        assert record["net_additional_correct"] == correct_blend.sum() - correct_member.sum()
        checked_corrections += 1
    for record in tables["paired_differences"].to_dict("records"):
        subset = tables["comparison"][tables["comparison"].scenario.eq(record["scenario"])].set_index("candidate")
        for column, value in record.items():
            if column.endswith("_difference"):
                metric = column.removesuffix("_difference")
                np.testing.assert_allclose(value, subset.loc[BLEND, metric] - subset.loc[record["reference"], metric], atol=1e-12, rtol=1e-12)
    for record in tables["event_comparison"].to_dict("records"):
        for suffix, candidate in [("blend", BLEND), ("reference", record["reference"])]:
            details = tables["event_response"]
            saved = details[details.scenario.eq(record["scenario"]) & details.candidate.eq(candidate) & details.event_id.eq(record["event_id"])].iloc[0]
            assert record[f"status_{suffix}"] == saved.status
            for column in ["confirmation_seconds", "first_correct_seconds", "available_after_seconds"]:
                np.testing.assert_allclose(record[f"{column}_{suffix}"], saved[column], equal_nan=True)
    validation = {"independent_validation_passed": True, "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "protected_entries_unchanged": len(protocol["source_hashes"]), "verified_prediction_rows": len(predictions),
        "recomputed_state_day_fold_context_summaries": checked_metrics, "recomputed_intervals": len(expected_intervals),
        "recomputed_equal_day_summaries": len(equal), "recomputed_action_details": len(expected_actions), "recomputed_action_summaries": len(event_summary),
        "recomputed_correction_records": checked_corrections, "recomputed_difference_records": len(tables["paired_differences"]),
        "checked_action_pairs": len(tables["event_comparison"]), "fits": 0, "weights": [.5, .5], "models_deployed": False}
    if not manifest.get("independent_validation_passed"):
        (DESTINATION / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
        manifest.update(status="complete_independently_verified_fixed_comparison", independent_validation_passed=True)
        manifest["outputs"]["validation.json"] = checksum(DESTINATION / "validation.json")
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    else:
        recorded = json.loads((DESTINATION / "validation.json").read_text(encoding="utf-8"))
        for key in validation.keys() - {"verified_at_utc"}:
            assert recorded[key] == validation[key]
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    verify()
