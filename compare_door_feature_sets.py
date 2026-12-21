import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_occupancy_revisions import add_change_features
from diagnose_door_model import attach_context, diagnose_actions, pure_actions, summarize
from prepare_experiment_labels import ROOT, checksum
from train_experiment_models import fit_pipeline, make_features


FEATURE_DESCRIPTIONS = {
    "history": "Baseline: current levels plus preceding 1/5-minute means and variability",
    "changes": "Changes alone: current-minus-recent means, variability, SEN-minus-BME contrasts",
    "combined": "Baseline plus explicit changes/contrasts; deliberately retains redundant derived inputs",
}


def main():
    destination = ROOT / "models/door_feature_comparison_v1"
    if destination.exists():
        raise FileExistsError("Comparison already exists; preserve it and use a new version.")
    original = ROOT / "models/classification_trial_v1"
    original_protocol = json.loads((original / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((original / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["outputs"].items():
        if checksum(original / name) != digest:
            raise ValueError(f"Original trial has changed: {name}")
    frame, original_features, intervals, events, label_manifest, _ = make_features(ROOT / "data/events/prepared_v1")
    frame = attach_context(frame, intervals)
    frame, feature_sets = add_change_features(frame, original_features["current_and_history"])
    assert {name: len(columns) for name, columns in feature_sets.items()} == {"history": 40, "changes": 26, "combined": 58}
    assert all(len(columns) == len(set(columns)) for columns in feature_sets.values())
    destination.mkdir(parents=True)
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "fixed_feature_group_ablation_on_inspected_days_not_a_new_independent_test",
        "model": "Balanced Logistic Regression, same fixed hyperparameters for all groups, threshold 0.5",
        "feature_descriptions": FEATURE_DESCRIPTIONS, "feature_sets": feature_sets,
        "development_days": original_protocol["development_days"],
        "validation_folds": original_protocol["validation_folds"],
        "benchmark_days": original_protocol["test_days"],
        "training": "All original certain door labels on eligible training days; do not combine the occupied-only control or weaker occupancy-gap labels into this comparison.",
        "cohorts": "Day-excluded development CV and the original now-inspected four-day benchmark are reported separately.",
        "selection": "All three candidates reported. No automatic deployment, ensemble, threshold search, or unbiased winner estimate.",
        "representation_limit": "Changes/contrasts are derived linear combinations of baseline levels/means; they contain no new sensor information. Changes-only restricts representation. Combined features are redundant for linear Logistic Regression and can change regularization/emphasis, not its underlying sensor evidence.",
        "preprocessing": "Only current/past feature windows; imputation/scaling/class weights fitted on training rows only; histories reset at day/gap/invalid boundaries.",
        "event_metric": "Same 22 precisely timed occupied-room door actions; 3 readings confirm; already-new state before action is not a detection; windows bounded to 10 minutes or next interval end.",
        "final_validation": "A later selected configuration requires new prospective complete sessions; these data have already informed prior decisions.",
        "parent_trial_manifest_sha256": checksum(original / "manifest.json"),
        "label_manifest_sha256": checksum(ROOT / "data/events/prepared_v1/manifest.json"),
        "reading_sources": label_manifest["reading_sources"],
        "script_sha256": checksum(Path(__file__)),
        "dependency_sha256": {name: checksum(ROOT / name) for name in ["train_experiment_models.py", "diagnose_door_model.py", "compare_occupancy_revisions.py"]},
    }
    (destination / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    predictions, state_metrics, action_metrics, action_details, day_metrics, fold_audit = [], [], [], [], [], []
    actions = pure_actions(intervals, events)
    with threadpool_limits(limits=2):
        for feature_set, columns in feature_sets.items():
            pieces = []
            for fold_number, validation_days in enumerate(protocol["validation_folds"]):
                training = frame[frame["day"].isin(protocol["development_days"]) & ~frame["day"].isin(validation_days) & frame["door_label"].notna()]
                validation = frame[frame["day"].isin(validation_days)].copy()
                assert training["door_label"].nunique() == 2
                assert set(training["day"]).isdisjoint(validation["day"])
                model = fit_pipeline("logistic_regression", training[columns], training["door_label"].astype(int))
                validation["prediction"] = model.predict(validation[columns])
                validation["score"] = model.predict_proba(validation[columns])[:, 1]
                validation["cohort"] = "development_CV_already_inspected"
                validation["fold"] = fold_number
                pieces.append(validation)
                fold_audit.append({"feature_set": feature_set, "fold": fold_number,
                                   "training_days": sorted(training["day"].unique()), "validation_days": validation_days,
                                   "training_rows": len(training), "validation_rows": len(validation)})
            training = frame[frame["day"].isin(protocol["development_days"]) & frame["door_label"].notna()]
            benchmark = frame[frame["day"].isin(protocol["benchmark_days"])].copy()
            assert set(training["day"]).isdisjoint(benchmark["day"])
            model = fit_pipeline("logistic_regression", training[columns], training["door_label"].astype(int))
            benchmark["prediction"] = model.predict(benchmark[columns])
            benchmark["score"] = model.predict_proba(benchmark[columns])[:, 1]
            benchmark["cohort"] = "original_four_benchmark_days_already_inspected"
            benchmark["fold"] = -1
            pieces.append(benchmark)
            if feature_set == "history":
                saved = pd.read_csv(original / "test_predictions.csv.gz")
                saved = saved[saved["target"] == "door"].copy()
                saved["timestamp_utc"] = pd.to_datetime(saved["timestamp_utc"], format="mixed", utc=True)
                joined = benchmark.merge(saved[["timestamp_utc", "prediction", "positive_class_score"]], on="timestamp_utc", suffixes=("", "_saved"), validate="one_to_one")
                assert len(joined) == len(benchmark)
                assert joined["prediction"].eq(joined["prediction_saved"]).all()
                assert np.allclose(joined["score"], joined["positive_class_score"])
            joblib.dump({"pipeline": model, "feature_columns": columns, "feature_set": feature_set, "protocol": protocol}, destination / f"exploratory_{feature_set}_model.joblib")
            all_rows = pd.concat(pieces, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
            all_rows["feature_set"] = feature_set
            assert all_rows["timestamp_utc"].is_unique
            for cohort, rows in all_rows.groupby("cohort"):
                identity = {"feature_set": feature_set, "feature_count": len(columns), "cohort": cohort}
                scopes = {
                    "all_known": rows,
                    "occupied_known": rows[rows["occupancy_count"].gt(0)],
                    "occupied_2min_into_known_state": rows[rows["occupancy_count"].gt(0) & rows["known_state_age_min"].ge(2)],
                }
                for scope, subset in scopes.items():
                    state_metrics.append({**identity, "scope": scope, **summarize(subset)})
                occupied = rows[rows["occupancy_count"].gt(0)]
                for day, subset in occupied.groupby("day"):
                    day_metrics.append({**identity, "day": day, **summarize(subset)})
                details, _ = diagnose_actions(rows, actions)
                details = pd.DataFrame(details)
                action_details.extend({**identity, **row} for row in details.to_dict("records"))
                action_metrics.append({
                    **identity, "actions": len(details),
                    "confirmed_within_2min": int(details["confirmed_within_2min"].sum()),
                    "confirmed_within_5min": int(details["confirmed_within_5min"].sum()),
                    "confirmed_within_10min": int(details["status"].eq("confirmed_3_readings").sum()),
                    "already_new_before_action": int(details["status"].str.startswith("already").sum()),
                    "not_confirmed": int(details["status"].eq("not_confirmed_within_available_10min").sum()),
                })
                result = state_metrics[-2]
                print(f"{feature_set}/{cohort}: closed={result['closed_recall']:.3f}, open={result['open_recall']:.3f}; actions within 2/5min={action_metrics[-1]['confirmed_within_2min']}/{action_metrics[-1]['confirmed_within_5min']} of {len(details)}", flush=True)
            saved_columns = ["timestamp_utc", "SEQ", "day", "door_label", "door_interval", "occupancy_count", "known_state_age_min", "prediction", "score", "cohort", "fold", "feature_set"]
            predictions.append(all_rows[saved_columns])
    states = pd.DataFrame(state_metrics)
    action_summary = pd.DataFrame(action_metrics)
    for name, table in [("state_metrics.csv", states), ("action_summary.csv", action_summary), ("action_details.csv", pd.DataFrame(action_details)), ("per_day_occupied.csv", pd.DataFrame(day_metrics))]:
        table.to_csv(destination / name, index=False)
    (destination / "fold_audit.json").write_text(json.dumps(fold_audit, indent=2), encoding="utf-8")
    pd.concat(predictions, ignore_index=True).to_csv(destination / "predictions.csv.gz", index=False)
    document = ["""<!doctype html><html><head><meta charset='utf-8'><title>Door features: alone or together?</title>
<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235;background:#f5f7fb}main{max-width:1350px;margin:auto}section{background:white;padding:20px;margin:20px 0;border:1px solid #dce3ec;border-radius:10px}.scroll{overflow:auto}table{border-collapse:collapse;font-size:14px}td,th{border:1px solid #ccd5df;padding:7px}.note{background:#fff4d6;padding:14px}</style></head><body><main>
<h1>Door prediction: baseline, changes alone, or both?</h1>
<p>We compare groups of inputs inside the SAME type of model, not three independent event detectors glued together. All three candidates use the same labels, day exclusions, training preprocessing, fixed Logistic Regression settings and 0.5 threshold. Occupancy-gap labels and the occupied-only training control are not added.</p>
<ul><li><b>History (40 inputs):</b> current environmental levels and preceding 1/5-minute means/variability.</li><li><b>Changes (26 inputs):</b> deviations from recent averages, five-minute variability and differences between the two temperature/humidity sensors; no original absolute-level inputs.</li><li><b>Combined (58 inputs):</b> original inputs plus explicit changes/contrasts.</li></ul>
<p class='note'>Derived changes do NOT create new sensor information. The original linear model can already express many such differences. Explicit derived inputs or restricting inputs may change regularization/emphasis; adding everything is not automatically better. This is a feature-group comparison, not an exhaustive individual-sensor selection.</p>
<p>Each predicted day is excluded from training. However, ALL these days have already been inspected, so this is exploratory reuse, not a new independent final test. Development and original benchmark results remain separate. We report every fixed candidate, not only whichever looks best. New prospective sessions are required after choosing a final configuration.</p>
"""]
    columns = ["feature_set", "feature_count", "closed_recall", "open_recall", "balanced_accuracy", "false_open_fraction_when_closed", "false_closed_fraction_when_open"]
    for cohort, title in [("development_CV_already_inspected", "Other 14 days: day-excluded development diagnostics"), ("original_four_benchmark_days_already_inspected", "Original four benchmark days: already inspected")]:
        document.append(f"<section><h2>{title}</h2><p>State scores below use occupied periods only. Recall means the fraction of known readings recognized in each state, not the fraction of successful door changes. Wrong-state rates and recognition speed matter alongside balanced accuracy. Fractions range from 0 to 1.</p><div class='scroll'>")
        table = states[states["cohort"].eq(cohort) & states["scope"].eq("occupied_known")][columns]
        document.append(table.round(4).to_html(index=False) + "</div><h3>Precisely timed actions, unchanged occupant count</h3><p>Three consecutive predictions confirm a change; already reporting the new state beforehand does not count. Physical anchor timing is approximate at 30-second sampling. The same 15 development or seven benchmark actions are evaluated in every candidate.</p><div class='scroll'>")
        document.append(action_summary[action_summary["cohort"].eq(cohort)].drop(columns="cohort").to_html(index=False) + "</div></section>")
    document.append("<section><h2>How this fits the project</h2><p>Use controlled comparisons: baseline, new feature group alone, combined group. Keep a candidate only when its trade-offs are useful across days, not because one inspected score improves. Combining useful feature groups inside one model is different from an ensemble that combines multiple models' predictions; no ensemble is fitted here. Occupancy and door state remain separate tasks until each has evidence of reliability. A future dashboard could display both outputs without making one depend on an unreliable prediction from the other.</p><p>No model is deployed, thresholds are not tuned, and no old data/results are overwritten. These saved models are exploratory artifacts, not approved live detectors.</p></section></main></body></html>")
    (destination / "index.html").write_text("".join(document), encoding="utf-8")
    output_manifest = {"status": "complete_exploratory_feature_comparison", "models_deployed": False,
                       "outputs": {path.name: checksum(path) for path in destination.iterdir()}}
    (destination / "manifest.json").write_text(json.dumps(output_manifest, indent=2), encoding="utf-8")
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
