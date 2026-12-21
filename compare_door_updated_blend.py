import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from compare_door_equal_blend import blend_scores
from compare_door_sensor_selection import action_results
from diagnose_door_candidate_overlap import METADATA, verify_unchanged
from diagnose_door_full_overlap import PRIMARY, ensure_new_destination, load_frozen
from diagnose_door_model import pure_actions, summarize
from prepare_experiment_labels import ROOT, checksum


SOURCE = ROOT / "models/door_background_models_v1"
DIAGNOSTIC = ROOT / "reports/door_full_overlap_v1"
DESTINATION = ROOT / "models/door_updated_blend_v1"
BLEND = "fixed_equal_particle_and_gas_background_blend"
MEMBERS = [PRIMARY["B"], PRIMARY["D"]]
LABELS = {
    PRIMARY["A"]: "A: old gas",
    PRIMARY["B"]: "B: old gas + particles",
    PRIMARY["C"]: "C: old A/B ensemble",
    PRIMARY["D"]: "D: gas + background",
    PRIMARY["E"]: "E: boosting, gas + particles + background",
    BLEND: "New: equal B/D ensemble",
}


def make_predictions(wide):
    if wide.empty or wide.timestamp_utc.duplicated().any():
        raise ValueError("Unique, nonempty matched timestamps are required.")
    if not wide.door_label.isin([0, 1]).all():
        raise ValueError("Only the existing known binary labels are allowed.")
    pieces = []
    for code, candidate in PRIMARY.items():
        if not wide[f"{code}_score_kind"].eq("uncalibrated_open_probability").all():
            raise ValueError("Only stored open probabilities, not SVM margins, may be used.")
        scores = wide[f"{code}_score"].to_numpy(dtype=float)
        if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("Finite probability scores in [0, 1] are required.")
        if not np.array_equal(wide[f"{code}_prediction"], (scores > 0.5).astype(int)):
            raise ValueError("Stored decisions must preserve the fixed threshold and tie rule.")
        pieces.append(wide[METADATA].assign(candidate=candidate, score=scores,
                      prediction=wide[f"{code}_prediction"].to_numpy(),
                      score_kind="uncalibrated_open_probability"))
    scores, predictions = blend_scores(wide.B_score, wide.D_score)
    agreed = wide.B_prediction.eq(wide.D_prediction)
    if not np.array_equal(predictions[agreed], wide.loc[agreed, "B_prediction"]):
        raise ValueError("A positive equal-weight average must preserve member agreement.")
    pieces.append(wide[METADATA].assign(candidate=BLEND, score=scores, prediction=predictions,
                  score_kind="uncalibrated_open_probability"))
    return pd.concat(pieces, ignore_index=True).sort_values(["candidate", "timestamp_utc"]).reset_index(drop=True)


def prepare_inputs():
    wide, original_actions, catalogue, parent, protected = load_frozen()
    diagnostic_protocol = json.loads((DIAGNOSTIC / "protocol.json").read_text())
    diagnostic_manifest = json.loads((DIAGNOSTIC / "manifest.json").read_text())
    if not diagnostic_manifest.get("independent_validation_passed"):
        raise ValueError("The completed fixed-matrix diagnostic must be validated first.")
    for name, digest in diagnostic_manifest["outputs"].items():
        if checksum(DIAGNOSTIC / name) != digest:
            raise ValueError(f"Diagnostic output changed: {name}")
    protected.update(diagnostic_protocol["source_hashes"])
    protected.update({str(path.relative_to(ROOT)): checksum(path) for path in DIAGNOSTIC.iterdir() if path.is_file()})
    for name in [Path(__file__).name, "test_door_updated_blend.py", "compare_door_equal_blend.py",
                 "compare_door_sensor_selection.py", "diagnose_door_model.py", "prepare_experiment_labels.py"]:
        protected[name] = checksum(ROOT / name)
    verify_unchanged(protected)
    for code, candidate in PRIMARY.items():
        if catalogue[code]["candidate"] != candidate:
            raise ValueError("The primary model identities changed.")
    for fold, days in enumerate(parent["outer_folds"]):
        if not wide.loc[wide.day.isin(days), "fold"].eq(fold).all():
            raise ValueError("Development predictions must use the original matched excluded-day fold.")
    if not wide.loc[wide.day.isin(parent["benchmark_days"]), "fold"].eq(-1).all():
        raise ValueError("Benchmark predictions must retain their original separate role.")
    labels = ROOT / "data/events/prepared_v1"
    intervals = pd.read_csv(labels / "intervals.csv", keep_default_na=False)
    events = pd.read_csv(labels / "event_audit.csv", dtype="string", keep_default_na=False)
    return wide, original_actions, parent, protected, pure_actions(intervals, events)


def build_tables(predictions, actions):
    state_rows, day_rows, fold_rows, action_rows = [], [], [], []
    for (candidate, cohort), subset in predictions.groupby(["candidate", "cohort"]):
        for scope, rows in [("all_known", subset), ("occupied_known", subset[subset.occupancy_count.gt(0)])]:
            state_rows.append({"candidate": candidate, "cohort": cohort, "scope": scope, **summarize(rows)})
        for day, rows in subset.groupby("day"):
            day_rows.append({"candidate": candidate, "cohort": cohort, "day": day, **summarize(rows)})
        for fold, rows in subset.groupby("fold"):
            fold_rows.append({"candidate": candidate, "cohort": cohort, "fold": fold, **summarize(rows)})
        action_rows.extend({"candidate": candidate, "cohort": cohort, **row} for row in action_results(subset, actions))
    states, daily, details = pd.DataFrame(state_rows), pd.DataFrame(day_rows), pd.DataFrame(action_rows)
    action_summary = details.groupby(["candidate", "cohort"]).agg(
        actions=("event_id", "size"), within_2min=("confirmed_2min", "sum"), within_5min=("confirmed_5min", "sum"),
        within_10min=("confirmed_10min", "sum"), within_15min=("confirmed_15min", "sum"),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum()),
    ).reset_index()
    equal_day = daily.groupby(["candidate", "cohort"]).agg(
        total_days=("day", "size"), two_state_days=("balanced_accuracy", "count"),
        mean_day_balanced_accuracy=("balanced_accuracy", "mean"), min_day_balanced_accuracy=("balanced_accuracy", "min"),
    ).reset_index()
    corrections, comparisons = [], []
    for candidate in PRIMARY.values():
        reference = predictions[predictions.candidate.eq(candidate)]
        combined = predictions[predictions.candidate.eq(BLEND)]
        paired = combined.merge(reference, on=METADATA, suffixes=("_blend", "_reference"), validate="one_to_one")
        if len(paired) != len(reference) or len(paired) != len(combined):
            raise ValueError("Reference and ensemble metadata do not match.")
        for cohort, rows in paired.groupby("cohort"):
            blend_correct = rows.prediction_blend.eq(rows.door_label)
            reference_correct = rows.prediction_reference.eq(rows.door_label)
            corrections.append({"reference": candidate, "cohort": cohort, "rows": len(rows),
                                "corrected_errors": int((blend_correct & ~reference_correct).sum()),
                                "introduced_errors": int((~blend_correct & reference_correct).sum()),
                                "net_additional_correct": int(blend_correct.sum() - reference_correct.sum())})
        reference_days = daily[daily.candidate.eq(candidate)]
        blend_days = daily[daily.candidate.eq(BLEND)]
        paired_days = blend_days.merge(reference_days, on=["cohort", "day"], suffixes=("_blend", "_reference"), validate="one_to_one")
        for row in paired_days.to_dict("records"):
            comparisons.append({"reference": candidate, "cohort": row["cohort"], "day": row["day"],
                                "reference_accuracy": row["accuracy_reference"], "blend_accuracy": row["accuracy_blend"],
                                "accuracy_difference": row["accuracy_blend"] - row["accuracy_reference"],
                                "reference_balanced_accuracy": row["balanced_accuracy_reference"],
                                "blend_balanced_accuracy": row["balanced_accuracy_blend"],
                                "balanced_accuracy_difference": row["balanced_accuracy_blend"] - row["balanced_accuracy_reference"]})
    return {"state_metrics": states, "per_day_metrics": daily, "per_fold_metrics": pd.DataFrame(fold_rows),
            "action_details": details, "action_summary": action_summary, "equal_day_summary": equal_day,
            "corrections_and_regressions": pd.DataFrame(corrections), "paired_day_comparison": pd.DataFrame(comparisons)}


def verify_references(tables, original_actions):
    for name in ["state_metrics", "per_day_metrics", "equal_day_summary"]:
        original = pd.read_csv(SOURCE / f"{name}.csv")
        keys = ["candidate", "cohort"] + (["scope"] if name == "state_metrics" else ["day"] if name == "per_day_metrics" else [])
        expected = original[original.candidate.isin(PRIMARY.values())].sort_values(keys).reset_index(drop=True)
        actual = tables[name][tables[name].candidate.isin(PRIMARY.values())].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
    keys = ["candidate", "cohort", "event_id"]
    expected = original_actions[original_actions.candidate.isin(PRIMARY.values())].sort_values(keys).reset_index(drop=True)
    actual = tables["action_details"][tables["action_details"].candidate.isin(PRIMARY.values())].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)


def write_report(tables, destination):
    primary = tables["state_metrics"].query("scope == 'all_known'")
    columns = ["candidate", "rows", "accuracy", "balanced_accuracy", "open_recall", "closed_recall",
               "false_open_runs_per_known_state_hour", "false_closed_runs_per_known_state_hour"]
    document = ["<!doctype html><html><head><meta charset='utf-8'><title>Updated fixed door ensemble</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}</style></head><body>",
                "<h1>One fixed B/D probability average: board 0036 door state</h1>",
                "<p>B = logistic gas + PM1/PM2.5/PM10; D = logistic gas + background forecast errors. Average their stored open scores 50/50; predict open only above 0.5. Exact tie means closed. No refitting, weight search, calibration, threshold tuning or dashboard deployment.</p>",
                "<p>All values below are fractions, not percentages. All dates have already been inspected; this is exploratory excluded-day evaluation, not independent validation. The pair was chosen after inspecting previous errors. Scores are not calibrated confidence.</p>"]
    for cohort, rows in primary.groupby("cohort"):
        document.extend([f"<h2>{cohort}</h2><div class='scroll'>", rows[columns].replace({"candidate": LABELS}).round(4).to_html(index=False), "</div>"])
    for title, name in [("Equal-day consistency", "equal_day_summary"), ("Original excluded-day folds", "per_fold_metrics"),
                        ("Action confirmations", "action_summary"), ("Corrected versus introduced errors", "corrections_and_regressions"),
                        ("All dates", "per_day_metrics")]:
        document.extend([f"<h2>{title}</h2><div class='scroll'>", tables[name].replace({"candidate": LABELS, "reference": LABELS}).round(4).to_html(index=False), "</div>"])
    document.append("<p>Action confirmation requires three consecutive desired-state predictions no more than 45 seconds apart, ending at the earlier of the next interval end or 15 minutes. Already predicting the new state before an action is not credited as detection. Wrong-state run rates use known-state sample hours, not validated continuous alarm operation. Background requires roughly 20 continuous minutes of startup history after a reset, not 20 minutes after each door action. Afterwards the fixed recipe can score each eligible 30-second reading; no new smoothing delay was added.</p><p>Open README.md for the interpretation. No occupancy model, labels, source data, firmware or existing dashboard was changed.</p></body></html>")
    (destination / "index.html").write_text("\n".join(document), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="One authorized equal particle/gas-background blend, without retraining or tuning.")
    parser.add_argument("--check-only", action="store_true", help="Validate frozen inputs only, without calculating the trial result or writing output.")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    wide, original_actions, parent, protected, actions = prepare_inputs()
    print(f"Frozen inputs verified: {len(wide)} timestamps and {len(protected)} protected files.", flush=True)
    if arguments.check_only:
        return
    DESTINATION.mkdir()
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "ongoing_door_state",
                "members": MEMBERS, "member_codes": ["B", "D"], "weights": [0.5, 0.5], "threshold": 0.5,
                "tie_rule": "Open only for score > 0.5; exact tie is closed.",
                "purpose": "One authorized update to the original ensemble: retain its particle member, replace its gas member with gas/background.",
                "selection": "Fixed pair chosen after inspecting development error overlap; no selection on this run or benchmark results, no weight or threshold search.",
                "no_refitting": True, "known_rows": len(wide), "development_rows": 5416, "benchmark_rows": 1732,
                "development_days": parent["development_days"], "benchmark_days": parent["benchmark_days"], "outer_folds": parent["outer_folds"],
                "history": "Existing 15-minute causal sensor histories; gas/background needs approximately 20 continuous startup minutes including its five-minute origin. No additional prediction cadence or smoothing change.",
                "evaluation": "Same excluded-day scores and labels, occupied-known secondary scope, state/day/fold errors and unchanged action rules. Unknown periods remain unknown.",
                "limitation": "Repeatedly inspected dates and post-hoc pair choice. Not fresh, chronological, prospective or cross-room validation; model scores are uncalibrated. No automatic deployment or occupancy work.",
                "source_hashes": protected, "script_sha256": checksum(Path(__file__))}
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    predictions = make_predictions(wide)
    tables = build_tables(predictions, actions)
    verify_references(tables, original_actions)
    predictions.to_csv(DESTINATION / "predictions.csv.gz", index=False)
    for name, table in tables.items():
        table.to_csv(DESTINATION / f"{name}.csv", index=False)
    recipe = {"purpose": "Research-only score-combination recipe, not a deployed estimator or inference service.",
              "weights": [0.5, 0.5], "open_when": "0.5 * particle_open_probability + 0.5 * gas_background_open_probability > 0.5",
              "exact_half": "closed", "members": [
                  {"candidate": candidate, "artifact": str((SOURCE / f"exploratory_{candidate}.joblib").relative_to(ROOT)),
                   "sha256": checksum(SOURCE / f"exploratory_{candidate}.joblib")} for candidate in MEMBERS],
              "background_context_artifact": "models/door_background_models_v1/background_final_context.joblib",
              "background_context_sha256": checksum(SOURCE / "background_final_context.joblib"),
              "feature_and_background_protocol": "models/door_background_models_v1/protocol.json",
              "feature_and_background_protocol_sha256": checksum(SOURCE / "protocol.json"),
              "evaluation_scores": "Original excluded-day scores for development; original final-development fits for benchmark. No refitting.",
              "readiness": "Approximately 20 continuous minutes after startup/day/gap reset, provided background training context is available; eligible 30-second scoring thereafter, not a fixed event detection delay."}
    (DESTINATION / "ensemble_recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    write_report(tables, DESTINATION)
    verify_unchanged(protected)
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_files_unchanged": True,
                "reference_metrics_and_actions_reproduced": True, "no_refitting": True,
                "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    primary = tables["state_metrics"].query("scope == 'all_known'")
    print(primary[primary.cohort.str.startswith("development")][["candidate", "accuracy", "balanced_accuracy", "open_recall", "closed_recall"]].round(5).to_string(index=False), flush=True)
    print("One fixed ensemble evaluated. No original data, models or reports were overwritten.", flush=True)


if __name__ == "__main__":
    main()
