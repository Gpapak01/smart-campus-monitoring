import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from compare_door_sensor_selection import action_results
from diagnose_door_error_overlap import REFERENCES, load_predictions
from diagnose_door_model import pure_actions, summarize
from prepare_experiment_labels import ROOT, checksum


DESTINATION = ROOT / "models/door_equal_blend_v1"
BLEND = "equal_weight_score_blend"


def blend_scores(gas_scores, particle_scores):
    gas = np.asarray(gas_scores, dtype=float)
    particles = np.asarray(particle_scores, dtype=float)
    if gas.ndim != 1 or gas.shape != particles.shape:
        raise ValueError("Two equally sized one-dimensional score arrays are required.")
    if not np.isfinite(gas).all() or not np.isfinite(particles).all():
        raise ValueError("All scores must be finite.")
    if not ((gas >= 0) & (gas <= 1) & (particles >= 0) & (particles <= 1)).all():
        raise ValueError("All input scores must lie between zero and one.")
    scores = 0.5 * gas + 0.5 * particles
    return scores, (scores > 0.5).astype(int)


def check_blend():
    gas = np.array([0.8, 0.8, 0.2, 0.1, 0.7, 0.5])
    particles = np.array([0.6, 0.1, 0.4, 0.7, 0.3, 0.5])
    scores, predictions = blend_scores(gas, particles)
    np.testing.assert_allclose(scores, [0.7, 0.45, 0.3, 0.4, 0.5, 0.5])
    np.testing.assert_array_equal(predictions, [1, 0, 0, 0, 0, 0])
    reverse_scores, reverse_predictions = blend_scores(particles, gas)
    np.testing.assert_array_equal(reverse_scores, scores)
    np.testing.assert_array_equal(reverse_predictions, predictions)
    prefix_scores, prefix_predictions = blend_scores(gas[:3], particles[:3])
    np.testing.assert_array_equal(prefix_scores, scores[:3])
    np.testing.assert_array_equal(prefix_predictions, predictions[:3])
    agreed = (gas > 0.5) == (particles > 0.5)
    np.testing.assert_array_equal(predictions[agreed], (gas[agreed] > 0.5).astype(int))
    for bad_gas, bad_particles in [([np.nan], [0.5]), ([-0.1], [0.5]), ([0.5], [1.1]), ([0.5], [0.5, 0.6])]:
        try:
            blend_scores(bad_gas, bad_particles)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid scores must be rejected.")
    print("Blend checks passed: fixed equal weights, threshold/tie rule, symmetry, prefix invariance, agreement preservation and invalid-input rejection.", flush=True)


def load_inputs():
    paired, parent_protocol, before_hashes = load_predictions()
    parent = ROOT / "models/door_particle_sets_v1"
    original = pd.read_csv(parent / "predictions.csv.gz")
    original["timestamp_utc"] = pd.to_datetime(original.timestamp_utc, format="mixed", utc=True)
    scores = original[original.candidate.isin(REFERENCES)].pivot(index="timestamp_utc", columns="candidate", values="score")
    scores = scores.rename(columns={REFERENCES[0]: "gas_score", REFERENCES[1]: "particles_score"})
    paired = paired.merge(scores, left_on="timestamp_utc", right_index=True, how="left", validate="one_to_one")
    assert len(paired) == parent_protocol["known_rows"] == 7148
    assert paired[["gas_score", "particles_score"]].notna().all().all()
    for prefix in ["gas", "particles"]:
        np.testing.assert_array_equal(paired[f"{prefix}_prediction"], paired[f"{prefix}_score"].gt(0.5).astype(int))
    paired["blend_score"], paired["blend_prediction"] = blend_scores(paired.gas_score, paired.particles_score)
    assert paired.loc[paired.models_agree, "blend_prediction"].equals(paired.loc[paired.models_agree, "gas_prediction"])
    assert not (paired.outcome.eq("both_wrong") & paired.blend_prediction.eq(paired.door_label)).any()
    assert set(paired[paired.cohort.str.startswith("development")].day) == set(parent_protocol["development_days"])
    assert set(paired[paired.cohort.str.startswith("original")].day) == set(parent_protocol["benchmark_days"])
    dependencies = ["compare_door_sensor_selection.py", "diagnose_door_error_overlap.py", "diagnose_door_model.py", "prepare_experiment_labels.py"]
    for name in dependencies:
        if name in parent_protocol["dependency_hashes"]:
            assert checksum(ROOT / name) == parent_protocol["dependency_hashes"][name], name
        before_hashes[name] = checksum(ROOT / name)
    labels = ROOT / "data/events/prepared_v1"
    intervals = pd.read_csv(labels / "intervals.csv", keep_default_na=False)
    events = pd.read_csv(labels / "event_audit.csv", dtype="string", keep_default_na=False)
    metadata = ["timestamp_utc", "day", "cohort", "fold", "door_label", "occupancy_count"]
    predictions = []
    for name, prefix in [(REFERENCES[0], "gas"), (REFERENCES[1], "particles"), (BLEND, "blend")]:
        predictions.append(paired[metadata].assign(candidate=name, prediction=paired[f"{prefix}_prediction"], score=paired[f"{prefix}_score"]))
    output = pd.concat(predictions, ignore_index=True)
    assert not output.duplicated(["candidate", "timestamp_utc"]).any()
    assert output.groupby("candidate").size().eq(7148).all()
    return paired, output, intervals, events, parent_protocol, before_hashes


def build_tables(predictions, paired, intervals, events):
    state_rows, day_rows, action_rows = [], [], []
    actions = pure_actions(intervals, events)
    for (name, cohort), subset in predictions.groupby(["candidate", "cohort"]):
        for scope, rows in [("all_known", subset), ("occupied_known", subset[subset.occupancy_count.gt(0)])]:
            state_rows.append({"candidate": name, "cohort": cohort, "scope": scope, **summarize(rows)})
        for day, rows in subset.groupby("day"):
            day_rows.append({"candidate": name, "cohort": cohort, "day": day, **summarize(rows)})
        action_rows.extend({"candidate": name, "cohort": cohort, **row} for row in action_results(subset, actions))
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
    differences = []
    for reference_name in REFERENCES:
        reference = daily[daily.candidate.eq(reference_name)].set_index("day")
        for row in daily[daily.candidate.eq(BLEND)].itertuples():
            reference_score = reference.loc[row.day, "balanced_accuracy"]
            differences.append({"reference": reference_name, "day": row.day, "cohort": row.cohort,
                                "reference_balanced_accuracy": reference_score,
                                "blend_balanced_accuracy": row.balanced_accuracy,
                                "difference": row.balanced_accuracy - reference_score})
    changes = []
    for cohort, rows in paired.groupby("cohort"):
        blend_correct = rows.blend_prediction.eq(rows.door_label)
        disagree = ~rows.models_agree
        for prefix, name in [("gas", REFERENCES[0]), ("particles", REFERENCES[1])]:
            reference_correct = rows[f"{prefix}_prediction"].eq(rows.door_label)
            changes.append({"cohort": cohort, "reference": name, "rows": len(rows),
                            "corrected_errors": int((blend_correct & ~reference_correct).sum()),
                            "new_errors": int((~blend_correct & reference_correct).sum()),
                            "disagreement_rows": int(disagree.sum()),
                            "blend_correct_on_disagreements": int((disagree & blend_correct).sum()),
                            "blend_disagreement_accuracy": blend_correct[disagree].mean(),
                            "both_wrong_cases_changed": int((rows.outcome.eq("both_wrong") & blend_correct).sum())})
    paired = paired.copy()
    paired["blend_correct"] = paired.blend_prediction.eq(paired.door_label)
    outcome_summary = paired.groupby(["cohort", "outcome"]).agg(
        rows=("blend_correct", "size"), blend_correct=("blend_correct", "sum"), blend_accuracy=("blend_correct", "mean"),
    ).reset_index()
    return states, daily, details, action_summary, equal_day, pd.DataFrame(differences), pd.DataFrame(changes), outcome_summary


def main():
    parser = argparse.ArgumentParser(description="One predeclared 50/50 door-score blend; no retraining, weight search or threshold tuning.")
    parser.add_argument("--check-only", action="store_true", help="Validate and summarize the fixed blend without writing output.")
    arguments = parser.parse_args()
    if not arguments.check_only and DESTINATION.exists():
        raise FileExistsError(f"Existing results are preserved: {DESTINATION}")
    check_blend()
    paired, predictions, intervals, events, parent_protocol, before_hashes = load_inputs()
    print(f"Input checks passed: {len(paired)} matched labelled timestamps; original no-time scores and labels unchanged.", flush=True)
    if not arguments.check_only:
        DESTINATION.mkdir()
        protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "ongoing_door_state",
                    "purpose": "Single predeclared equal-score ensemble against two frozen no-time references",
                    "members": REFERENCES, "weights": [0.5, 0.5], "score": "Arithmetic average of the two stored class1/open scores",
                    "threshold": 0.5, "tie_rule": "Predict open only above0.5; exact0.5 predicts closed, matching base logistic prediction convention",
                    "fitting": "No base model retraining, learned weights, selector, calibration or threshold/smoothing search. Reuse each member's exact existing out-of-day scores from the same fold.",
                    "history": parent_protocol["history"], "outer_folds": parent_protocol["outer_folds"],
                    "known_rows": len(paired), "development_days": parent_protocol["development_days"], "benchmark_days": parent_protocol["benchmark_days"],
                    "limitation": "All dates already repeatedly inspected; exploratory grouped-day comparison, NOT new independent, chronological or cross-room validation. Member scores are not calibrated confidence. Fixed recipe declared before this run, not chosen for its result.",
                    "scope_limit": "No hour/weekday, occupancy training or relabelling, expected-background/residual model, new feature/model combinations, learned gate, abstention policy, firmware or dashboard deployment.",
                    "source_hashes": before_hashes, "script_sha256": checksum(Path(__file__))}
        (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    states, daily, details, actions, equal_day, differences, changes, outcomes = build_tables(predictions, paired, intervals, events)
    primary = states[states.scope.eq("all_known")]
    columns = ["candidate", "accuracy", "balanced_accuracy", "closed_recall", "open_recall",
               "false_open_runs_per_known_state_hour", "false_closed_runs_per_known_state_hour"]
    print(primary[primary.cohort.str.startswith("development")][columns].round(4).to_string(index=False), flush=True)
    if not arguments.check_only:
        for filename, table in [("state_metrics.csv", states), ("per_day_metrics.csv", daily), ("action_details.csv", details),
                                ("action_summary.csv", actions), ("equal_day_summary.csv", equal_day),
                                ("paired_day_comparison.csv", differences), ("corrections_and_regressions.csv", changes),
                                ("blend_by_original_outcome.csv", outcomes)]:
            table.to_csv(DESTINATION / filename, index=False)
        predictions.to_csv(DESTINATION / "predictions.csv.gz", index=False)
        paired.to_csv(DESTINATION / "paired_scores.csv.gz", index=False)
        recipe = {"purpose": "Research-only recipe, not a deployed wrapper or a newly trained estimator", "weights": [0.5, 0.5],
                  "members": [{"candidate": name, "artifact": f"models/door_particle_sets_v1/exploratory_{name}.joblib",
                               "sha256": checksum(ROOT / f"models/door_particle_sets_v1/exploratory_{name}.joblib")} for name in REFERENCES],
                  "open_score_rule": "0.5*gas_open_score + 0.5*particle_open_score", "open_when": "score>0.5", "exact_half": "closed",
                  "fitted_members": "Existing members fitted on14development dates; not refitted on all18dates for deployment",
                  "extra_history_or_wait": "None beyond existing fifteen-minute sensor history and thirty-second incoming readings"}
        (DESTINATION / "ensemble_recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        document = ["<!doctype html><html><head><meta charset='utf-8'><title>Fixed equal-weight door ensemble</title>",
                    "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}</style></head><body>",
                    "<h1>One fixed50/50score average: board0036door state</h1>",
                    "<p>Gas-only and gas+PM1+PM2.5+PM10 members, no time inputs. Average the stored open scores; predict open above0.5, exact tie closed. No new training, weight/threshold search, learned switching, occupancy work, background model or deployment. Table values are fractions, not percentages; scores are not calibrated confidence.</p>",
                    "<h2>Fourteen development dates: all known states</h2><div class='scroll'>",
                    primary[primary.cohort.str.startswith("development")][columns].round(4).to_html(index=False), "</div>",
                    "<h2>Four old benchmark dates, already inspected</h2><div class='scroll'>",
                    primary[primary.cohort.str.startswith("original")][columns].round(4).to_html(index=False), "</div>",
                    "<h2>Equal-day scores</h2><p>Only dates with both known states have defined daily balanced accuracy; all dates remain in the pooled tables.</p>", equal_day.round(4).to_html(index=False),
                    "<h2>Action timing</h2><p>Same three-reading confirmation, ending at the next interval end or15minutes. Already predicting the desired state before the action is not successful detection. Wrong-state run rates use corresponding known true-state hours, not validated continuous alarm deployment.</p><div class='scroll'>",
                    actions.to_html(index=False), "</div><h2>Corrections versus new errors</h2><div class='scroll'>", changes.round(4).to_html(index=False),
                    "</div><h2>Per-day results</h2><div class='scroll'>", daily.round(4).to_html(index=False),
                    "</div><p>All dates repeatedly inspected: this is not new independent validation. The earlier either-correct oracle ceiling is not the achieved blend result. Do not start a weight search or deploy a new state automatically.</p></body></html>"]
        (DESTINATION / "index.html").write_text("\n".join(document), encoding="utf-8")
    assert before_hashes == {name: checksum(ROOT / name) for name in before_hashes}
    if not arguments.check_only:
        manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_files_unchanged": True,
                    "fixed_blend_checks_passed": True, "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
        (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Fixed ensemble comparison complete; no models refitted and no old outputs changed.", flush=True)


if __name__ == "__main__":
    main()
