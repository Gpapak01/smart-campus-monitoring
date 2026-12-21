import argparse
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from compare_occupancy_history import METADATA, ensure_new_destination, verify_unchanged
from compare_occupancy_joint_thermal import verified_protocol
from compare_occupancy_revisions import SCENARIOS
from compare_occupancy_sensor_groups import NESTED, inner_day_folds, select_candidate, simple_scores, summarize_predictions
from prepare_experiment_labels import ROOT, checksum
from train_experiment_models import fit_pipeline


PARENT = ROOT / "models/occupancy_joint_thermal_v1"
GROUP_SOURCE = ROOT / "models/occupancy_sensor_groups_v1"
DESTINATION = ROOT / "models/occupancy_classifier_families_v1"
REPRESENTATIONS = {"pm1": "15min__pm1", "pm1_thermal": "15min__pm1__plus_temperature_humidity"}
FAMILIES = ["logistic_regression", "random_forest", "gradient_boosting", "rbf_svm"]
FAMILY_SETTINGS = {
    "logistic_regression": {"C": 1.0, "class_weight": "balanced", "max_iter": 1500, "random_state": 42},
    "random_forest": {"n_estimators": 100, "max_depth": 6, "min_samples_leaf": 10,
                      "class_weight": "balanced_subsample", "random_state": 42, "n_jobs": 2},
    "gradient_boosting": {"max_iter": 100, "max_leaf_nodes": 15, "max_depth": 4,
                          "l2_regularization": 1, "early_stopping": False, "random_state": 42},
    "rbf_svm": {"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": "balanced",
                "probability": False, "cache_size": 256, "random_state": 42},
}


def build_specifications(parent_candidates):
    specifications = {}
    for representation, reference in REPRESENTATIONS.items():
        source = parent_candidates[reference]
        expected = 7 if representation == "pm1" else 37
        if source["history"] != "15min" or len(source["columns"]) != expected or len(set(source["columns"])) != expected:
            raise ValueError("Exactly the existing seven/37 extended-history inputs are required.")
        for family in FAMILIES:
            candidate = f"{family}__{representation}"
            specifications[candidate] = {**source, "columns": list(source["columns"]), "family": family,
                "representation": representation, "sensor_set": candidate, "feature_count": expected,
                "reference_candidate": reference}
    return specifications


def fit_predict(training, validation, spec):
    family, columns = spec["family"], spec["columns"]
    if family not in FAMILIES:
        raise ValueError("Only the four predeclared classifier families are permitted.")
    if set(training.day) & set(validation.day) or training.label.nunique() != 2 or validation.empty:
        raise ValueError("Two training states and disjoint, nonempty validation dates are required.")
    if not np.isfinite(training[columns]).all().all() or not np.isfinite(validation[columns]).all().all():
        raise ValueError("The common frozen finite-feature cohort must remain unchanged.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        if family == "rbf_svm":
            pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                                 ("model", SVC(**FAMILY_SETTINGS[family]))])
            pipeline.fit(training[columns], training.label.astype(int))
        else:
            pipeline = fit_pipeline(family, training[columns], training.label.astype(int))
    parameters = pipeline.named_steps["model"].get_params()
    if any(parameters[key] != value for key, value in FAMILY_SETTINGS[family].items()):
        raise ValueError("Classifier settings changed from the fixed door-family comparison.")
    if "scaler" in pipeline.named_steps:
        np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, training[columns].mean(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pipeline.named_steps["imputer"].statistics_, training[columns].median(), rtol=1e-12, atol=1e-12)
    output = validation[METADATA].copy()
    output["prediction"] = pipeline.predict(validation[columns])
    if family == "rbf_svm":
        output["decision_margin"] = pipeline.decision_function(validation[columns])
        output["occupied_score_uncalibrated"] = np.nan
        output["score_kind"] = "svm_decision_margin_not_probability"
        nonzero = output.decision_margin.ne(0)
        np.testing.assert_array_equal(output.loc[nonzero, "prediction"], output.loc[nonzero, "decision_margin"].gt(0).astype(int))
    else:
        output["occupied_score_uncalibrated"] = pipeline.predict_proba(validation[columns])[:, 1]
        output["decision_margin"] = np.nan
        output["score_kind"] = "uncalibrated_occupied_probability"
        np.testing.assert_array_equal(output.prediction, output.occupied_score_uncalibrated.gt(0.5).astype(int))
    return pipeline, output


def load_frozen():
    parent, groups = verified_protocol(PARENT), verified_protocol(GROUP_SOURCE)
    specifications = build_specifications(parent["candidates"])
    protected = dict(parent["source_hashes"])
    protected.update({path.relative_to(ROOT).as_posix(): checksum(path) for path in PARENT.iterdir() if path.is_file()})
    for name in [Path(__file__).name, "test_occupancy_classifier_families.py"]:
        protected[name] = checksum(ROOT / name)
    verify_unchanged(protected)
    data = pd.read_csv(PARENT / "labeled_features.csv.gz", float_precision="round_trip")
    data.timestamp_utc = pd.to_datetime(data.timestamp_utc, format="mixed", utc=True)
    columns = sorted({column for spec in specifications.values() for column in spec["columns"]})
    if len(data) != 7510 or data.timestamp_utc.duplicated().any() or not np.isfinite(data[columns]).all().all():
        raise ValueError("All 7510 unique finite-feature labelled timestamps must remain.")
    if parent["scenarios"] != {name: sorted(evidence) for name, evidence in SCENARIOS.items()}:
        raise ValueError("Label-evidence scenarios changed.")
    previous = pd.read_csv(PARENT / "out_of_fold_predictions.csv.gz", float_precision="round_trip")
    previous.timestamp_utc = pd.to_datetime(previous.timestamp_utc, format="mixed", utc=True)
    archived = pd.read_csv(GROUP_SOURCE / "out_of_fold_predictions.csv.gz", float_precision="round_trip")
    archived.timestamp_utc = pd.to_datetime(archived.timestamp_utc, format="mixed", utc=True)
    archived = archived[archived.candidate.isin(["5min__all", "15min__all"])].copy()
    events = pd.read_csv(ROOT / "data/events/prepared_v1/event_audit.csv", dtype="string", keep_default_na=False)
    for partition in parent["fold_partitions"]:
        rows = data[data.evidence.isin(SCENARIOS[partition["scenario"]])]
        training = rows[rows.day.isin(partition["outer_training_days"])]
        validation = rows[rows.day.isin(partition["outer_validation_days"])]
        if len(training) != partition["training_rows"] or len(validation) != partition["validation_rows"]:
            raise ValueError("Frozen fold row counts changed.")
        if inner_day_folds(training) != partition["inner_folds"]:
            raise ValueError("Frozen inner date partitions changed.")
    return data, events, parent, groups, specifications, previous, archived, protected


def verify_references(predictions, previous):
    keys = [*METADATA, "scenario", "fold", "prediction"]
    count = 0
    for representation, reference in REPRESENTATIONS.items():
        current = predictions[predictions.candidate.eq(f"logistic_regression__{representation}")].sort_values(["scenario", "timestamp_utc"]).reset_index(drop=True)
        original = previous[previous.candidate.eq(reference)].sort_values(["scenario", "timestamp_utc"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(current[keys], original[keys], check_dtype=False)
        np.testing.assert_allclose(current.occupied_score_uncalibrated, original.occupied_score_uncalibrated, rtol=1e-12, atol=1e-12)
        count += len(current)
    return count


def family_comparisons(predictions, comparison, specifications):
    differences, corrections = [], []
    for candidate, spec in specifications.items():
        reference = f"logistic_regression__{spec['representation']}"
        for scenario in SCENARIOS:
            rows = predictions[predictions.scenario.eq(scenario) & predictions.candidate.eq(candidate)]
            baseline = predictions[predictions.scenario.eq(scenario) & predictions.candidate.eq(reference)]
            paired = rows.merge(baseline, on=[*METADATA, "scenario", "fold"], suffixes=("_candidate", "_reference"), validate="one_to_one")
            if len(paired) != len(rows) or len(paired) != len(baseline):
                raise ValueError("Family comparisons must use exactly matching labelled rows.")
            current = comparison[comparison.scenario.eq(scenario) & comparison.candidate.eq(candidate)].iloc[0]
            old = comparison[comparison.scenario.eq(scenario) & comparison.candidate.eq(reference)].iloc[0]
            differences.append({"scenario": scenario, "candidate": candidate, "reference": reference,
                **{f"{metric}_difference": current[metric] - old[metric] for metric in
                   ["balanced_accuracy", "empty_recall", "false_empty_fraction_when_occupied", "false_empty_runs_per_occupied_hour"]}})
            for state, group in [("all", paired), ("empty", paired[paired.label.eq(0)]), ("occupied", paired[paired.label.eq(1)])]:
                correct, before = group.prediction_candidate.eq(group.label), group.prediction_reference.eq(group.label)
                corrections.append({"scenario": scenario, "candidate": candidate, "reference": reference, "state": state,
                    "rows": len(group), "corrected_errors": int((correct & ~before).sum()), "introduced_errors": int((~correct & before).sum())})
    return pd.DataFrame(differences), pd.DataFrame(corrections)


def write_report(tables, specifications):
    names = list(specifications)
    labels = [f"{spec['family'].replace('_', ' ')} | {'PM1' if spec['representation'] == 'pm1' else 'PM1 + T + H'}"
              for spec in specifications.values()]
    figure, axes = plt.subplots(1, 2, figsize=(15, 7))
    for axis, metric, title, palette in zip(axes, ["balanced_accuracy", "false_empty_fraction_when_occupied"],
            ["Balanced accuracy: higher is better", "Occupied wrongly called empty: lower is better"], ["viridis", "viridis_r"]):
        matrix = tables["comparison"].pivot(index="candidate", columns="scenario", values=metric).reindex(index=names, columns=list(SCENARIOS)) * 100
        picture = axis.imshow(matrix.to_numpy(), vmin=0, vmax=100, cmap=palette, aspect="auto")
        axis.set_yticks(range(len(names)), labels)
        axis.set_xticks(range(3), ["Original", "+ recalled", "+ all likely"])
        axis.set_title(title, fontsize=11)
        for row in range(len(names)):
            for column in range(3):
                value = matrix.iloc[row, column]
                background = picture.cmap(picture.norm(value))
                luminance = sum(weight * component for weight, component in zip([0.2126, 0.7152, 0.0722], background[:3]))
                axis.text(column, row, f"{value:.1f}%", ha="center", va="center", color="black" if luminance > 0.5 else "white")
        figure.colorbar(picture, ax=axis, shrink=0.8)
    figure.suptitle("Occupancy classifier families: fixed inputs, repeatedly inspected dates")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(DESTINATION / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    document = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Occupancy classifier families</title>",
        "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}img{max-width:100%}</style><body>",
        "<h1>Occupancy: four fixed classifiers, two fixed extended inputs</h1>",
        "<p>Same labels, 7510-row union, day folds and causal features. Eight configurations; no new sensors, time/background adjustment, hyperparameter search, threshold tuning, smoothing or ensemble. Tree boosting uses training-only balanced sample weights. SVM reports native decision margins, not probabilities. Nothing is deployed.</p>",
        "<p>Each evidence scenario refits a different labelled dataset. All dates already inspected: these are exploratory results, not independent future-day or cross-room validation. The separate nested selector chooses on training-side date folds only; it is not an ensemble and does not undo repeated human exploration. All table rates are fractions; the chart uses percentages. Unknown hours remain unlabelled.</p><img src='comparison.png' alt='All eight models across three evidence scenarios'>"]
    for name in ["comparison", "equal_day_summary", "event_summary", "family_differences", "per_day", "per_fold"]:
        document.extend([f"<h2>{name.replace('_', ' ').title()}</h2><div class='scroll'>", tables[name].round(5).to_html(index=False), "</div>"])
    document.append("<p>The original five-minute / three-consecutive-reading action rule is unchanged. Read README.md for interpretation. No automatic door trial, background trial or deployment follows.</p></body></html>")
    (DESTINATION / "index.html").write_text("\n".join(document), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Eight fixed occupancy classifier/representation comparisons.")
    parser.add_argument("--check-only", action="store_true")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    data, events, parent, groups, specifications, previous, archived, protected = load_frozen()
    print(f"Validated eight configurations, 7510 rows, 24 outer/72 inner partitions and {len(protected)} protected files.", flush=True)
    if arguments.check_only:
        return
    DESTINATION.mkdir()
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "occupancy_empty_or_occupied",
        "candidates": specifications, "candidate_count": 8, "family_settings": FAMILY_SETTINGS,
        "training": "Median imputer on training rows only; StandardScaler for LR/SVM only. HGB uses balanced training sample weights. Native predict decisions, no probability calibration; SVM margins are not occupied probabilities.",
        "scenarios": parent["scenarios"], "folds": parent["folds"], "fold_partitions": parent["fold_partitions"],
        "raw_unique_readings": parent["raw_unique_readings"], "reading_sources": parent["reading_sources"],
        "labelled_union_rows": len(data), "excluded_labelled_rows": 0, "primary_scenario": "original",
        "features": "Unchanged seven-input PM1 and 37-input PM1+T+H extended representations; causal histories and validity copied from verified parent. No time, calendar or background features.",
        "selection": "Three inner date folds per outer training partition; select mean inner balanced accuracy, then fewer features, then candidate name. Copy the selected outer predictions into a separate nested-selector stream. Outer dates never enter inner training/selection.",
        "scope_limit": "Only eight fixed configurations. No hyperparameter, sensor, background, clock, ensemble, threshold, smoothing, door or deployment trial.",
        "limitation": "Repeatedly inspected exploratory date folds, not prospective, chronological, independent or cross-room validation. Few confirmed absences; three scenarios change labels and refit, not three independent tests of one frozen model.",
        "source_hashes": protected, "script_sha256": checksum(Path(__file__))}
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    columns = sorted({column for spec in specifications.values() for column in spec["columns"]})
    data[[*METADATA, *columns]].to_csv(DESTINATION / "labeled_features.csv.gz", index=False)
    predictions, inner_scores, rankings, selections = [], [], [], []
    fits = 0
    with threadpool_limits(limits=2):
        for partition in parent["fold_partitions"]:
            scenario, fold = partition["scenario"], partition["outer_fold"]
            rows = data[data.evidence.isin(SCENARIOS[scenario])]
            training = rows[rows.day.isin(partition["outer_training_days"])]
            validation = rows[rows.day.isin(partition["outer_validation_days"])]
            local = []
            for inner_fold, excluded in enumerate(partition["inner_folds"]):
                inner_training, inner_validation = training[~training.day.isin(excluded)], training[training.day.isin(excluded)]
                if set(inner_training.day) & set(validation.day) or set(inner_validation.day) & set(validation.day):
                    raise ValueError("Outer validation date leaked into inner fitting or selection.")
                for candidate, spec in specifications.items():
                    _, predicted = fit_predict(inner_training, inner_validation, spec)
                    fits += 1
                    local.append({"scenario": scenario, "outer_fold": fold, "inner_fold": inner_fold, "candidate": candidate,
                        "training_rows": len(inner_training), "validation_rows": len(inner_validation), **simple_scores(predicted)})
            selected, ranking = select_candidate(pd.DataFrame(local), specifications)
            inner_scores.extend(local)
            rankings.append(ranking.assign(scenario=scenario, outer_fold=fold))
            selections.append({"scenario": scenario, "outer_fold": fold, "selected_candidate": selected,
                               "outer_validation_days": partition["outer_validation_days"]})
            for candidate, spec in specifications.items():
                _, predicted = fit_predict(training, validation, spec)
                fits += 1
                predicted = predicted.assign(scenario=scenario, fold=fold, candidate=candidate, selected_source=candidate)
                predictions.append(predicted)
                if candidate == selected:
                    predictions.append(predicted.assign(candidate=NESTED))
            print(f"Completed {scenario}, fold {fold + 1}/8; training-only selection: {selected}.", flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    reproduced = verify_references(predictions, previous)
    archived = archived.assign(selected_source="archived_full_input_control", score_kind="uncalibrated_occupied_probability", decision_margin=np.nan)
    predictions = pd.concat([predictions, archived], ignore_index=True)
    reporting = {**specifications, **{name: groups["candidates"][name] for name in ["5min__all", "15min__all"]}}
    tables = summarize_predictions(predictions, events, reporting)
    tables["family_differences"], tables["family_corrections"] = family_comparisons(predictions, tables["comparison"], specifications)
    predictions.to_csv(DESTINATION / "out_of_fold_predictions.csv.gz", index=False)
    pd.DataFrame(inner_scores).to_csv(DESTINATION / "inner_scores.csv", index=False)
    pd.concat(rankings, ignore_index=True).to_csv(DESTINATION / "inner_rankings.csv", index=False)
    (DESTINATION / "selected_by_training_fold.json").write_text(json.dumps(selections, indent=2) + "\n", encoding="utf-8")
    for name, table in tables.items():
        table.to_csv(DESTINATION / f"{name}.csv", index=False)
    write_report(tables, specifications)
    verify_unchanged(protected)
    checks = {"classifier_fits": fits, "outer_fits": 192, "inner_fits": 576, "outer_partitions": 24, "inner_partitions": 72,
        "refitted_reference_predictions_reproduced": reproduced, "same_labelled_rows": len(data), "excluded_rows": 0,
        "training_only_preprocessing_checked": True, "no_outer_date_in_inner_training_or_selection": True,
        "protected_files_unchanged": len(protected), "models_deployed": False}
    if fits != 768:
        raise ValueError("Expected exactly 192 outer and 576 inner fits.")
    (DESTINATION / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    manifest = {"status": "complete_exploratory_comparison", "models_deployed": False,
        "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(tables["comparison"][["scenario", "candidate", "balanced_accuracy", "empty_recall", "false_empty_fraction_when_occupied"]].round(5).to_string(index=False), flush=True)
    print(f"Saved {DESTINATION.relative_to(ROOT)}; previous occupancy and all door results preserved.", flush=True)


if __name__ == "__main__":
    main()
