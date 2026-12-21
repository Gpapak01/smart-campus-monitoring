import argparse
import html
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from diagnose_door_candidate_overlap import METADATA, OUTCOMES, outcome_runs, pair_predictions, summarize_pair
from diagnose_door_candidate_overlap import verify_unchanged
from prepare_experiment_labels import ROOT, checksum


SOURCE = ROOT / "models/door_background_models_v1"
PREVIOUS = ROOT / "reports/door_candidate_overlap_v1"
DESTINATION = ROOT / "reports/door_full_overlap_v1"
PRIMARY = {
    "A": "logistic_regression__gas__raw",
    "B": "logistic_regression__gas_particles__raw",
    "C": "frozen_equal_blend",
    "D": "logistic_regression__gas__background",
    "E": "gradient_boosting__gas_particles__background",
}
PRIMARY_NAMES = {"A": "Old logistic gas", "B": "Old logistic gas + particles",
                 "C": "Old fixed ensemble", "D": "Logistic gas + background",
                 "E": "Boosting gas + particles + background"}
DEVELOPMENT = "development_outer_CV_already_inspected"
BENCHMARK = "original_four_benchmark_days_already_inspected"


def build_catalogue(protocol):
    names = [*PRIMARY.values(), *sorted(set(protocol["candidates"]) - set(PRIMARY.values()))]
    if len(protocol["candidates"]) != 16 or len(names) != len(set(names)) or len(names) != 17:
        raise ValueError("Expected sixteen fixed configurations plus the old ensemble, without duplicate aliases.")
    catalogue = {}
    for number, name in enumerate(names):
        code = chr(ord("A") + number)
        if name == "frozen_equal_blend":
            spec = {"family": "fixed_blend_of_two_logistic_models", "group": "gas_and_gas_particles", "background": False}
        else:
            spec = dict(protocol["candidates"][name])
        label = PRIMARY_NAMES.get(code, f"{spec['family']}: {spec['group']}, {'background' if spec['background'] else 'no background'}")
        catalogue[code] = {"candidate": name, "label": label, "tier": "primary" if code in PRIMARY else "secondary",
                           "family": spec["family"], "sensor_group": spec["group"], "background": spec["background"]}
    if {code: spec["candidate"] for code, spec in catalogue.items() if code in PRIMARY} != PRIMARY:
        raise ValueError("Primary A-E definitions changed.")
    return catalogue


def fixed_pairs(catalogue):
    return list(itertools.combinations(catalogue, 2))


def align_predictions(predictions, catalogue, expected_rows):
    selected = predictions[predictions.candidate.isin([spec["candidate"] for spec in catalogue.values()])].copy()
    if selected.duplicated(["candidate", "timestamp_utc"]).any():
        raise ValueError("Duplicate model/timestamp rows.")
    wide = None
    for code, spec in catalogue.items():
        rows = selected[selected.candidate.eq(spec["candidate"])].copy()
        if len(rows) != expected_rows or rows.score_kind.nunique() != 1:
            raise ValueError(f"Missing rows or inconsistent score kinds: {code}")
        if not rows.prediction.isin([0, 1]).all() or not rows.door_label.isin([0, 1]).all() or not np.isfinite(rows.score).all():
            raise ValueError("Known binary labels/predictions and finite original scores are required.")
        if spec["family"] == "rbf_svm":
            if not rows.score_kind.eq("svm_decision_margin_not_probability").all():
                raise ValueError("SVM margins must not be reinterpreted as probabilities.")
            nonzero = rows.score.ne(0)
            np.testing.assert_array_equal(rows.loc[nonzero, "prediction"], rows.loc[nonzero, "score"].gt(0).astype(int))
        else:
            if not rows.score_kind.eq("uncalibrated_open_probability").all() or not rows.score.between(0, 1).all():
                raise ValueError("Expected unchanged probability-type scores for non-SVM candidates.")
            np.testing.assert_array_equal(rows.prediction, rows.score.gt(0.5).astype(int))
        if wide is None:
            wide = rows[METADATA].copy()
        matched = wide.merge(rows, on="timestamp_utc", suffixes=("", "_source"), validate="one_to_one")
        if len(matched) != expected_rows:
            raise ValueError("Models do not cover the same timestamps.")
        for column in METADATA[1:]:
            np.testing.assert_array_equal(matched[column], matched[f"{column}_source"])
        indexed = rows.set_index("timestamp_utc")
        for column in ["prediction", "score", "score_kind"]:
            wide[f"{code}_{column}"] = wide.timestamp_utc.map(indexed[column])
    return wide.sort_values("timestamp_utc").reset_index(drop=True)


def verify_old_aliases(predictions):
    for old, current in [("frozen_gas", PRIMARY["A"]), ("frozen_gas_particles", PRIMARY["B"])]:
        first = predictions[predictions.candidate.eq(old)]
        second = predictions[predictions.candidate.eq(current)]
        paired = first.merge(second, on="timestamp_utc", suffixes=("_old", "_current"), validate="one_to_one")
        if len(paired) != len(first) or len(paired) != len(second) or first.empty:
            raise ValueError("Frozen aliases do not match the corresponding current configurations.")
        for column in [*METADATA[1:], "prediction"]:
            np.testing.assert_array_equal(paired[f"{column}_old"], paired[f"{column}_current"])
        np.testing.assert_allclose(paired.score_old, paired.score_current, rtol=0, atol=1e-10)


def performance(rows, prediction_column):
    recalls = []
    result = {"rows": len(rows), "accuracy": rows[prediction_column].eq(rows.door_label).mean()}
    for label, name in [(0, "closed"), (1, "open")]:
        selected = rows[rows.door_label.eq(label)]
        recall = selected[prediction_column].eq(label).mean() if len(selected) else np.nan
        result[f"{name}_recall"] = recall
        recalls.append(recall)
    result["balanced_accuracy"] = float(np.mean(recalls))
    return result


def pair_summary(rows):
    result = summarize_pair(rows)
    for which in ["first", "second"]:
        result.update({f"{which}_{name}": value for name, value in performance(rows, f"{which}_prediction").items() if name not in {"rows", "accuracy"}})
    return result


def identity(first, second, catalogue):
    return {"pair": f"{first}__vs__{second}", "first": first, "second": second,
            "first_label": catalogue[first]["label"], "second_label": catalogue[second]["label"],
            "tier": "primary" if first in PRIMARY and second in PRIMARY else "secondary"}


def action_tables(actions, catalogue, pairs):
    details, summaries = [], []
    context = ["event_id", "day", "anchor_utc", "new_state", "cohort"]
    for first, second in pairs:
        left = actions[actions.candidate.eq(catalogue[first]["candidate"])].copy()
        right = actions[actions.candidate.eq(catalogue[second]["candidate"])].copy()
        paired = left.merge(right, on=context, suffixes=("_first", "_second"), validate="one_to_one")
        if left.empty or len(paired) != len(left) or len(paired) != len(right):
            raise ValueError("Action identifiers/context must match for every fixed candidate.")
        selected = paired[[*context, "status_first", "status_second", "confirmation_seconds_first", "confirmation_seconds_second"]].copy()
        for key, value in identity(first, second, catalogue).items():
            selected[key] = value
        for minutes in [2, 5, 15]:
            first_confirmed = paired[f"confirmed_{minutes}min_first"]
            second_confirmed = paired[f"confirmed_{minutes}min_second"]
            if first_confirmed.dtype != bool or second_confirmed.dtype != bool:
                raise ValueError("Action flags must be actual Booleans.")
            selected[f"outcome_{minutes}min"] = np.select(
                [first_confirmed & second_confirmed, first_confirmed & ~second_confirmed, ~first_confirmed & second_confirmed],
                ["both_confirmed", "first_only_confirmed", "second_only_confirmed"], default="neither_confirmed")
        details.append(selected)
        for cohort, subset in selected.groupby("cohort"):
            for minutes in [2, 5, 15]:
                counts = subset[f"outcome_{minutes}min"].value_counts()
                summaries.append({**identity(first, second, catalogue), "cohort": cohort, "horizon_minutes": minutes,
                                  "actions": len(subset), **{name: int(counts.get(name, 0)) for name in
                                  ["both_confirmed", "first_only_confirmed", "second_only_confirmed", "neither_confirmed"]}})
    return pd.concat(details, ignore_index=True), pd.DataFrame(summaries)


def load_frozen():
    parent = json.loads((SOURCE / "protocol.json").read_text())
    protected = dict(parent["protected_sha256"])
    for directory in [SOURCE, PREVIOUS]:
        manifest = json.loads((directory / "manifest.json").read_text())
        for name, digest in manifest["outputs"].items():
            if checksum(directory / name) != digest:
                raise ValueError(f"Frozen output hash mismatch: {directory.name}/{name}")
        protected.update({str(path.relative_to(ROOT)): checksum(path) for path in directory.iterdir() if path.is_file()})
    for name in ["diagnose_door_candidate_overlap.py", "test_door_candidate_overlap.py", Path(__file__).name, "test_door_full_overlap.py"]:
        protected[name] = checksum(ROOT / name)
    verify_unchanged(protected)
    predictions = pd.read_csv(SOURCE / "predictions.csv.gz", low_memory=False)
    predictions.timestamp_utc = pd.to_datetime(predictions.timestamp_utc, format="mixed", utc=True)
    verify_old_aliases(predictions)
    catalogue = build_catalogue(parent)
    wide = align_predictions(predictions, catalogue, parent["matched_known_rows"])
    if len(wide) != 7148 or set(wide.day) != set(parent["development_days"] + parent["benchmark_days"]):
        raise ValueError("Frozen labelled cohort changed.")
    if len(wide[wide.cohort.eq(DEVELOPMENT)]) != 5416 or len(wide[wide.cohort.eq(BENCHMARK)]) != 1732:
        raise ValueError("Frozen development/benchmark split changed.")
    return wide, pd.read_csv(SOURCE / "action_details.csv"), catalogue, parent, protected


def build_tables(wide, actions, catalogue):
    pooled, days, states, runs, individual, shared = [], [], [], [], [], []
    pairs = fixed_pairs(catalogue)
    for number, (first, second) in enumerate(pairs):
        paired = pair_predictions(wide, first, second)
        metadata = identity(first, second, catalogue)
        runs.extend({**row, "tier": metadata["tier"]} for row in outcome_runs(paired))
        for cohort, subset in paired.groupby("cohort"):
            for scope, selected in [("all_known", subset), ("occupied_known", subset[subset.occupancy_count.gt(0)])]:
                pooled.append({**metadata, "cohort": cohort, "scope": scope, **pair_summary(selected)})
            for day, selected in subset.groupby("day"):
                days.append({**metadata, "cohort": cohort, "day": day, **pair_summary(selected)})
            for label, selected in subset.groupby("door_label"):
                states.append({**metadata, "cohort": cohort, "door_state": "open" if label == 1 else "closed", **pair_summary(selected)})
        if (number + 1) % 20 == 0:
            print(f"Summarized {number + 1}/{len(pairs)} fixed pairs; no fitting or score combination.", flush=True)
    for cohort, subset in wide.groupby("cohort"):
        for code, spec in catalogue.items():
            individual.append({"code": code, **spec, "cohort": cohort, **performance(subset, f"{code}_prediction")})
        for group, codes in [("primary_five", list(PRIMARY)), ("all_seventeen", list(catalogue))]:
            wrong = pd.DataFrame({code: subset[f"{code}_prediction"].ne(subset.door_label) for code in codes}).all(axis=1)
            shared.append({"group": group, "cohort": cohort, "rows": len(subset), "all_wrong": int(wrong.sum()),
                           "all_wrong_fraction": float(wrong.mean()),
                           "all_wrong_true_open": int((wrong & subset.door_label.eq(1)).sum()),
                           "all_wrong_true_closed": int((wrong & subset.door_label.eq(0)).sum())})
    daily = pd.DataFrame(days)
    consistency = []
    for (pair, cohort), subset in daily.groupby(["pair", "cohort"]):
        first = subset.iloc[0]
        differences = subset.second_balanced_accuracy - subset.first_balanced_accuracy
        first_total, second_total = int(subset.first_only_correct.sum()), int(subset.second_only_correct.sum())
        consistency.append({**identity(first["first"], first["second"], catalogue), "cohort": cohort,
                            "total_days": len(subset), "two_state_days": int(differences.notna().sum()),
                            "first_mean_day_balanced_accuracy": subset.first_balanced_accuracy.mean(),
                            "second_mean_day_balanced_accuracy": subset.second_balanced_accuracy.mean(),
                            "second_better_balanced_days": int(differences.gt(1e-12).sum()),
                            "second_worse_balanced_days": int(differences.lt(-1e-12).sum()),
                            "second_tied_balanced_days": int(differences.abs().le(1e-12).sum()),
                            "max_day_share_first_unique_correct": float(subset.first_only_correct.max() / first_total) if first_total else np.nan,
                            "max_day_share_second_unique_correct": float(subset.second_only_correct.max() / second_total) if second_total else np.nan})
    action_details, action_summary = action_tables(actions, catalogue, pairs)
    return {"overlap_summary": pd.DataFrame(pooled), "overlap_by_day": daily, "overlap_by_state": pd.DataFrame(states),
            "outcome_runs": pd.DataFrame(runs), "day_consistency": pd.DataFrame(consistency),
            "individual_models": pd.DataFrame(individual), "shared_failures": pd.DataFrame(shared),
            "paired_action_details": action_details, "paired_action_summary": action_summary}


def compare_to_old_blend(tables, wide, catalogue):
    output = []
    consistency = tables["day_consistency"]
    actions = tables["paired_action_summary"]
    for code, spec in catalogue.items():
        if code == "C":
            continue
        paired = pair_predictions(wide, "C", code)
        for cohort, subset in paired.groupby("cohort"):
            summary = pair_summary(subset)
            canonical_first, canonical_second = sorted(["C", code])
            pair = f"{canonical_first}__vs__{canonical_second}"
            daily = consistency[consistency.pair.eq(pair) & consistency.cohort.eq(cohort)].iloc[0]
            action_rows = actions[actions.pair.eq(pair) & actions.cohort.eq(cohort)]
            for label, state in [(0, "closed"), (1, "open")]:
                selected = subset[subset.door_label.eq(label)]
                summary[f"candidate_only_correct_when_{state}"] = int(selected.outcome.eq("second_only_correct").sum())
                summary[f"old_blend_only_correct_when_{state}"] = int(selected.outcome.eq("first_only_correct").sum())
            own_performance = performance(subset, "second_prediction")
            result = {"code": code, **spec, "cohort": cohort, **own_performance,
                      "corrects_old_blend_errors": summary["second_only_correct"],
                      "spoils_old_blend_correct": summary["first_only_correct"],
                      "net_correct_vs_old_blend": summary["net_correct_second_minus_first"],
                      "both_wrong": summary["both_wrong"],
                      **{key: value for key, value in summary.items() if key.endswith("_when_open") or key.endswith("_when_closed")},
                      "candidate_mean_day_balanced_accuracy": daily.second_mean_day_balanced_accuracy if canonical_second == code else daily.first_mean_day_balanced_accuracy}
            for minutes in [2, 5, 15]:
                record = action_rows[action_rows.horizon_minutes.eq(minutes)].iloc[0]
                which = "second" if canonical_second == code else "first"
                result[f"uniquely_confirmed_vs_old_blend_{minutes}min"] = int(record[f"{which}_only_confirmed"])
            output.append(result)
    return pd.DataFrame(output)


def verify_previous(tables):
    code_map = {"old_blend": "C", "gas_background": "D", "boosting_background": "E"}
    previous = pd.read_csv(PREVIOUS / "overlap_summary.csv")
    for row in previous.to_dict("records"):
        first, second = code_map[row["first"]], code_map[row["second"]]
        pair = f"{first}__vs__{second}"
        current = tables["overlap_summary"]
        matched = current[current.pair.eq(pair) & current.cohort.eq(row["cohort"]) & current.scope.eq(row["scope"])].iloc[0]
        for name in ["rows", *OUTCOMES, "first_accuracy", "second_accuracy", "agreement_coverage", "accuracy_when_models_agree"]:
            np.testing.assert_allclose(matched[name], row[name], rtol=0, atol=1e-14, equal_nan=True)


def write_report(tables, catalogue, destination):
    primary = tables["overlap_summary"].query("scope == 'all_known' and tier == 'primary'")
    development = tables["overlap_summary"].query("scope == 'all_known' and cohort == @DEVELOPMENT")
    matrix = pd.DataFrame(np.nan, index=list(catalogue), columns=list(catalogue))
    for row in development.itertuples():
        matrix.loc[row.first, row.second] = matrix.loc[row.second, row.first] = row.both_wrong_fraction
    models = tables["individual_models"]
    for row in models[models.cohort.eq(DEVELOPMENT)].itertuples():
        matrix.loc[row.code, row.code] = 1 - row.accuracy
    matrix.to_csv(destination / "shared_error_matrix_development.csv", index_label="code")
    figure, axis = plt.subplots(figsize=(11, 9))
    heatmap = axis.imshow(matrix.to_numpy() * 100, vmin=0, vmax=40, cmap="YlOrRd")
    axis.set_xticks(range(len(catalogue)), catalogue)
    axis.set_yticks(range(len(catalogue)), catalogue)
    for row in range(len(catalogue)):
        for column in range(len(catalogue)):
            value = matrix.iloc[row, column] * 100
            axis.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=7, color="white" if value >= 26 else "black")
    axis.add_patch(Rectangle((-0.5, -0.5), 5, 5, fill=False, edgecolor="#2563eb", linewidth=2))
    axis.set_title("Shared wrong predictions (% of development readings)\nA-E: primary candidates; diagonal: each model's own error rate")
    figure.colorbar(heatmap, ax=axis, label="Both wrong (%); lower alone does NOT prove a better blend")
    figure.tight_layout()
    figure.savefig(destination / "shared_error_matrix.png", dpi=140)
    plt.close(figure)
    columns = ["pair", "first_label", "second_label", "rows", *OUTCOMES, "first_balanced_accuracy", "second_balanced_accuracy",
               "agreement_coverage", "accuracy_when_models_agree", "either_correct_oracle_ceiling_NOT_a_model"]
    document = ["<!doctype html><html><head><meta charset='utf-8'><title>Full door error-overlap overview</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:5px}.scroll{overflow:auto}img{max-width:100%}</style></head><body>",
                "<h1>Primary five plus all17existing door prediction streams</h1>",
                "<p>Ten primary pairs and126secondary pairs. Same7,148known-state timestamps:5,416development/1,732already inspected benchmark. No new training, blending, voting, gating, calibration or threshold search. SVM margins are preserved, not mixed with probability scores. Fractions in tables; multiply by100for percentages.</p>",
                "<p><b>No new achieved accuracy:</b> the either-correct oracle uses true labels retrospectively and is NOT a working predictor. Lower shared error alone does not select a better ensemble: it can accompany an inaccurate model or many new false states. Compare individual reliability, both states, dates, timing and correction costs.136pairs increase exploratory selection uncertainty; the old benchmark is not fresh validation.</p>",
                "<h2>Codes and individual model performance</h2><div class='scroll'>", models.round(4).to_html(index=False), "</div>",
                "<img src='shared_error_matrix.png' alt='Development shared error counts as percentages; primary five outlined'>"]
    sections = [("Primary five: development", primary[primary.cohort.eq(DEVELOPMENT)][columns]),
                ("All candidates versus the old ensemble: development, stable code order", tables["versus_old_blend"].query("cohort == @DEVELOPMENT")),
                ("Primary five: development action complementarity, not combined detections", tables["paired_action_summary"].query("cohort == @DEVELOPMENT and tier == 'primary'")),
                ("Primary five: per-date consistency", tables["day_consistency"].query("cohort == @DEVELOPMENT and tier == 'primary'")),
                ("All136pairs: development, not ranked by oracle", development[columns]),
                ("All136pairs: development state breakdown", tables["overlap_by_state"].query("cohort == @DEVELOPMENT")),
                ("All136pairs: development action complementarity", tables["paired_action_summary"].query("cohort == @DEVELOPMENT")),
                ("Old benchmark primary comparisons: descriptive only", primary[primary.cohort.eq(BENCHMARK)][columns]),
                ("Shared failures across five/all17, not a vote", tables["shared_failures"]),
                ("Longest primary-pair shared wrong-state runs", tables["outcome_runs"].query("tier == 'primary' and cohort == @DEVELOPMENT and outcome == 'both_wrong' and at_least_three_readings").sort_values("span_seconds_first_to_last", ascending=False).head(20))]
    for title, table in sections:
        document.extend([f"<h2>{html.escape(title)}</h2><div class='scroll'>", table.round(4).to_html(index=False), "</div>"])
    document.append("<p>Complete day/state/run/action data and original17-stream scores are saved alongside this report. Sampled spans and agreement are not verified continuous physical event duration or confidence. Older clock/sensor-search models outside the agreed16-configuration matrix are not silently added.</p></body></html>")
    (destination / "index.html").write_text("\n".join(document), encoding="utf-8")


def ensure_new_destination(destination):
    if destination.exists():
        raise FileExistsError(f"Preserving existing report: {destination}")


def main():
    parser = argparse.ArgumentParser(description="Full fixed17-stream error-overlap diagnostic; no fitting or new ensemble.")
    parser.add_argument("--check-only", action="store_true", help="Validate frozen inputs/catalogue without generating the full report or writing files.")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    wide, actions, catalogue, parent, protected = load_frozen()
    pairs = fixed_pairs(catalogue)
    if len(pairs) != 136 or sum(first in PRIMARY and second in PRIMARY for first, second in pairs) != 10:
        raise ValueError("Fixed comparison scope changed.")
    print("Frozen inputs validated:17streams,10primary/126secondary pairs,7148matched timestamps; aliases deduplicated.", flush=True)
    if arguments.check_only:
        verify_unchanged(protected)
        print("Check only: no fitting, score combination or file writes.", flush=True)
        return
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "ongoing_door_state",
                "purpose": "Approved primary-five diagnostic plus complete secondary coverage of the fixed16configurations and old ensemble",
                "catalogue": catalogue, "pairs": pairs, "primary_pairs": 10, "secondary_pairs": 126,
                "known_rows": len(wide), "development_rows": 5416, "benchmark_rows": 1732,
                "development_days": parent["development_days"], "benchmark_days": parent["benchmark_days"],
                "deduplication": "A/Brepresent frozen gas/particle aliases exactly; nested-selected stream and always-closed control are not extra base models",
                "scope_limit": "Only agreed16configurations plus old blend. No historical sensor/clock variant expansion or new probability calibration.",
                "no_training": True, "no_new_ensemble": True,
                "limitation": "All dates already inspected.136pairs amplify exploratory selection uncertainty. Label-dependent oracle fractions and conditional agreement accuracy are not new model performance; benchmark cannot select a winner.",
                "source_hashes": protected, "script_sha256": checksum(Path(__file__))}
    DESTINATION.mkdir()
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    tables = build_tables(wide, actions, catalogue)
    tables["versus_old_blend"] = compare_to_old_blend(tables, wide, catalogue)
    verify_previous(tables)
    wide.to_csv(DESTINATION / "wide_predictions.csv.gz", index=False)
    for name, frame in tables.items():
        extension = ".csv.gz" if name == "outcome_runs" else ".csv"
        frame.to_csv(DESTINATION / f"{name}{extension}", index=False)
    write_report(tables, catalogue, DESTINATION)
    verify_unchanged(protected)
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_files_unchanged": True,
                "previous_three_pair_counts_reproduced": True, "no_training": True, "no_new_ensemble": True,
                "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    profile = tables["versus_old_blend"].query("cohort == @DEVELOPMENT")
    print(profile[["code", "candidate", "accuracy", "balanced_accuracy", "corrects_old_blend_errors", "spoils_old_blend_correct", "uniquely_confirmed_vs_old_blend_5min"]].round(4).to_string(index=False), flush=True)
    print("Full diagnostic complete; no new model/ensemble. Report:", DESTINATION / "index.html", flush=True)


if __name__ == "__main__":
    main()
