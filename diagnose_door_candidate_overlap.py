import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_experiment_labels import LOCAL_ZONE, ROOT, checksum


SOURCE = ROOT / "models/door_background_models_v1"
DESTINATION = ROOT / "reports/door_candidate_overlap_v1"
CANDIDATES = {
    "old_blend": "frozen_equal_blend",
    "gas_background": "logistic_regression__gas__background",
    "boosting_background": "gradient_boosting__gas_particles__background",
}
PAIRS = [("old_blend", "gas_background"), ("old_blend", "boosting_background"),
         ("gas_background", "boosting_background")]
OUTCOMES = ["both_correct", "first_only_correct", "second_only_correct", "both_wrong"]
METADATA = ["timestamp_utc", "day", "cohort", "fold", "door_label", "occupancy_count"]


def divide(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


def pair_predictions(rows, first, second):
    result = rows[METADATA].copy()
    result["first_prediction"] = rows[f"{first}_prediction"]
    result["second_prediction"] = rows[f"{second}_prediction"]
    result["first_score"] = rows[f"{first}_score"]
    result["second_score"] = rows[f"{second}_score"]
    first_correct = result.first_prediction.eq(result.door_label)
    second_correct = result.second_prediction.eq(result.door_label)
    result["outcome"] = np.select(
        [first_correct & second_correct, first_correct & ~second_correct, ~first_correct & second_correct],
        OUTCOMES[:3], default="both_wrong")
    result["models_agree"] = result.first_prediction.eq(result.second_prediction)
    if not result.models_agree.equals(result.outcome.isin(["both_correct", "both_wrong"])):
        raise ValueError("Binary outcome/label consistency failed.")
    return result.assign(pair=f"{first}__vs__{second}", first=first, second=second)


def summarize_pair(rows):
    counts = rows.outcome.value_counts().reindex(OUTCOMES, fill_value=0)
    total = len(rows)
    agreed = rows.models_agree
    correct_first = int(counts.both_correct + counts.first_only_correct)
    correct_second = int(counts.both_correct + counts.second_only_correct)
    disagreements = int((~agreed).sum())
    output = {"rows": total, **{name: int(counts[name]) for name in OUTCOMES},
              **{f"{name}_fraction": divide(int(counts[name]), total) for name in OUTCOMES},
              "first_accuracy": divide(correct_first, total), "second_accuracy": divide(correct_second, total),
              "net_correct_second_minus_first": int(correct_second - correct_first),
              "agreement_coverage": divide(int(agreed.sum()), total),
              "accuracy_when_models_agree": divide(int(counts.both_correct), int(agreed.sum())),
              "disagreement_rows": disagreements,
              "second_correct_fraction_on_disagreements": divide(int(counts.second_only_correct), disagreements),
              "second_rescues_fraction_of_first_errors": divide(int(counts.second_only_correct), int(counts.second_only_correct + counts.both_wrong)),
              "first_rescues_fraction_of_second_errors": divide(int(counts.first_only_correct), int(counts.first_only_correct + counts.both_wrong)),
              "either_correct_oracle_ceiling_NOT_a_model": divide(total - int(counts.both_wrong), total)}
    for label, name in [(0, "closed"), (1, "open")]:
        truth = rows.door_label.eq(label)
        agreed_truth = truth & agreed
        predicted = agreed & rows.first_prediction.eq(label)
        output[f"{name}_rows"] = int(truth.sum())
        output[f"agreement_coverage_when_true_{name}"] = divide(int(agreed_truth.sum()), int(truth.sum()))
        output[f"accuracy_when_agree_and_true_{name}"] = divide(int((agreed_truth & rows.first_prediction.eq(label)).sum()), int(agreed_truth.sum()))
        output[f"agreed_{name}_prediction_precision"] = divide(int((predicted & truth).sum()), int(predicted.sum()))
    if sum(output[name] for name in OUTCOMES) != total:
        raise ValueError("Outcome counts do not cover the paired rows.")
    return output


def outcome_runs(rows):
    frame = rows.sort_values("timestamp_utc").copy()
    breaks = frame.day.ne(frame.day.shift()) | frame.cohort.ne(frame.cohort.shift())
    breaks |= frame.door_label.ne(frame.door_label.shift()) | frame.outcome.ne(frame.outcome.shift())
    breaks |= frame.timestamp_utc.diff().dt.total_seconds().gt(45)
    output = []
    for _, segment in frame.groupby(breaks.cumsum(), sort=False):
        first = segment.iloc[0]
        start, end = segment.timestamp_utc.iloc[0], segment.timestamp_utc.iloc[-1]
        output.append({"pair": first.pair, "first": first["first"], "second": first["second"], "cohort": first.cohort,
                       "day": first.day, "door_state": "open" if first.door_label == 1 else "closed", "outcome": first.outcome,
                       "start_utc": start.isoformat(), "end_utc": end.isoformat(),
                       "start_cyprus_local": start.tz_convert(LOCAL_ZONE).isoformat(),
                       "end_cyprus_local": end.tz_convert(LOCAL_ZONE).isoformat(),
                       "readings": len(segment), "span_seconds_first_to_last": (end - start).total_seconds(),
                       "at_least_three_readings": len(segment) >= 3})
    return output


def summarize_three(rows):
    correct = pd.DataFrame({name: rows[f"{name}_prediction"].eq(rows.door_label) for name in CANDIDATES})
    number_correct = correct.sum(axis=1)
    return {"rows": len(rows), "all_three_correct": int(number_correct.eq(3).sum()),
            "all_three_wrong": int(number_correct.eq(0).sum()),
            "all_three_wrong_fraction": divide(int(number_correct.eq(0).sum()), len(rows)),
            "at_least_one_correct_oracle_ceiling_NOT_a_model": divide(int(number_correct.gt(0).sum()), len(rows))}


def action_comparison(actions):
    details, summaries = [], []
    context = ["event_id", "day", "anchor_utc", "new_state", "cohort"]
    for first, second in PAIRS:
        left = actions[actions.candidate.eq(CANDIDATES[first])].copy()
        right = actions[actions.candidate.eq(CANDIDATES[second])].copy()
        merged = left.merge(right, on=context, suffixes=("_first", "_second"), validate="one_to_one")
        if len(merged) != len(left) or len(merged) != len(right):
            raise ValueError("Action identifiers/context do not match across models.")
        selected = merged[[*context, "status_first", "status_second", "confirmation_seconds_first", "confirmation_seconds_second"]].copy()
        selected["pair"], selected["first"], selected["second"] = f"{first}__vs__{second}", first, second
        for minutes in [2, 5, 15]:
            first_confirmed = merged[f"confirmed_{minutes}min_first"]
            second_confirmed = merged[f"confirmed_{minutes}min_second"]
            if first_confirmed.dtype != bool or second_confirmed.dtype != bool:
                raise ValueError("Confirmation fields must be Boolean, not truthy strings.")
            selected[f"outcome_{minutes}min"] = np.select(
                [first_confirmed & second_confirmed, first_confirmed & ~second_confirmed, ~first_confirmed & second_confirmed],
                ["both_confirmed", "first_only_confirmed", "second_only_confirmed"], default="neither_confirmed")
        details.append(selected)
        for cohort, subset in selected.groupby("cohort"):
            for minutes in [2, 5, 15]:
                counts = subset[f"outcome_{minutes}min"].value_counts()
                summaries.append({"pair": f"{first}__vs__{second}", "first": first, "second": second, "cohort": cohort,
                                  "horizon_minutes": minutes, "actions": len(subset),
                                  **{name: int(counts.get(name, 0)) for name in ["both_confirmed", "first_only_confirmed", "second_only_confirmed", "neither_confirmed"]}})
    return pd.concat(details, ignore_index=True), pd.DataFrame(summaries)


def load_frozen():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    protocol = json.loads((SOURCE / "protocol.json").read_text())
    if not manifest.get("completed") or not manifest.get("post_run_validation_passed"):
        raise ValueError("Source run must be completed and independently verified.")
    for name, digest in manifest["outputs"].items():
        if checksum(SOURCE / name) != digest:
            raise ValueError(f"Source output hash mismatch: {name}")
    protected = dict(protocol["protected_sha256"])
    protected.update({str(path.relative_to(ROOT)): checksum(path) for path in SOURCE.iterdir() if path.is_file()})
    verify_unchanged(protected)
    predictions = pd.read_csv(SOURCE / "predictions.csv.gz", low_memory=False)
    predictions["timestamp_utc"] = pd.to_datetime(predictions.timestamp_utc, format="mixed", utc=True)
    predictions = predictions[predictions.candidate.isin(CANDIDATES.values())].copy()
    if predictions.duplicated(["candidate", "timestamp_utc"]).any():
        raise ValueError("Duplicate model/timestamp predictions.")
    paired = None
    for alias, candidate in CANDIDATES.items():
        selected = predictions[predictions.candidate.eq(candidate)].copy()
        if len(selected) != protocol["matched_known_rows"] or not selected.score_kind.eq("uncalibrated_open_probability").all():
            raise ValueError(f"Wrong row count or score kind for {candidate}.")
        if paired is None:
            paired = selected[METADATA].copy()
        matched = paired.merge(selected, on="timestamp_utc", suffixes=("", "_source"), validate="one_to_one")
        if len(matched) != len(paired) or len(matched) != len(selected):
            raise ValueError("Models do not cover the same timestamps.")
        for column in METADATA[1:]:
            np.testing.assert_array_equal(matched[column], matched[f"{column}_source"])
        selected = selected.set_index("timestamp_utc")
        for column in ["prediction", "score"]:
            paired[f"{alias}_{column}"] = paired.timestamp_utc.map(selected[column])
    paired = paired.sort_values("timestamp_utc").reset_index(drop=True)
    prediction_columns = [f"{alias}_prediction" for alias in CANDIDATES]
    if not paired[["door_label", *prediction_columns]].isin([0, 1]).all().all():
        raise ValueError("Known binary labels and predictions are required.")
    if len(paired) != 7148 or set(paired.day) != set(protocol["development_days"] + protocol["benchmark_days"]):
        raise ValueError("The frozen cohort changed.")
    for column in prediction_columns:
        if not paired[column].eq(paired[column.replace("_prediction", "_score")].gt(0.5).astype(int)).all():
            raise ValueError("Saved decisions do not match their fixed score boundary.")
    actions = pd.read_csv(SOURCE / "action_details.csv")
    return paired, actions, protocol, protected


def verify_unchanged(protected):
    for name, digest in protected.items():
        if not (ROOT / name).is_file() or checksum(ROOT / name) != digest:
            raise ValueError(f"Protected source changed: {name}")


def build_tables(rows, actions):
    summaries, days, states, runs, paired_rows, triads, patterns = [], [], [], [], [], [], []
    for first, second in PAIRS:
        paired = pair_predictions(rows, first, second)
        paired_rows.append(paired)
        runs.extend(outcome_runs(paired))
        identity = {"pair": f"{first}__vs__{second}", "first": first, "second": second}
        for cohort, subset in paired.groupby("cohort"):
            for scope, selected in [("all_known", subset), ("occupied_known", subset[subset.occupancy_count.gt(0)])]:
                summaries.append({**identity, "cohort": cohort, "scope": scope, **summarize_pair(selected)})
            for day, selected in subset.groupby("day"):
                days.append({**identity, "cohort": cohort, "day": day, **summarize_pair(selected)})
            for label, selected in subset.groupby("door_label"):
                states.append({**identity, "cohort": cohort, "door_state": "open" if label == 1 else "closed", **summarize_pair(selected)})
    for cohort, subset in rows.groupby("cohort"):
        triads.append({"cohort": cohort, "scope": "all_known", **summarize_three(subset)})
        for day, selected in subset.groupby("day"):
            triads.append({"cohort": cohort, "scope": f"day:{day}", **summarize_three(selected)})
        correctness = pd.DataFrame({f"{name}_correct": subset[f"{name}_prediction"].eq(subset.door_label) for name in CANDIDATES})
        counts = correctness.value_counts().reset_index(name="rows")
        patterns.extend(counts.assign(cohort=cohort).to_dict("records"))
    action_details, action_summary = action_comparison(actions)
    return {"overlap_summary": pd.DataFrame(summaries), "overlap_by_day": pd.DataFrame(days),
            "overlap_by_state": pd.DataFrame(states), "outcome_runs": pd.DataFrame(runs),
            "three_model_summary": pd.DataFrame(triads), "three_model_correctness_patterns": pd.DataFrame(patterns),
            "paired_predictions": pd.concat(paired_rows, ignore_index=True),
            "paired_action_details": action_details, "paired_action_summary": action_summary}


def write_report(tables, destination):
    primary = tables["overlap_summary"].query("scope == 'all_known'")
    columns = ["pair", "rows", *OUTCOMES, "first_accuracy", "second_accuracy", "agreement_coverage",
               "accuracy_when_models_agree", "either_correct_oracle_ceiling_NOT_a_model"]
    document = ["<!doctype html><html><head><meta charset='utf-8'><title>Door candidate error overlap</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:5px}.scroll{overflow:auto}</style></head><body>",
                "<h1>Do the new door candidates cover each other's mistakes?</h1>",
                "<p>Board0036 only. Three predeclared candidate pairs from saved excluded-day predictions. No training, threshold changes, probability averaging, majority vote, switching rule or new ensemble. Fractions in tables; multiply by100for percentages.</p>",
                "<p>old_blend = frozen50/50gas/particle logistic blend; gas_background = logistic gas plus forecast errors; boosting_background = boosted gas/particles plus forecast errors. All three cover the SAME7,148known-state timestamps. Development is primary; four already inspected benchmark dates are descriptive.</p>",
                "<p><b>Oracle ceilings are NOT achieved model accuracy.</b> They use the true answer to choose a correct model retrospectively. Agreement accuracy excludes disagreements and must be read with coverage and open/closed breakdowns. Agreement is not calibrated confidence; all models can agree and be wrong.</p>"]
    sections = [("Paired outcomes", primary[columns]),
                ("By true state: agreement coverage and remaining errors", tables["overlap_by_state"]),
                ("Event timing: whether each EXISTING model confirmed, not a combined detector", tables["paired_action_summary"]),
                ("Three-way shared failures; not a new ensemble", tables["three_model_summary"]),
                ("By date", tables["overlap_by_day"]),
                ("Longest shared wrong-state runs, at least three readings", tables["outcome_runs"].query("outcome == 'both_wrong' and at_least_three_readings").sort_values("span_seconds_first_to_last", ascending=False).head(30))]
    for title, table in sections:
        document.extend([f"<h2>{html.escape(title)}</h2><div class='scroll'>", table.round(4).to_html(index=False), "</div>"])
    document.append("<p>Run durations span first-to-last archived samples, not verified event duration or observed continuous room use. These results explain possibilities/limits on reused dates; they do not prove a future blend will improve or make an operational door/security system.</p></body></html>")
    (destination / "index.html").write_text("\n".join(document), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Paired diagnostic for three frozen door candidates; never trains or combines models.")
    parser.add_argument("--check-only", action="store_true", help="Validate and print the saved-prediction diagnostic without writing outputs.")
    arguments = parser.parse_args()
    if not arguments.check_only and DESTINATION.exists():
        raise FileExistsError(f"Preserving existing diagnostic: {DESTINATION}")
    rows, actions, parent, protected = load_frozen()
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "ongoing_door_state",
                "purpose": "Three fixed complementary-error comparisons; no training or new ensemble",
                "candidates": CANDIDATES, "pairs": PAIRS, "known_rows": len(rows),
                "development_days": parent["development_days"], "benchmark_days": parent["benchmark_days"],
                "primary": "5416reused development readings;1732oldbenchmark readings kept separate, not used to select a winner",
                "limitation": "Candidate shortlist motivated by already inspected results. No fresh validation or statistical superiority. Label-dependent oracle ceilings cannot be used as live switching accuracy. Agreement coverage is state/day dependent.",
                "no_new_ensemble": True, "no_training": True, "source_hashes": protected, "script_sha256": checksum(Path(__file__))}
    if not arguments.check_only:
        DESTINATION.mkdir()
        (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    tables = build_tables(rows, actions)
    primary = tables["overlap_summary"].query("scope == 'all_known'")
    print(primary[["pair", "cohort", "rows", *OUTCOMES, "agreement_coverage", "accuracy_when_models_agree", "either_correct_oracle_ceiling_NOT_a_model"]].round(4).to_string(index=False), flush=True)
    if not arguments.check_only:
        for name, frame in tables.items():
            extension = ".csv.gz" if name == "paired_predictions" else ".csv"
            frame.to_csv(DESTINATION / f"{name}{extension}", index=False)
        write_report(tables, DESTINATION)
    verify_unchanged(protected)
    if not arguments.check_only:
        manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_files_unchanged": True,
                    "no_training": True, "no_new_ensemble": True,
                    "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
        (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Diagnostic complete; protected sources unchanged; no models trained or combined.", flush=True)


if __name__ == "__main__":
    main()
