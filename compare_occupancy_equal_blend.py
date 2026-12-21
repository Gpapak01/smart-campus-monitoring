import argparse
import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_door_equal_blend import blend_scores
from compare_occupancy_history import METADATA, ensure_new_destination, verify_unchanged
from compare_occupancy_joint_thermal import verified_protocol
from compare_occupancy_moisture import metric_rows
from compare_occupancy_revisions import transition_results
from prepare_experiment_labels import ROOT, checksum


SOURCE = ROOT / "reports/occupancy_model_overlap_v1"
BASELINES = ROOT / "models/occupancy_extended_background_v1"
DESTINATION = ROOT / "models/occupancy_equal_blend_v1"
BLEND = "fixed_equal_pm1_and_thermal_blend"
TITLES = {"A": "PM1 extended", "B": "PM1 + T + H extended", BLEND: "Fixed 50/50 A+B"}
KEYS = ["scenario", *METADATA, "fold"]
SCENARIOS = ["original", "plus_recalled_locked", "plus_all_likely"]


def make_predictions(matrix):
    if matrix.empty or matrix.duplicated(["scenario", "timestamp_utc"]).any():
        raise ValueError("Unique, nonempty scenario/timestamp rows are required.")
    if not matrix.label.isin([0, 1]).all():
        raise ValueError("Only frozen known binary labels are permitted.")
    pieces = []
    for member in ["A", "B"]:
        scores = matrix[f"{member}_score"].to_numpy(float)
        if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("Finite occupied probabilities in [0,1] are required.")
        if not np.array_equal(matrix[f"{member}_prediction"], (scores > .5).astype(int)):
            raise ValueError("Stored member predictions must retain their threshold and tie rule.")
        pieces.append(matrix[KEYS].assign(candidate=member, occupied_score_uncalibrated=scores,
            prediction=matrix[f"{member}_prediction"].to_numpy(int)))
    scores, decisions = blend_scores(matrix.A_score, matrix.B_score)
    agreement = matrix.A_prediction.eq(matrix.B_prediction)
    if not np.array_equal(decisions[agreement], matrix.loc[agreement, "A_prediction"]):
        raise ValueError("Equal averaging must preserve member agreement.")
    pieces.append(matrix[KEYS].assign(candidate=BLEND, occupied_score_uncalibrated=scores, prediction=decisions))
    return pd.concat(pieces, ignore_index=True).sort_values(["scenario", "candidate", "timestamp_utc"]).reset_index(drop=True)


def load_frozen():
    parent = verified_protocol(SOURCE)
    verified_protocol(BASELINES)
    if parent["primary_pair"] != "A_B" or parent["catalogue"]["A"]["source_candidate"] != "pm1__base" or parent["catalogue"]["B"]["source_candidate"] != "pm1_thermal__base":
        raise ValueError("Only the retained primary A/B pair is authorized.")
    protected = dict(parent["source_hashes"])
    protected.update({path.relative_to(ROOT).as_posix(): checksum(path) for path in SOURCE.iterdir() if path.is_file()})
    for name in ["compare_occupancy_equal_blend.py", "test_occupancy_equal_blend.py", "verify_occupancy_equal_blend.py"]:
        protected[name] = checksum(ROOT / name)
    verify_unchanged(protected)
    matrix = pd.read_csv(SOURCE / "aligned_predictions.csv.gz", float_precision="round_trip", keep_default_na=False)
    matrix.timestamp_utc = pd.to_datetime(matrix.timestamp_utc, format="mixed", utc=True)
    if matrix.groupby("scenario").size().to_dict() != {"original": 7158, "plus_recalled_locked": 7270, "plus_all_likely": 7510}:
        raise ValueError("Frozen scenario cohorts must not change.")
    for partition in parent["fold_partitions"]:
        rows = matrix[matrix.scenario.eq(partition["scenario"]) & matrix.fold.eq(partition["outer_fold"])]
        if len(rows) != partition["validation_rows"] or set(rows.day) != set(partition["outer_validation_days"]):
            raise ValueError("The excluded-day partitions must remain exactly matched.")
    events = pd.read_csv(ROOT / "data/events/prepared_v1/event_audit.csv", dtype="string", keep_default_na=False)
    return parent, protected, matrix, events


def build_tables(predictions, events):
    pooled, days, folds, contexts, intervals, actions = [], [], [], [], [], []
    for (scenario, candidate), rows in predictions.groupby(["scenario", "candidate"], sort=False):
        identity = {"scenario": scenario, "candidate": candidate}
        pooled.append({**identity, **metric_rows(rows)})
        for column, output in [("day", days), ("fold", folds), ("door_context", contexts)]:
            for value, group in rows.groupby(column, sort=False):
                output.append({**identity, column: value, **metric_rows(group)})
        for interval, group in rows.groupby("interval", sort=False):
            intervals.append({**identity, "interval": interval, "day": group.day.iloc[0], "evidence": group.evidence.iloc[0],
                "state": "occupied" if group.label.iloc[0] else "empty", "rows": len(group),
                "correct_fraction": float(group.prediction.eq(group.label).mean())})
        actions.extend({**identity, **action} for action in transition_results(rows, events))
    tables = {"comparison": pd.DataFrame(pooled), "per_day": pd.DataFrame(days), "per_fold": pd.DataFrame(folds),
        "door_context": pd.DataFrame(contexts), "per_interval": pd.DataFrame(intervals), "event_response": pd.DataFrame(actions)}
    tables["equal_day_summary"] = tables["per_day"].groupby(["scenario", "candidate"], sort=False).balanced_accuracy.agg(
        days_with_both_classes="count", equal_day_mean_balanced_accuracy="mean").reset_index()
    tables["event_summary"] = tables["event_response"].groupby(["scenario", "candidate", "new_state"], sort=False).agg(
        eligible_actions=("event_id", "size"), confirmed_within_5min=("status", lambda values: values.eq("confirmed_3_readings").sum()),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum())).reset_index()
    corrections, differences, event_pairs = [], [], []
    for scenario, group in predictions.groupby("scenario", sort=False):
        blended = group[group.candidate.eq(BLEND)]
        current_metrics = tables["comparison"].query("scenario == @scenario and candidate == @BLEND").iloc[0]
        for reference in ["A", "B"]:
            member = group[group.candidate.eq(reference)]
            paired = blended.merge(member, on=KEYS, suffixes=("_blend", "_reference"), validate="one_to_one")
            if len(paired) != len(member) or len(paired) != len(blended):
                raise ValueError("The blend and reference must retain identical metadata.")
            for state, rows in [("all", paired), ("empty", paired[paired.label.eq(0)]), ("occupied", paired[paired.label.eq(1)])]:
                correct_blend = rows.prediction_blend.eq(rows.label)
                correct_reference = rows.prediction_reference.eq(rows.label)
                corrections.append({"scenario": scenario, "reference": reference, "state": state, "rows": len(rows),
                    "corrected_errors": int((correct_blend & ~correct_reference).sum()),
                    "introduced_errors": int((~correct_blend & correct_reference).sum()),
                    "net_additional_correct": int(correct_blend.sum() - correct_reference.sum())})
            baseline = tables["comparison"].query("scenario == @scenario and candidate == @reference").iloc[0]
            differences.append({"scenario": scenario, "reference": reference, **{f"{metric}_difference": current_metrics[metric] - baseline[metric]
                for metric in ["balanced_accuracy", "accuracy", "empty_recall", "empty_precision", "false_empty_fraction_when_occupied", "false_empty_runs_at_least_3_readings", "false_empty_runs_per_occupied_hour"]}})
            details = tables["event_response"]
            left = details[details.scenario.eq(scenario) & details.candidate.eq(BLEND)]
            right = details[details.scenario.eq(scenario) & details.candidate.eq(reference)]
            pair = left.merge(right, on=["scenario", "event_id", "day", "new_state"], suffixes=("_blend", "_reference"), validate="one_to_one")
            event_pairs.append(pair.assign(reference=reference))
    tables.update(corrections=pd.DataFrame(corrections), paired_differences=pd.DataFrame(differences), event_comparison=pd.concat(event_pairs, ignore_index=True))
    return tables


def check_references(tables):
    aliases = {"A": "pm1__base", "B": "pm1_thermal__base"}
    checks = {}
    for name in ["comparison", "per_day", "per_fold", "door_context", "per_interval", "equal_day_summary", "event_response", "event_summary"]:
        source = pd.read_csv(BASELINES / f"{name}.csv")
        source = source[source.candidate.isin(aliases.values())].copy()
        source.candidate = source.candidate.map({value: key for key, value in aliases.items()})
        current = tables[name][tables[name].candidate.isin(aliases)].copy()
        keys = [column for column in ["scenario", "candidate", "day", "fold", "door_context", "interval", "event_id", "new_state"] if column in source]
        source, current = [frame.sort_values(keys).reset_index(drop=True) for frame in [source, current]]
        pd.testing.assert_frame_equal(current[source.columns], source, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
        checks[name] = len(current)
    return checks


def draw_chart(comparison):
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, column, title, limits, palette in zip(axes,
        ["balanced_accuracy", "empty_recall", "false_empty_fraction_when_occupied"],
        ["Balanced accuracy: higher is better", "Empty recall: higher is better", "Occupied wrongly called empty: lower is better"],
        [(0, 100), (0, 100), (0, 35)], ["YlGn", "YlGn", "YlOrRd"]):
        values = comparison.pivot(index="candidate", columns="scenario", values=column).reindex(index=TITLES, columns=SCENARIOS).to_numpy() * 100
        graphic = axis.imshow(values, cmap=palette, vmin=limits[0], vmax=limits[1], aspect="auto")
        axis.set_xticks(range(3), ["Original", "+ recalled", "+ all likely"], rotation=20, ha="right")
        axis.set_yticks(range(3), list(TITLES.values()))
        axis.set_title(title, fontsize=11)
        for row in range(3):
            for column_index in range(3):
                axis.text(column_index, row, f"{values[row, column_index]:.1f}%", ha="center", va="center", color="black")
        figure.colorbar(graphic, ax=axis, shrink=.7)
    figure.suptitle("Fixed occupancy 50/50 blend — separate evidence-scenario refits, reused held-out dates", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, .94))
    figure.savefig(DESTINATION / "comparison.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="One predeclared equal A/B occupancy probability blend; no fitting or tuning.")
    parser.add_argument("--check-only", action="store_true")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    parent, protected, matrix, events = load_frozen()
    predictions = make_predictions(matrix)
    if arguments.check_only:
        print(f"Verified {len(protected)} protected entries and {len(matrix)} matched rows; one fixed blend, no fits/files written.")
        return
    DESTINATION.mkdir(parents=True)
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "occupancy",
        "members": {"A": "pm1__base", "B": "pm1_thermal__base"}, "weights": [.5, .5], "blend": BLEND,
        "rule": "occupied_score = 0.5*A_score + 0.5*B_score; occupied iff score >0.5; tie is empty",
        "fits": 0, "ensemble_evaluated": True, "tuning_performed": False, "models_deployed": False,
        "source_hashes": protected, "fold_partitions": parent["fold_partitions"], "scenarios": parent["scenarios"],
        "reading_sources": parent["reading_sources"],
        "limits": ["Same 18 repeatedly inspected dates, not prospective, chronological, fresh-room or independent final validation.",
            "Separate evidence scenarios refit different labelled datasets; do not pool their scores.",
            "Same extended causal history and 30-second output; no added smoothing or waiting interval.",
            "Unchanged three-reading confirmation within five minutes; already-target before action not credited.",
            "No weights, thresholds, partners, features, labels, model families or sampling search; freeze after this comparison."]}
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    predictions.to_csv(DESTINATION / "predictions.csv.gz", index=False)
    tables = build_tables(predictions, events)
    checks = check_references(tables)
    (DESTINATION / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    for name, frame in tables.items():
        frame.to_csv(DESTINATION / f"{name}.csv", index=False)
    draw_chart(tables["comparison"])
    caution = "One fixed equal probability average of retained A (PM1 extended) and B (PM1+T+H extended). No retraining, tuning, new labels or deployment. Same reused dates; separate evidence-scenario refits, not independent final validation. Scores are uncalibrated. Decimals in tables are fractions."
    html = "<!doctype html><meta charset='utf-8'><title>Fixed occupancy blend</title><style>body{font-family:Arial;margin:24px}table{border-collapse:collapse;font-size:12px}td,th{padding:6px;border:1px solid #ccc}img{max-width:100%}</style>"
    html += f"<h1>Fixed 50/50 occupancy blend — board 0036</h1><p>{caution}</p><p><a href='README.md'>Interpretation and limitations</a></p><img src='comparison.png'>"
    for name in ["comparison", "equal_day_summary", "event_summary", "paired_differences", "corrections", "event_comparison"]:
        html += f"<h2>{name.replace('_', ' ').title()}</h2>" + tables[name].to_html(index=False, float_format=lambda value: f"{value:.4f}")
    (DESTINATION / "index.html").write_text(html, encoding="utf-8")
    readme = "# Fixed equal occupancy blend\n\n" + caution + "\n\nA and B remain unchanged logistic regressions. Use each timestamp's two existing excluded-day occupied probabilities; average them equally, predict occupied above0.5, tie empty. This is not a two-label majority vote, trained stacking or a ground-truth-assisted chooser.\n\n"
    readme += "The same 7,158/7,270/7,510 original/recalled/all-likely rows remain. Unknown hours are not assumed empty. No pooling across separately refitted evidence scenarios. Extended history uses five-minute plus ten/fifteen-minute summaries; startup requires continuous history, then eligible new predictions every30seconds. The blend introduces no new temporal wait. Three-reading action confirmation is an unchanged evaluation rule, not added state smoothing.\n\n"
    readme += "`predictions.csv.gz` preserves all three streams; comparison/day/fold/context/interval/equal-day tables retain all results. `corrections.csv` counts corrected and introduced errors against BOTH members by actual state; `event_comparison.csv` retains actual blend versus individual delays/statuses. These are achieved blend results, unlike an oracle success union. False-empty-run rates use annotated occupied sample-hours, not observed full-day operational alarms.\n\nOne predefined comparison only. Do not select new partners/weights after seeing results. Keep earlier data/models and finish retrospective occupancy development here; prioritise writing/dashboard presentation and, if possible, fresh frozen-model validation. No live occupancy status or all-data deployable model artifact installed.\n\nSee `index.html` and `comparison.png`. `validation.json`/`manifest.json` record independent verification.\n"
    (DESTINATION / "README.md").write_text(readme, encoding="utf-8")
    verify_unchanged(protected)
    manifest = {"status": "complete_fixed_comparison_pending_independent_validation", "independent_validation_passed": False,
        "protected_entries_unchanged": len(protected), "fits": 0, "models_deployed": False,
        "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {DESTINATION.relative_to(ROOT)}; zero fits, one fixed blend. Run independent verifier before interpretation.")


if __name__ == "__main__":
    main()
