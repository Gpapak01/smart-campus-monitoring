import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_experiment_labels import ROOT, checksum


DESTINATION = ROOT / "reports/door_error_overlap_v1"
REFERENCES = ["gas_only", "gas_plus_pm1_pm25_pm10"]
OUTCOMES = ["both_correct", "gas_only_correct", "particles_only_correct", "both_wrong"]


def divide(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def attach_outcomes(rows):
    output = rows.copy()
    gas_correct = output.gas_prediction.eq(output.door_label)
    particles_correct = output.particles_prediction.eq(output.door_label)
    output["outcome"] = np.select(
        [gas_correct & particles_correct, gas_correct & ~particles_correct, ~gas_correct & particles_correct],
        OUTCOMES[:3], default="both_wrong",
    )
    output["models_agree"] = output.gas_prediction.eq(output.particles_prediction)
    output["either_correct_upper_bound"] = gas_correct | particles_correct
    assert output.models_agree.equals(output.outcome.isin(["both_correct", "both_wrong"]))
    return output


def summarize_overlap(rows):
    counts = rows.outcome.value_counts().reindex(OUTCOMES, fill_value=0)
    total = len(rows)
    agreement = rows.models_agree
    both_correct = int(counts.both_correct)
    only_gas = int(counts.gas_only_correct)
    only_particles = int(counts.particles_only_correct)
    both_wrong = int(counts.both_wrong)
    output = {"rows": total, **{name: int(counts[name]) for name in OUTCOMES}}
    output.update({f"{name}_fraction": divide(int(counts[name]), total) for name in OUTCOMES})
    output.update({
        "gas_accuracy": divide(both_correct + only_gas, total),
        "particles_accuracy": divide(both_correct + only_particles, total),
        "agreement_fraction": divide(int(agreement.sum()), total),
        "accuracy_when_models_agree": divide(both_correct, int(agreement.sum())),
        "either_correct_oracle_ceiling_not_a_model": divide(total - both_wrong, total),
        "particle_rescue_fraction_of_gas_errors": divide(only_particles, only_particles + both_wrong),
        "gas_rescue_fraction_of_particle_errors": divide(only_gas, only_gas + both_wrong),
    })
    for label, name in [(0, "closed"), (1, "open")]:
        truth = rows.door_label.eq(label)
        agreed_truth = truth & agreement
        output[f"{name}_rows"] = int(truth.sum())
        output[f"agreement_coverage_when_{name}"] = divide(int(agreed_truth.sum()), int(truth.sum()))
        output[f"agreement_accuracy_when_{name}"] = divide(int((agreed_truth & rows.outcome.eq("both_correct")).sum()), int(agreed_truth.sum()))
    output["agreement_conditional_balanced_accuracy"] = (
        output["agreement_accuracy_when_closed"] + output["agreement_accuracy_when_open"]
    ) / 2
    assert sum(output[name] for name in OUTCOMES) == total
    return output


def check_outcomes():
    fixture = pd.DataFrame({"door_label": [0, 0, 1, 1], "gas_prediction": [0, 0, 0, 0], "particles_prediction": [0, 1, 1, 0]})
    rows = attach_outcomes(fixture)
    assert rows.outcome.tolist() == OUTCOMES
    summary = summarize_overlap(rows)
    assert all(summary[name] == 1 for name in OUTCOMES)
    assert summary["agreement_fraction"] == summary["accuracy_when_models_agree"] == 0.5
    assert summary["either_correct_oracle_ceiling_not_a_model"] == 0.75
    single = summarize_overlap(rows.iloc[:1])
    assert np.isnan(single["agreement_conditional_balanced_accuracy"])
    assert summarize_overlap(rows.iloc[:0])["rows"] == 0


def load_predictions():
    parent = ROOT / "models/door_particle_sets_v1"
    protocol = json.loads((parent / "protocol.json").read_text())
    manifest = json.loads((parent / "manifest.json").read_text())
    for name, digest in manifest["outputs"].items():
        assert checksum(parent / name) == digest, name
    before_hashes = dict(protocol["source_hashes"])
    for name, digest in before_hashes.items():
        assert checksum(ROOT / name) == digest, name
    before_hashes.update({str(path.relative_to(ROOT)): checksum(path) for path in parent.iterdir() if path.is_file()})
    predictions = pd.read_csv(parent / "predictions.csv.gz")
    predictions["timestamp_utc"] = pd.to_datetime(predictions.timestamp_utc, format="mixed", utc=True)
    gas = predictions[predictions.candidate.eq(REFERENCES[0])].copy()
    particles = predictions[predictions.candidate.eq(REFERENCES[1])].copy()
    rows = gas.merge(particles, on="timestamp_utc", suffixes=("_gas", "_particles"), validate="one_to_one")
    assert len(rows) == len(gas) == len(particles) == protocol["known_rows"] == 7148
    for column in ["day", "door_label", "occupancy_count", "cohort", "fold"]:
        assert rows[f"{column}_gas"].equals(rows[f"{column}_particles"]), column
    output = pd.DataFrame({
        "timestamp_utc": rows.timestamp_utc, "day": rows.day_gas, "cohort": rows.cohort_gas,
        "fold": rows.fold_gas, "door_label": rows.door_label_gas, "occupancy_count": rows.occupancy_count_gas,
        "gas_prediction": rows.prediction_gas, "particles_prediction": rows.prediction_particles,
    })
    assert output.door_label.isin([0, 1]).all()
    assert output[["gas_prediction", "particles_prediction"]].isin([0, 1]).all().all()
    return attach_outcomes(output).sort_values("timestamp_utc"), protocol, before_hashes


def main():
    parser = argparse.ArgumentParser(description="Describe error overlap of frozen out-of-day door predictions; no model training.")
    parser.add_argument("--check-only", action="store_true", help="Validate and summarize without writing reports.")
    arguments = parser.parse_args()
    if not arguments.check_only and DESTINATION.exists():
        raise FileExistsError(f"Existing results are preserved: {DESTINATION}")
    check_outcomes()
    rows, parent_protocol, before_hashes = load_predictions()
    pooled, days, states = [], [], []
    for cohort, subset in rows.groupby("cohort"):
        for scope, selected in [("all_known", subset), ("occupied_known", subset[subset.occupancy_count.gt(0)])]:
            pooled.append({"cohort": cohort, "scope": scope, **summarize_overlap(selected)})
        for day, selected in subset.groupby("day"):
            days.append({"cohort": cohort, "day": day, **summarize_overlap(selected)})
        for label, selected in subset.groupby("door_label"):
            states.append({"cohort": cohort, "door_state": "open" if label == 1 else "closed", **summarize_overlap(selected)})
    pooled, daily, by_state = pd.DataFrame(pooled), pd.DataFrame(days), pd.DataFrame(states)
    primary = pooled[pooled.scope.eq("all_known")]
    display = ["cohort", "rows", *OUTCOMES, "agreement_fraction", "accuracy_when_models_agree", "either_correct_oracle_ceiling_not_a_model"]
    print(primary[display].round(4).to_string(index=False), flush=True)
    if not arguments.check_only:
        DESTINATION.mkdir()
        protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "door_state",
                    "references": REFERENCES, "purpose": "Paired error-overlap diagnostic on existing predictions; no new model, ensemble fitting or calibration",
                    "known_rows": len(rows), "development_days": parent_protocol["development_days"], "benchmark_days": parent_protocol["benchmark_days"],
                    "limitation": "All dates already inspected. Oracle ceiling uses labels to choose the correct model retrospectively; NOT achievable prediction accuracy. Agreement accuracy is conditional on abstaining on disagreements, with state/day-dependent coverage. Neither is a validated ensemble.",
                    "source_hashes": before_hashes, "script_sha256": checksum(Path(__file__))}
        (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        pooled.to_csv(DESTINATION / "overlap_summary.csv", index=False)
        daily.to_csv(DESTINATION / "overlap_by_day.csv", index=False)
        by_state.to_csv(DESTINATION / "overlap_by_state.csv", index=False)
        rows.to_csv(DESTINATION / "paired_predictions.csv.gz", index=False)
        document = ["<!doctype html><html><head><meta charset='utf-8'><title>Door model error overlap</title>",
                    "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}</style></head><body>",
                    "<h1>Do the two door models make complementary mistakes?</h1>",
                    "<p>Board0036 only; frozen gas and gas+PM1+PM2.5+PM10 out-of-day predictions. No fitting or ensemble deployment. All dates already inspected; fractions are not percentages.</p>",
                    "<p><b>The oracle ceiling is NOT a working model:</b> it assumes knowing which model is right using the recorded answer. Agreement accuracy excludes disagreements; always report coverage by state/day alongside it. Agreement does not guarantee correctness.</p>",
                    "<h2>All known-state rows</h2><div class='scroll'>", primary.round(4).to_html(index=False),
                    "</div><h2>By true door state</h2><div class='scroll'>", by_state.round(4).to_html(index=False),
                    "</div><h2>By date</h2><div class='scroll'>", daily.round(4).to_html(index=False), "</div></body></html>"]
        (DESTINATION / "index.html").write_text("\n".join(document), encoding="utf-8")
    assert before_hashes == {name: checksum(ROOT / name) for name in before_hashes}
    if not arguments.check_only:
        manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_files_unchanged": True,
                    "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
        (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Error-overlap checks passed; no models trained or changed.", flush=True)


if __name__ == "__main__":
    main()
