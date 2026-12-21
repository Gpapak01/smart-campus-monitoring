from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from prepare_live_room_states import digest
from train_experiment_models import fit_pipeline


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "models/pressure_reassessment_v2"
DESTINATION = ROOT / "models/room_state_pressure_live_v1"
COMPONENTS = {"door_G": "gas_particles__plus_pressure", "door_H": "gas_all_retained_particles__plus_pressure"}


def prepare(destination=DESTINATION):
    if destination.exists():
        raise FileExistsError("Existing pressure serving artifacts are preserved.")
    inventory = json.loads((SOURCE / "final_manifest.json").read_text(encoding="utf-8"))
    names = ["protocol_before_fitting.json", "door/labeled_features.csv.gz", "door/predictions.csv.gz"]
    sources = {}
    for name in names:
        path = SOURCE / name
        if digest(path) != inventory["outputs"][name]:
            raise ValueError(f"Frozen pressure source changed: {name}")
        sources[path.relative_to(ROOT).as_posix()] = digest(path)
    base = ROOT / "models/room_state_live_v1"
    protected = {path.relative_to(ROOT).as_posix(): digest(path) for path in base.iterdir() if path.is_file()}
    protocol = json.loads((SOURCE / "protocol_before_fitting.json").read_text(encoding="utf-8"))
    partitions = protocol["door_partitions"]
    final = next(partition for partition in partitions if partition["fold"] == -1)
    data = pd.read_csv(SOURCE / "door/labeled_features.csv.gz", float_precision="round_trip")
    data.timestamp_utc = pd.to_datetime(data.timestamp_utc, format="mixed", utc=True)
    training = data[data.day.isin(final["training_days"])].copy()
    benchmark = data[data.day.isin(final["validation_days"])].copy()
    if (len(training) != 5416 or len(benchmark) != 1732 or training.door_label.nunique() != 2
            or set(training.day) & set(benchmark.day)
            or training.timestamp_utc.max() >= pd.Timestamp("2026-12-01", tz="UTC")):
        raise ValueError("Keep the original14development training dates and exclude all four benchmark dates.")
    archived = pd.read_csv(SOURCE / "door/predictions.csv.gz", float_precision="round_trip")
    archived.timestamp_utc = pd.to_datetime(archived.timestamp_utc, format="mixed", utc=True)
    plan = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036",
        "purpose": "Additional fixed research comparison rows only; not selected operational door states",
        "components": COMPONENTS, "training_days": final["training_days"], "training_rows": len(training),
        "last_training_timestamp": training.timestamp_utc.max().isoformat(),
        "excluded_benchmark_days": final["validation_days"], "source_sha256": sources,
        "threshold": "score>0.5,exact tie Closed;no new smoothing,blending or live tuning",
        "history": "Same thirteen causal long-history inputs per channel;15min continuous history,pressure300-1100hPa;existing6hgas-context readiness unchanged",
        "recording": "Use the existing research recording;fresh observations never retrain these classifiers",
        "fresh_validation_limit": "Selected after inspected historical comparisons. New sessions used for selection are not untouched final tests."}
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "protocol_before_fitting.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    components, verification = {}, {}
    for key, candidate in COMPONENTS.items():
        spec = protocol["door_candidates"][candidate]
        columns = spec["columns"]
        if spec["family"] != "logistic_regression" or not np.isfinite(data[columns].to_numpy(dtype=float)).all():
            raise ValueError("Only the two fixed finite-feature logistic recipes may be prepared.")
        with warnings.catch_warnings(), threadpool_limits(limits=2):
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline = fit_pipeline("logistic_regression", training[columns], training.door_label.astype(int))
        expected = archived[archived.candidate.eq(candidate) & archived.fold.eq(-1)].sort_values("timestamp_utc")
        test = benchmark.sort_values("timestamp_utc")
        np.testing.assert_array_equal(test.timestamp_utc, expected.timestamp_utc)
        scores = pipeline.predict_proba(test[columns])[:, 1]
        np.testing.assert_allclose(scores, expected.score, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(scores > 0.5, expected.prediction.astype(bool))
        np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, training[columns].mean(), rtol=1e-12, atol=1e-12)
        target = destination / f"{key}.joblib"
        joblib.dump({"pipeline": pipeline, "feature_columns": columns, "board_id": "0036", "candidate": candidate,
                     "training_rows": len(training), "last_training_timestamp": plan["last_training_timestamp"]}, target, compress=3)
        components[key] = {"file": target.name, "sha256": digest(target)}
        verification[key] = {"feature_count": len(columns), "reproduced_benchmark_predictions": len(test),
                             "maximum_score_difference": float(np.max(np.abs(scores - expected.score.to_numpy()))) }
    for name, expected in {**sources, **protected}.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"An existing artifact changed: {name}")
    manifest = {"status": "complete", "protocol": plan, "components": components, "new_historical_classifier_fits": 2}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    checks = {"components": verification, "existing_serving_files_unchanged": len(protected),
              "historical_sources_unchanged": len(sources), "live_observations_used": False,
              "preparation_script_sha256": digest(Path(__file__))}
    (destination / "verification.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    prepare()
