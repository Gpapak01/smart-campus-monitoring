from __future__ import annotations

import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from train_experiment_models import fit_pipeline


ROOT = Path(__file__).resolve().parent
DESTINATION = ROOT / "models/room_state_live_v1"
DOOR_COMPONENTS = {
    "door_A": "logistic_regression__gas__raw",
    "door_B": "logistic_regression__gas_particles__raw",
    "door_D": "logistic_regression__gas__background",
    "door_E": "gradient_boosting__gas_particles__background",
}
OCCUPANCY_COMPONENTS = {
    "occupancy_A": "15min__pm1",
    "occupancy_B": "15min__pm1__plus_temperature_humidity",
}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified_file(directory, name):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / name
    if digest(path) != manifest["outputs"][name]:
        raise ValueError(f"Frozen source changed: {directory.name}/{name}")
    return path


def prepare(destination=DESTINATION):
    source = ROOT / "models/occupancy_joint_thermal_v1"
    data_path = verified_file(source, "labeled_features.csv.gz")
    protocol_path = verified_file(source, "protocol.json")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    data = pd.read_csv(data_path, float_precision="round_trip")
    training = data[data.evidence.eq("original")].copy()
    times = pd.to_datetime(training.timestamp_utc, format="mixed", utc=True)
    if len(training) != 7158 or training.label.nunique() != 2 or times.max() >= pd.Timestamp("2026-12-01", tz="UTC"):
        raise ValueError("Expected the frozen 7158 original occupancy labels, all before December.")
    specifications = {key: protocol["candidates"][name]["columns"] for key, name in OCCUPANCY_COMPONENTS.items()}
    if not np.isfinite(training[sorted(set(sum(specifications.values(), [])))].to_numpy()).all():
        raise ValueError("Frozen occupancy feature cache is incomplete.")
    destination.mkdir(parents=True, exist_ok=False)
    plan = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036",
        "purpose": "Fixed research inference comparison, not validated room states or a new candidate search",
        "door_components": DOOR_COMPONENTS, "occupancy_components": OCCUPANCY_COMPONENTS,
        "occupancy_label_scenario": "original", "occupancy_training_rows": len(training),
        "occupancy_last_training_timestamp": times.max().isoformat(),
        "occupancy_training_days": sorted(training.day.unique()),
        "occupancy_feature_source": data_path.relative_to(ROOT).as_posix(), "occupancy_feature_source_sha256": digest(data_path),
        "occupancy_columns": specifications, "threshold": "score>0.5;exact tie negative;no display smoothing",
        "blends": {"door_C": ["door_A", "door_B"], "door_F": ["door_B", "door_D"],
                   "occupancy_blend": ["occupancy_A", "occupancy_B"]},
        "background": "Original own-channel Ridge recipe; prior seven UTC days only, first target per five-minute bin, minimum100rows/two days;fit once per target day;never current-day labels",
        "fresh_observations": "December11/13 and live observations excluded from classifier fitting; original/recalled/all-likely results remain separate",
        "evaluation": "Record all outputs,unknown states and delivery delay;no live candidate switching or tuning;session used for selection is not untouched final validation",
        "sources": {},
    }
    (destination / "protocol_before_fitting.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    components = {}
    parent = ROOT / "models/door_background_models_v1"
    for key, name in DOOR_COMPONENTS.items():
        source_path = verified_file(parent, f"exploratory_{name}.joblib")
        target = destination / f"{key}.joblib"
        target.write_bytes(source_path.read_bytes())
        components[key] = {"file": target.name, "sha256": digest(target)}
        plan["sources"][key] = {"path": source_path.relative_to(ROOT).as_posix(), "sha256": digest(source_path)}
    for key, columns in specifications.items():
        with warnings.catch_warnings(), threadpool_limits(limits=2):
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline = fit_pipeline("logistic_regression", training[columns], training.label.astype(int))
        np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, training[columns].mean(), rtol=1e-12, atol=1e-12)
        target = destination / f"{key}.joblib"
        joblib.dump({"pipeline": pipeline, "feature_columns": columns, "board_id": "0036",
                     "scenario": "original", "training_rows": len(training),
                     "last_training_timestamp": times.max().isoformat()}, target, compress=3)
        components[key] = {"file": target.name, "sha256": digest(target)}
    manifest = {"status": "complete", "protocol": plan, "components": components,
                "new_classifier_fits": 2, "reused_door_components": 4,
                "runtime_code_sha256": digest(ROOT / "dashboard_mockup/room_states.py")}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"destination": destination.relative_to(ROOT).as_posix(), "new_historical_only_fits": 2,
                      "reused_door_components": 4, "latest_classifier_training_timestamp": times.max().isoformat()}))


if __name__ == "__main__":
    prepare()
