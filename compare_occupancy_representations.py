"""Exploratory ID36 comparison on fixed date folds and December replay."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_december_refits import ARCHIVE, observations, fit_pipeline
from dashboard_mockup.room_states import feature_frames
from plot_experiment_events import load_inputs
from train_experiment_models import METRICS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "models/occupancy_representations_v1"


def build():
    joint = ROOT / "models/occupancy_joint_thermal_v1"
    protocol = json.loads((joint / "protocol.json").read_text())
    history = json.loads((ROOT / "models/occupancy_history_v1/protocol.json").read_text())
    full = next(columns for columns in history["features"].values() if len(columns) == 58)
    labels = pd.read_csv(joint / "labeled_features.csv.gz", float_precision="round_trip")
    labels.index = pd.to_datetime(labels.timestamp_utc, utc=True, format="mixed")
    _, raw, *_ = load_inputs(ROOT / "data/events/prepared_v1")
    december = pd.read_csv(ARCHIVE).set_index("created_at")
    december.index = pd.to_datetime(december.index, utc=True, format="mixed")
    live = observations().set_index("stamp").rename(columns={"occupancy": "label"})
    frames = []
    for data, source in [(labels, raw.set_index("timestamp_utc")), (live, december.sort_index())]:
        long, changes = feature_frames(source)
        inputs = long.join(changes, how="outer", rsuffix="_other").reindex(data.index)
        frames.append(data[["day","label","evidence"] if data is labels else
                           ["day","label","live","session","block","seconds","interior"]].join(inputs, rsuffix="_input"))
    past, recent = frames
    specs = {}
    for name, candidate in [("pm1","15min__pm1"),("thermal","15min__pm1__plus_temperature_humidity"),("eight",None)]:
        spec = protocol["candidates"][candidate] if candidate else None
        original = spec["columns"] if spec else full
        metrics = spec["measurements"] if spec else METRICS
        long = [column for metric in metrics for column in past if column.startswith("long__"+metric+"__")]
        assert len(long) == 13 * len(metrics)
        combined = long + [column for column in original if not column.endswith(("__std_5min","__std_15min"))]
        for kind, columns in [("changes",original),("door",long),("both",combined)]:
            specs[name+"_"+kind] = columns
        if candidate:
            np.testing.assert_allclose(past[original].astype(float), labels[original].astype(float), atol=1e-8)
    columns = sorted(set().union(*specs.values()))
    for data in frames:
        assert data.index.is_unique
        assert np.isfinite(data[columns].to_numpy(dtype=float)).all(), data[columns].isna().sum().nlargest()
    return protocol, specs, past, recent


def run():
    protocol, specs, past, recent = build()
    results = []
    def evaluate(train, test, group):
        assert train.index.intersection(test.index).empty
        scores = test[["label"]].astype(int).copy()
        scores["group"] = group
        for name, columns in specs.items():
            model = fit_pipeline("logistic_regression", train[columns].astype(float), train.label.astype(int))
            scores[name] = model.predict_proba(test[columns].astype(float))[:,1]
        results.append(scores)
    for fold in protocol["fold_partitions"]:
        group = fold["scenario"]
        rows = past[past.evidence.isin(protocol["scenarios"][group])]
        evaluate(rows[rows.day.isin(fold["outer_training_days"])], rows[rows.day.isin(fold["outer_validation_days"])], group)
    base = past[past.evidence.eq("original")]
    for session, rows in recent[recent.live].groupby("session"):
        evaluate(base, rows, session[:11])
    extra = recent[recent.interior & recent.day.eq(17)]
    evaluate(pd.concat([base,extra]),recent[recent.live & recent.day.eq(18)],"plus17_on18")
    predictions = pd.concat(results)
    rows = []
    for group, data in predictions.groupby("group"):
        assert data.index.is_unique
        if group in protocol["scenarios"]:
            assert len(data) == past.evidence.isin(protocol["scenarios"][group]).sum()
        for name, columns in specs.items():
            occupied = data[name].gt(.5)
            positive = occupied[data.label.eq(1)].mean()
            negative = (~occupied[data.label.eq(0)]).mean()
            rows.append(dict(group=group, model=name, features=len(columns), samples=len(data),
                             occupied=positive, empty=negative, balanced=(positive+negative)/2))
    summary = pd.DataFrame(rows)
    print(summary.pivot(index="model", columns="group", values="balanced").round(4).to_string())
    print(summary[summary.group.isin(["20261218T08","plus17_on18"])].round(3).to_string(index=False))
    OUT.mkdir(exist_ok=False)
    predictions.to_csv(OUT/"predictions.csv.gz",index_label="timestamp_utc")
    summary.to_csv(OUT/"metrics.csv",index=False)
    (OUT/"features.json").write_text(json.dumps(specs,indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
