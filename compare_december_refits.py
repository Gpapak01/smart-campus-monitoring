"""Exploratory ID36 refits; never modify the live dashboard bundles."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from dashboard_mockup.room_states import load_components
from compare_pressure_reassessment import load_door_inputs, build_particle_history
from train_experiment_models import fit_pipeline

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "models/december_refits_20261218_v1"
SESSIONS = ["20261217T072428Z_4934d208", "20261217T184120Z_f2bd04ac", "20261218T084039Z_0b43bf6c"]
ARCHIVE = ROOT / "data/raw/node0036_experiments_2026-12-13_to_2026-12-18_download_20261218T110121951747Z/readings.csv"
KEYS = ["occupancy_A", "occupancy_B", "door_B", "door_E"]


def historical():
    occupancy = pd.read_csv(ROOT / "models/occupancy_joint_thermal_v1/labeled_features.csv.gz",
                            float_precision="round_trip").query("evidence == 'original'")
    door, raw, *_ = load_door_inputs()
    door = door.merge(build_particle_history(raw, "PM1")[0].reset_index(), on="timestamp_utc", validate="one_to_one")
    residuals = pd.read_csv(ROOT / "models/door_background_models_v1/labelled_forecasts_by_context.csv.gz",
                            float_precision="round_trip").query("context == 'final'")
    residuals["timestamp_utc"] = pd.to_datetime(residuals.timestamp_utc, utc=True, format="mixed")
    door = door.merge(residuals.filter(regex="^timestamp_utc$|^background_error__"), on="timestamp_utc",
                      how="left", validate="one_to_one")
    return {"occupancy": occupancy, "door": door}


def observations():
    raw = pd.read_csv(ARCHIVE).set_index("created_at")
    raw.index = pd.to_datetime(raw.index, utc=True, format="mixed")
    records = []
    for session in SESSIONS:
        folder = ROOT / "data/live_validation" / ("node0036_" + session)
        events, packets = [[json.loads(line) for line in (folder / name).read_text().splitlines()]
                           for name in ("observations.jsonl", "predictions.jsonl")]
        for block, (before, after) in enumerate(zip(events, events[1:])):
            if not after["previous_states_held_until_this_observation"]:
                continue
            if session == SESSIONS[2] and block == 1:
                continue
            assert before["confidence"] == after["confidence"] == "Observed"
            assert before["door"] in ("Open", "Closed") and before["occupancy"] in ("Occupied", "Empty")
            start, end = [pd.Timestamp(event["observed_at_utc"]) for event in (before, after)]
            for packet in packets:
                stamp = pd.Timestamp(packet["source_timestamp_utc"])
                if not start <= stamp < end:
                    continue
                age = (stamp - start).total_seconds()
                left = (end - stamp).total_seconds()
                margin = 120 if session == SESSIONS[2] and block == 3 else 60
                record = dict(session=session, block=block, stamp=stamp, day=stamp.day, seconds=age,
                              live=packet["delivery_kind"] == "live", interior=age >= 60 and left >= margin,
                              occupancy=int(before["occupancy"] == "Occupied"), door=int(before["door"] == "Open"))
                for item in packet["rows"]:
                    record[item["key"]] = item["score_uncalibrated"]
                for key in KEYS:
                    record[key + "_features"] = packet["inputs"][key]
                for metric in ("PM1", "PM2.5", "PM10", "VOC", "NOx"):
                    np.testing.assert_allclose(raw.loc[stamp, metric], packet["inputs"]["door_B"]["long__"+metric+"__current"])
                records.append(record)
    frame = pd.DataFrame(records).sort_values("stamp").reset_index(drop=True)
    assert frame.stamp.is_unique and set(frame.day) == {17, 18}
    return frame


def metrics(frame, key, group):
    task = key.split("_")[0]
    predicted = frame[key].gt(.5)
    truth = frame[task].astype(bool)
    correct = predicted.eq(truth)
    assert frame[key].notna().all()
    positive = correct[truth].mean()
    negative = correct[~truth].mean()
    same = frame.session.eq(frame.session.shift()) & frame.block.eq(frame.block.shift())
    flips = same & frame.stamp.diff().dt.total_seconds().le(45) & predicted.ne(predicted.shift())
    return dict(group=group, model=key, n=len(frame), positive_n=int(truth.sum()), negative_n=int((~truth).sum()),
                positive_recall=positive, negative_recall=negative, balanced=(positive+negative)/2,
                accuracy=correct.mean(), flips=int(flips.sum()))


def run():
    manifest, bundles = load_components()
    data = historical()
    frame = observations()
    original = list(bundles) + list(manifest["protocol"]["blends"])
    report = []
    for session, rows in frame[frame.live].groupby("session"):
        report.extend(metrics(rows, key, session) for key in original)
    outputs = {}
    audit = {}
    for key in KEYS:
        task = key.split("_")[0]
        bundle = bundles[key]
        columns = bundle["feature_columns"]
        base = data[task]
        if task == "door":
            base = base[base.day.isin(bundle["training_days"])].astype({column: float for column in columns})
        assert len(base) == (5416 if task == "door" else 7158)
        assert base.day.max() < "2026-12-01"
        features = pd.DataFrame(frame[key+"_features"].tolist())[columns]
        assert np.isfinite(features.values).all() and np.isfinite(base[columns].values).all()
        truth = base["door_label" if task == "door" else "label"].astype(int)
        family = "gradient_boosting" if key == "door_E" else "logistic_regression"
        np.testing.assert_allclose(bundle["pipeline"].predict_proba(features)[:, 1], frame[key], atol=1e-8)
        for stage, mask in [("control", frame.day.eq(0)), ("plus17", frame.day.eq(17) & frame.interior),
                            ("plus18", frame.interior)]:
            inputs = pd.concat([base[columns], features[mask]], ignore_index=True) if mask.any() else base[columns]
            labels = pd.concat([truth, frame.loc[mask,task]], ignore_index=True)
            model = fit_pipeline(family, inputs, labels)
            if stage == "control":
                scores = model.predict_proba(features)[:, 1]
                print(key, "maximum score difference", abs(scores-frame[key]).max())
                np.testing.assert_array_equal(scores > .5, frame[key].gt(.5))
                np.testing.assert_allclose(scores, frame[key], atol=1e-5)
            elif stage == "plus17":
                test = frame.day.eq(18)
                frame.loc[test,key+"2"] = model.predict_proba(features[test])[:, 1]
            else:
                outputs[key+"2"] = dict(pipeline=model, feature_columns=columns, board_id="0036",
                                        training_rows=len(labels), last_training_timestamp=frame.loc[mask,"stamp"].max().isoformat())
            audit[key+"_"+stage] = dict(rows=len(labels), positive=int(labels.sum()), negative=int((labels==0).sum()))
    frame["occupancy_blend2"] = (frame.occupancy_A2+frame.occupancy_B2)/2
    test = frame[frame.day.eq(18) & frame.live]
    keys = KEYS+["occupancy_blend"]
    keys += [key+"2" for key in keys]
    for name, rows in [("morning",test), ("interior",test[test.interior]), ("after10",test[test.seconds>=600])]:
        report.extend(metrics(rows,key,name) for key in keys)
    for block,rows in test.groupby("block"):
        report.extend(metrics(rows,key,"block"+str(block)) for key in keys)
    result = pd.DataFrame(report)
    print(result[result.group.isin(["interior","morning"])].round(3).to_string(index=False))
    print(audit)
    OUT.mkdir(exist_ok=False)
    for key,bundle in outputs.items():
        joblib.dump(bundle,OUT/(key+".joblib"),compress=3)
    result.to_csv(OUT/"metrics.csv",index=False)
    frame.drop(columns=[key+"_features" for key in KEYS]).to_csv(OUT/"paired_predictions.csv",index=False)
    files = [ARCHIVE,Path(__file__),*OUT.glob("*")]
    for session in SESSIONS:
        files.extend((ROOT/"data/live_validation"/("node0036_"+session)).glob("*.jsonl"))
    hashes = {path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    protocol = dict(training_counts=audit, hashes=hashes, original=manifest["components"],
                    comparison="2 columns are offline plus17 scores on Dec18 morning, not live detections.",
                    saved="Bundles include both Dec17 and Dec18 morning. Untested; do not score on training sessions.",
                    exclusions="Only confirmed intervals; omit mistaken block 1 Dec18. Fit excludes 60s both ends, 120s before first Dec18 exit. Delayed inputs allowed for offline fit, not live scoring.",
                    status="Research only; inspected sessions, not independent validation. No dashboard changes.")
    (OUT/"manifest.json").write_text(json.dumps(protocol,indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
