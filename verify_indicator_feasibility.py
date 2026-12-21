import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reports/indicator_feasibility_v1"


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def recovered_particle_crosscheck():
    source = ROOT / "LOST DATA/thesis3/thesis3.csv"
    pieces = []
    for chunk in pd.read_csv(source, usecols=["submited_datetime", "field_name", "value"], dtype="string", chunksize=250000):
        chosen = chunk.submited_datetime.str.startswith("2026-04-03") & chunk.field_name.isin(["PM2.5", "PM10"])
        pieces.append(chunk.loc[chosen])
    recovered = pd.concat(pieces, ignore_index=True)
    recovered["time"] = pd.to_datetime(recovered.submited_datetime, format="mixed", utc=True).dt.floor("ms")
    recovered["numeric"] = pd.to_numeric(recovered.value, errors="raise")
    wide = recovered.pivot(index="time", columns="field_name", values="numeric")
    old = pd.read_csv(ROOT / "data/archive/iot_raw_readings_2026-03-28_to_2026-04-26.csv", dtype="string")
    old["time"] = pd.to_datetime(old.created_at, format="mixed", utc=True).dt.floor("ms")
    selected = old[pd.to_numeric(old.board_id).eq(36) & old.time.ge("2026-04-03") & old.time.lt("2026-04-04")].set_index("time")
    matched = selected[["PM2.5", "PM10"]].astype(float).join(wide, lsuffix="_archive", rsuffix="_recovered", how="inner")
    assert len(matched) == len(selected) == 2880
    for metric in ["PM2.5", "PM10"]:
        np.testing.assert_allclose(matched[f"{metric}_archive"], matched[f"{metric}_recovered"], rtol=0, atol=1e-10)
    return {"source": str(source.relative_to(ROOT)), "sha256": sha256(source), "utc_date": "2026-04-03",
            "matched_submissions": len(matched), "channels": ["PM2.5", "PM10"], "all_values_match": True,
            "interpretation": "independent export agrees with locally archived values; physical cause/calibration still unverified"}


def verify():
    protocol = json.loads((REPORT / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((REPORT / "manifest.json").read_text(encoding="utf-8"))
    for name, checksum in protocol["sources"].items():
        assert sha256(ROOT / name) == checksum, name
    for name, checksum in protocol["code_hashes"].items():
        assert sha256(ROOT / name) == checksum, name
    for name, checksum in manifest["outputs"].items():
        assert sha256(REPORT / name) == checksum, name
    if "verification_code_sha256" in manifest:
        assert sha256(Path(__file__)) == manifest["verification_code_sha256"]
    statistics = pd.read_csv(REPORT / "statistics.csv", dtype={"board_id": str})
    audit = pd.read_csv(REPORT / "source_audit.csv", dtype={"board_id": str})
    summaries = pd.read_csv(REPORT / "rule_summary.csv", dtype={"board_id": str})
    episodes = pd.read_csv(REPORT / "episodes.csv", dtype={"board_id": str})
    specifications = {spec["rule"]: spec for spec in protocol["rules"]}
    comparisons = 0
    raw_checks = 0
    for record in audit.to_dict("records"):
        dataset, board = record["dataset"], record["board_id"]
        window = protocol["recent_window_local"] if dataset == "recent" else protocol["older_context_window_local"]
        lower, upper = [pd.Timestamp(value).tz_convert("UTC") for value in window]
        if dataset == "recent":
            paths = [name for name in protocol["sources"] if f"node{board}_" in name]
        else:
            paths = [name for name in protocol["sources"] if name.startswith("data/archive/")]
        pieces = []
        for name in paths:
            source = pd.read_csv(ROOT / name, dtype="string")
            source["time"] = pd.to_datetime(source.created_at, format="mixed", utc=True)
            source_board = pd.to_numeric(source.board_id).astype(int)
            source = source.loc[source_board.eq(int(board)) & source.time.ge(lower) & source.time.lt(upper)]
            pieces.append(source)
        raw = pd.concat(pieces).drop_duplicates("time").sort_values("time").set_index("time")
        assert len(raw) == record["rows"]
        assert np.isclose(len(raw) / ((upper - lower).total_seconds() / 30), record["coverage"])
        context = pd.read_csv(REPORT / f"{dataset}_{board}_minute_context.csv.gz", index_col=0)
        context.index = pd.to_datetime(context.index, utc=True).tz_convert(protocol["timezone"])
        assert len(context) == int((upper-lower).total_seconds()/60)
        assert context.index[0] == lower.tz_convert(protocol["timezone"]) + pd.Timedelta(minutes=1)
        assert context.index[-1] == upper.tz_convert(protocol["timezone"])
        assert context.index.to_series().diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all()
        for metric in ["SEN_T", "BME_T", "SEN_H", "BME_H", "PM1", "PM2.5", "PM4", "PM10", "PRESS", "VOC", "NOx"]:
            values = pd.to_numeric(raw[metric], errors="coerce").astype(float)
            values = values.where(np.isfinite(values))
            if metric in ["SEN_T", "BME_T"]:
                values = values.where(values.between(-20, 80))
            elif metric in ["SEN_H", "BME_H"]:
                values = values.where(values.between(0, 100))
            elif metric.startswith("PM"):
                values = values.where(values.between(0, 1000))
            elif metric in ["VOC", "NOx"]:
                values = values.where(values.between(1, 500))
            else:
                values = values.where(values.between(850, 1100))
            expected = statistics[(statistics.dataset == dataset) & (statistics.board_id == board) & (statistics.metric == metric)].iloc[0]
            for label, number in [("valid_rows", values.count()), ("invalid_rows", values.isna().sum()), ("minimum", values.min()),
                                  ("median", values.median()), ("maximum", values.max()), ("p90", values.quantile(0.9))]:
                assert np.isclose(number, expected[label], equal_nan=True), (board, metric, label)
            aggregated = values.resample("1min", closed="left", label="right").mean()
            aggregated.index = aggregated.index.tz_convert(protocol["timezone"])
            aggregated = aggregated.reindex(context.index)
            if metric not in ["VOC", "NOx"]:
                np.testing.assert_allclose(aggregated.to_numpy(), context[metric].to_numpy(), rtol=0, atol=1e-10, equal_nan=True)
            raw_checks += 1
        periods = pd.Series("older_context", index=context.index)
        if dataset == "recent":
            cutoff = pd.Timestamp(protocol["development_end_exclusive_local"])
            periods = pd.Series(np.where(context.index <= cutoff, "development", "later_review"), index=context.index)
        for row in summaries[(summaries.dataset == dataset) & (summaries.board_id == board)].to_dict("records"):
            state = context[f"status_{row['rule']}"][periods.eq(row["period"])]
            assert state.dropna().isin([0, 1]).all()
            assert state.notna().sum() == row["eligible_minutes"]
            assert state.isna().sum() == row["unavailable_minutes"]
            assert state.eq(1).sum() == row["active_minutes"]
            active_dates = (state[state.eq(1)].index-pd.Timedelta(minutes=1)).normalize().nunique()
            assert active_dates == row["days_with_active_status"]
            matching = episodes[(episodes.dataset == dataset) & (episodes.board_id == board) & (episodes.rule == row["rule"]) & (episodes.period_at_confirmation == row["period"])]
            assert len(matching) == row["episode_confirmations"]
            comparisons += 1
        for row in episodes[(episodes.dataset == dataset) & (episodes.board_id == board)].to_dict("records"):
            start = pd.Timestamp(row["start_local"])
            confirmation = pd.Timestamp(row["confirmed_local"])
            end = pd.Timestamp(row["end_local_exclusive"])
            spec = specifications[row["rule"]]
            assert confirmation-start == pd.Timedelta(minutes=spec["dwell"]-1)
            assert confirmation <= end <= upper
            assert context.loc[confirmation, f"status_{row['rule']}"] == 1
            assert np.isclose((end-start).total_seconds()/60, row["observed_minutes"])
    protected_folder = ROOT / "models/occupancy_equal_blend_v1"
    protected_protocol = json.loads((protected_folder / "protocol.json").read_text(encoding="utf-8"))
    protected_manifest = json.loads((protected_folder / "manifest.json").read_text(encoding="utf-8"))
    for name, checksum in protected_protocol["source_hashes"].items():
        assert sha256(ROOT / name) == checksum, name
    for name, checksum in protected_manifest["outputs"].items():
        assert sha256(protected_folder / name) == checksum, name
    recovered = recovered_particle_crosscheck()
    receipt = json.loads((REPORT / "legacy_peak_crosscheck.json").read_text(encoding="utf-8"))
    assert recovered["sha256"] == receipt["sha256"]
    assert recovered["matched_submissions"] == receipt["matched_submissions"]
    assert recovered["all_values_match"] == receipt["all_values_match"]
    print(f"Verified {raw_checks} raw channel summaries, {comparisons} rule-period summaries, {len(episodes)} episodes and every saved non-gas minute mean.")
    print(f"Verified {len(protocol['sources'])} raw-source hashes, all review output hashes, and {len(protected_protocol['source_hashes'])+len(protected_manifest['outputs'])} pre-existing protected entries unchanged.")
    print(f"Verified all {recovered['matched_submissions']} April3 PM2.5/PM10 submission pairs against the separately recovered export.")


if __name__ == "__main__":
    verify()
