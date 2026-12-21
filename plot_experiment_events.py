import argparse
import html
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from matplotlib.patches import Patch
from plotly.subplots import make_subplots

from download_experiment_data import SENSOR_FIELDS
from prepare_experiment_labels import LOCAL_ZONE, ROOT, checksum


PANELS = [
    ("VOC index", [("VOC", "VOC", "#7c3aed")]),
    ("Temperature (°C)", [("BME_T", "BME", "#dc2626"), ("SEN_T", "SEN55", "#ea580c")]),
    ("Humidity (%RH)", [("BME_H", "BME", "#0284c7"), ("SEN_H", "SEN55", "#14b8a6")]),
    ("Particles (µg/m³)", [("PM2.5", "PM2.5", "#475569"), ("PM10", "PM10", "#db2777")]),
]
STATE_COLORS = {"occupied": "#86efac", "empty": "#a5b4fc", "open": "#fbbf24", "closed": "#93c5fd"}


def local_naive(timestamp):
    return timestamp.tz_convert(LOCAL_ZONE).tz_localize(None)


def load_inputs(label_directory):
    manifest = json.loads((label_directory / "manifest.json").read_text(encoding="utf-8"))
    for name in ["event_audit.csv", "intervals.csv"]:
        if checksum(label_directory / name) != manifest["outputs"][name]:
            raise ValueError(f"Label artifact checksum mismatch: {name}")
    frames = []
    for source in manifest["reading_sources"]:
        path = ROOT / source["csv"]
        if checksum(path) != source["sha256"]:
            raise ValueError(f"Reading checksum mismatch: {path}")
        frames.append(pd.read_csv(path, usecols=["created_at", *SENSOR_FIELDS], dtype="string"))
    readings = pd.concat(frames, ignore_index=True).drop_duplicates()
    if readings["created_at"].duplicated().any():
        raise ValueError("Conflicting values across overlapping source snapshots.")
    readings["timestamp_utc"] = pd.to_datetime(readings["created_at"], format="mixed", utc=True)
    readings = readings.sort_values("timestamp_utc").reset_index(drop=True)
    for column in SENSOR_FIELDS:
        readings[column] = pd.to_numeric(readings[column], errors="coerce")
    events = pd.read_csv(label_directory / "event_audit.csv", dtype="string", keep_default_na=False)
    intervals = pd.read_csv(label_directory / "intervals.csv", dtype="string", keep_default_na=False)
    return manifest, readings, events, intervals


def prepare_day(day, readings, events, intervals):
    day_events = events[(events["experiment_date"] == day) & events["source_match"].str.startswith("matched")].copy()
    if day_events.empty:
        raise ValueError(f"No matched events on {day}.")
    day_events["time"] = pd.to_datetime(day_events["anchor_utc"], format="mixed", utc=True)
    day_events = day_events.sort_values("time")
    lower = day_events["time"].min() - timedelta(minutes=30)
    upper = day_events["time"].max() + timedelta(minutes=30)
    frame = readings[(readings["timestamp_utc"] >= lower) & (readings["timestamp_utc"] <= upper)].copy()
    frame["timestamp_local"] = frame["timestamp_utc"].dt.tz_convert(LOCAL_ZONE)
    frame["segment"] = frame["timestamp_utc"].diff().dt.total_seconds().gt(45).cumsum()
    frame["occupancy_label"] = "unknown"
    frame["door_label"] = "unknown"
    spans = []
    for interval in intervals[intervals["experiment_date"] == day].to_dict("records"):
        if not interval["start_utc"] or not interval["end_utc_exclusive"]:
            continue
        start = pd.Timestamp(interval["start_utc"])
        end = pd.Timestamp(interval["end_utc_exclusive"])
        mask = (frame["timestamp_utc"] >= start) & (frame["timestamp_utc"] < end)
        frame.loc[mask, "occupancy_label"] = interval["occupancy_state"]
        frame.loc[mask, "door_label"] = interval["door_state"]
        spans.append({**interval, "start": start, "end": end})
    return frame, day_events, spans, lower, upper


def plot_png(day, frame, events, spans, lower, upper, path):
    figure, axes = plt.subplots(
        6, 1, figsize=(15, 12), sharex=True,
        gridspec_kw={"height_ratios": [0.5, 0.5, 2, 2, 2, 2]},
    )
    for axis, target, title in zip(axes[:2], ["occupancy_state", "door_state"], ["Occupancy", "Door"]):
        axis.set_facecolor("#e2e8f0")
        axis.set_ylim(0, 1)
        axis.set_yticks([])
        axis.set_ylabel(title, rotation=0, ha="right", va="center", labelpad=12)
        for span in spans:
            axis.axvspan(span["start"], span["end"], color=STATE_COLORS[span[target]], linewidth=0)
            if (span["end"] - span["start"]).total_seconds() >= 15 * 60:
                axis.text(span["start"] + (span["end"] - span["start"]) / 2, 0.5, span[target], ha="center", va="center", fontsize=9)
    for axis, (title, series) in zip(axes[2:], PANELS):
        for column, label, color in series:
            for segment_number, (_, segment) in enumerate(frame.groupby("segment", sort=False)):
                axis.plot(segment["timestamp_utc"], segment[column], color=color, linewidth=1.25, label=label if segment_number == 0 else None)
        for event in events.to_dict("records"):
            axis.axvline(event["time"], color="#64748b", linestyle="--", linewidth=0.8, alpha=0.55)
        axis.set_ylabel(title)
        axis.grid(alpha=0.15)
        axis.legend(loc="upper right", fontsize=9)
    axes[-1].set_xlim(lower, upper)
    axes[-1].xaxis.set_major_locator(mdates.MinuteLocator(interval=30, tz=LOCAL_ZONE))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=LOCAL_ZONE))
    axes[-1].set_xlabel("Cyprus local time (Asia/Nicosia). Dashed lines: recorded action anchors.")
    handles = [Patch(color=color, label=label) for label, color in STATE_COLORS.items()]
    handles.append(Patch(color="#e2e8f0", label="unknown / not labeled"))
    figure.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.955), frameon=False)
    figure.suptitle(f"Board 0036 — {day}: sensor readings and manual labels", fontsize=16, y=0.992)
    figure.text(0.5, 0.014, "Raw 30-second feeds; no smoothing or interpolation. Labels describe recorded states, not model predictions.", ha="center", fontsize=10)
    figure.tight_layout(rect=(0, 0.035, 1, 0.93))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_interactive(day, frame, events, spans, lower, upper):
    figure = make_subplots(rows=6, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=[0.06, 0.06, 0.22, 0.22, 0.22, 0.22])
    for row, target, title in [(1, "occupancy_state", "Occupancy"), (2, "door_state", "Door")]:
        figure.add_shape(type="rect", x0=local_naive(lower), x1=local_naive(upper), y0=0, y1=1, fillcolor="#e2e8f0", line_width=0, row=row, col=1)
        for span in spans:
            figure.add_shape(type="rect", x0=local_naive(span["start"]), x1=local_naive(span["end"]), y0=0, y1=1, fillcolor=STATE_COLORS[span[target]], line_width=0, row=row, col=1)
            middle = local_naive(span["start"] + (span["end"] - span["start"]) / 2)
            text = f"{span['interval_id']}: {span[target]}<br>People: {span['occupancy_count']}<br>{span['notes']}"
            figure.add_trace(go.Scatter(x=[middle], y=[0.5], mode="markers", marker={"size":12, "color":STATE_COLORS[span[target]]}, hovertext=[text], hoverinfo="text", showlegend=False), row=row, col=1)
        figure.update_yaxes(range=[0,1], showticklabels=False, title_text=title, row=row, col=1)
    for row, (title, series) in enumerate(PANELS, 3):
        for column, label, color in series:
            for segment_number, (_, segment) in enumerate(frame.groupby("segment", sort=False)):
                figure.add_trace(go.Scatter(
                    x=segment["timestamp_local"].dt.tz_localize(None), y=segment[column], mode="lines",
                    name=f"{title}: {label}", line={"color":color, "width":1.5},
                    legendgroup=column, showlegend=segment_number == 0,
                    customdata=segment["SEQ"].astype(str),
                    hovertemplate=f"{label}: %{{y}}<br>Local time: %{{x|%H:%M:%S}}<br>SEQ: %{{customdata}}<extra></extra>",
                ), row=row, col=1)
        for event in events.to_dict("records"):
            figure.add_shape(type="line", x0=local_naive(event["time"]), x1=local_naive(event["time"]), y0=0, y1=1, yref=f"y{row} domain", line={"color":"#64748b", "dash":"dash", "width":1}, row=row, col=1)
        figure.update_yaxes(title_text=title, row=row, col=1)
    figure.update_xaxes(range=[local_naive(lower), local_naive(upper)], tickformat="%H:%M")
    figure.update_xaxes(title_text="Cyprus local time — zoom or hover to inspect readings", row=6, col=1)
    figure.update_layout(title=f"Board 0036: {day}", template="plotly_white", height=1050, margin={"l":90,"r":35,"t":75,"b":70}, hovermode="x unified", legend={"orientation":"h","y":-0.12})
    return figure


def event_comparisons(frame, events, window_minutes):
    comparisons = []
    metric_columns = [column for _, series in PANELS for column, _, _ in series]
    for event in events.to_dict("records"):
        anchor = event["time"]
        before = frame[(frame["timestamp_utc"] >= anchor - timedelta(minutes=window_minutes)) & (frame["timestamp_utc"] < anchor)]
        after = frame[(frame["timestamp_utc"] >= anchor) & (frame["timestamp_utc"] < anchor + timedelta(minutes=window_minutes))]
        for column in metric_columns:
            before_median = before[column].median()
            after_median = after[column].median()
            comparisons.append({
                "date": event["experiment_date"], "event_id":event["event_id"], "event_type":event["event_type"],
                "anchor_utc":event["anchor_utc"], "anchor_local":event["anchor_local"], "seq":event["seq"],
                "metric":column, "window_minutes_each_side":window_minutes,
                "before_samples":int(before[column].count()), "after_samples":int(after[column].count()),
                "before_occupancy_states":";".join(sorted(before["occupancy_label"].unique())),
                "after_occupancy_states":";".join(sorted(after["occupancy_label"].unique())),
                "before_door_states":";".join(sorted(before["door_label"].unique())),
                "after_door_states":";".join(sorted(after["door_label"].unique())),
                "before_median":before_median, "after_median":after_median,
                "median_change":after_median-before_median,
            })
    return comparisons


def write_report(path, sections):
    document = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Annotated experiment plots</title>
<style>body{font:15px/1.5 system-ui,sans-serif;margin:24px;background:#f4f7fb;color:#172235}main{max-width:1450px;margin:auto}section{background:white;border:1px solid #dce3ec;border-radius:10px;padding:20px;margin:24px 0}table{border-collapse:collapse;width:100%;font-size:13px}th,td{border:1px solid #dce3ec;padding:7px;text-align:left;vertical-align:top}th{background:#edf3fa}a{color:#164e9c}.scroll{overflow:auto}.key{display:inline-block;padding:3px 10px;margin:3px;border-radius:4px}.note{background:#fff8e6;padding:12px;border-left:4px solid #c38a16}</style></head><body><main>
<h1>Experiments: sensor readings with your labels</h1>
<p>The two colored strips show recorded occupancy and door state. The lines below show actual sensor readings. Gray strip areas mean unknown, and dashed vertical lines show the recorded action anchors. These are annotations, not predictions.</p>
<p>Times use Cyprus local time. November 2, 3 and 25 were selected because they include controlled absences with the door open. This is a descriptive review, not a held-out evaluation or a measurement of classifier accuracy.</p>
<p class="note">There is no smoothing or interpolation. Lines break at upload gaps longer than 45 seconds. The 30-minute context before/after each session remains unlabeled unless explicitly covered by your notes. An action anchor is a reading timestamp, so physical event timing has sampling-scale uncertainty.</p>
"""
    for state, color in STATE_COLORS.items():
        document += f"<span class='key' style='background:{color}'>{state}</span>"
    document += "<span class='key' style='background:#e2e8f0'>unknown</span>"
    for number, section in enumerate(sections):
        document += f"<section><h2>{section['day']}</h2><p><a href='{html.escape(section['png'])}'>Open/export PNG figure</a></p>"
        document += section["figure"].to_html(full_html=False, include_plotlyjs=True if number == 0 else False, config={"displaylogo":False,"responsive":True})
        table = section["events"][["event_id","anchor_local","event_type","seq","occupancy_count_after","door_state_after","notes"]].copy()
        table.columns = ["Event", "Cyprus local time", "Recorded action", "SEQ", "People after", "Door after", "Notes"]
        document += "<h3>Actions shown above</h3><div class='scroll'>" + table.to_html(index=False, escape=True) + "</div></section>"
    document += "<section><h2>How to use this</h2><p>Compare readings before and after an action, and check whether a similar response appears on another day. A shift may also be caused by ventilation, HVAC or unrelated activity. A graph alone does not establish the cause or prove predictive performance.</p><p>The companion event_window_summary.csv gives medians from equal five-minute windows before and after each action. It is a descriptive comparison only: after-event values must never become inputs for a live prediction made at the event time. Mixed/unknown labels in either window are explicitly recorded.</p><p>Next: freeze a set of test days and prepare past-only sensor features for the first model comparison.</p></section></main></body></html>"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(document)


def main():
    parser = argparse.ArgumentParser(description="Plot readings with draft occupancy and door annotations.")
    parser.add_argument("--label-version", default="v1")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--dates", nargs="+", default=["2026-11-02", "2026-11-03", "2026-11-25"])
    arguments = parser.parse_args()
    for version in [arguments.label_version, arguments.version]:
        if not version.startswith("v") or not version[1:].isdigit() or int(version[1:]) < 1:
            parser.error("Versions must be v1, v2, etc.")
    dates = sorted({datetime.fromisoformat(day).date().isoformat() for day in arguments.dates})
    label_directory = ROOT / "data/events" / f"prepared_{arguments.label_version}"
    destination = ROOT / "reports/figures" / f"experiments_{arguments.version}"
    if destination.exists():
        parser.error(f"Output exists: {destination}. Choose a new --version.")
    labels_manifest, readings, events, intervals = load_inputs(label_directory)
    destination.mkdir(parents=True, exist_ok=False)
    sections = []
    comparisons = []
    quality = []
    plotted = []
    for day in dates:
        frame, day_events, spans, lower, upper = prepare_day(day, readings, events, intervals)
        png_name = f"annotated_{day}.png"
        plot_png(day, frame, day_events, spans, lower, upper, destination / png_name)
        sections.append({"day":day, "png":png_name, "figure":plot_interactive(day, frame, day_events, spans, lower, upper), "events":day_events})
        comparisons.extend(event_comparisons(frame, day_events, 5))
        plotted.append(frame.drop(columns="segment"))
        quality.append({
            "date":day, "plotted_rows":len(frame), "events":len(day_events),
            "known_occupancy_rows":int(frame["occupancy_label"].ne("unknown").sum()),
            "known_door_rows":int(frame["door_label"].ne("unknown").sum()),
            "numeric_missing_cells":int(frame[SENSOR_FIELDS].isna().sum().sum()),
            "gaps_over_45_seconds":int(frame["timestamp_utc"].diff().dt.total_seconds().gt(45).sum()),
            "all_sen55_fields_zero_rows":int(frame[["PM1","PM2.5","PM4","PM10","VOC","NOx","SEN_T","SEN_H"]].eq(0).all(axis=1).sum()),
        })
        print(f"Plotted {day}: {len(frame)} readings, {len(day_events)} events.", flush=True)
    pd.DataFrame(comparisons).to_csv(destination / "event_window_summary.csv", index=False, mode="x")
    pd.DataFrame(quality).to_csv(destination / "plot_quality.csv", index=False, mode="x")
    pd.concat(plotted, ignore_index=True).to_csv(destination / "plotted_readings.csv", index=False, mode="x")
    write_report(destination / "index.html", sections)
    manifest = {
        "created_at_utc":datetime.now(timezone.utc).isoformat(),
        "label_manifest":(label_directory / "manifest.json").relative_to(ROOT).as_posix(),
        "label_manifest_sha256":checksum(label_directory / "manifest.json"),
        "source_pdf_sha256":labels_manifest["source_pdf_sha256"],
        "script_sha256":checksum(Path(__file__)),
        "dates":dates, "purpose":"descriptive_label_review", "models_trained":False,
        "smoothing":False, "interpolation":False,
        "reading_sources":labels_manifest["reading_sources"],
        "outputs":{path.name:checksum(path) for path in destination.iterdir() if path.is_file()},
    }
    with (destination / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print(f"Open {(destination / 'index.html').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
