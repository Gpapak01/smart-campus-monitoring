import argparse
import bisect
import csv
import hashlib
import html
import itertools
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from download_experiment_data import SENSOR_FIELDS


ROOT = Path(__file__).resolve().parent
LOCAL_ZONE = ZoneInfo("Asia/Nicosia")


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parse_time(value):
    if not value:
        return None
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.utcoffset() is None:
        raise ValueError("Every recorded timestamp must include its timezone.")
    return timestamp.astimezone(timezone.utc)


def format_time(timestamp):
    return timestamp.isoformat().replace("+00:00", "Z") if timestamp else ""


def load_readings():
    records = {}
    sources = []
    for manifest_path in sorted((ROOT / "data/raw").glob("node0036_experiments_*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["status"] != "complete" or manifest["board_id"] != "0036":
            continue
        if manifest["channel_id"] != 123:
            raise ValueError(f"Unexpected channel in {manifest_path.name}.")
        csv_path = manifest_path.parent / manifest["csv_file"]
        if checksum(csv_path) != manifest["csv_sha256"]:
            raise ValueError(f"CSV checksum mismatch: {csv_path}")
        count = 0
        with csv_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                count += 1
                timestamp = parse_time(row["created_at"])
                if int(row["ID"]) != 36:
                    raise ValueError("Unexpected board ID in archived experiment data.")
                values = tuple(row[field] for field in SENSOR_FIELDS)
                if timestamp in records and records[timestamp] != values:
                    raise ValueError(f"Conflicting archived feeds at {timestamp}.")
                records[timestamp] = values
        if count != manifest["row_count"]:
            raise ValueError(f"Row count mismatch: {csv_path}")
        sources.append({"csv": csv_path.relative_to(ROOT).as_posix(), "sha256": manifest["csv_sha256"]})
    if not records:
        raise ValueError("No complete board 0036 snapshots were found.")
    sequences = defaultdict(list)
    for timestamp, values in records.items():
        sequences[(timestamp.date().isoformat(), int(values[0]))].append(timestamp)
    return sorted(records), records, sequences, sources


def audit_events(path, records, sequences):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        events = list(csv.DictReader(handle))
    if len({event["event_id"] for event in events}) != len(events):
        raise ValueError("Duplicate event IDs in event_log.csv.")
    for event in events:
        if event["board_id"] != "0036" or event["door_state_after"] not in {"open", "closed"}:
            raise ValueError(f"Invalid board/door annotation for {event['event_id']}.")
        if int(event["occupancy_count_after"]) < 0:
            raise ValueError("Occupancy counts cannot be negative.")
        anchor = parse_time(event["recorded_at_utc"])
        matches = sequences.get((event["experiment_date"], int(event["seq"])), []) if event["seq"] else []
        if event["seq"]:
            if len(matches) > 1:
                raise ValueError(f"Ambiguous sequence within a day for {event['event_id']}.")
            if matches and anchor and matches[0] != anchor:
                raise ValueError(f"Timestamp/sequence mismatch for {event['event_id']}.")
            if matches:
                status = "matched_exact" if anchor else "matched_sequence_only"
                anchor = matches[0]
            else:
                status = "unavailable"
        else:
            status = "approximate_anchor"
        if anchor and anchor.date().isoformat() != event["experiment_date"]:
            raise ValueError(f"Event date does not match UTC anchor: {event['event_id']}")
        if status.startswith("matched") and int(records[anchor][0]) != int(event["seq"]):
            raise ValueError("Sequence validation failed.")
        earliest = parse_time(event["earliest_event_utc"]) or anchor
        latest = parse_time(event["latest_event_utc"]) or anchor
        if earliest and latest and earliest > latest:
            raise ValueError("Invalid event uncertainty bounds.")
        event.update({
            "anchor_utc": format_time(anchor),
            "anchor_local": anchor.astimezone(LOCAL_ZONE).isoformat() if anchor else "",
            "source_match": status,
            "lower_bound_utc": format_time(earliest),
            "upper_bound_utc": format_time(latest),
        })
    return events


def count_rows(timestamps, start, end):
    if not start or not end or start >= end:
        return 0
    return bisect.bisect_left(timestamps, end) - bisect.bisect_left(timestamps, start)


def build_intervals(events, timestamps):
    intervals = []
    open_ends = []
    for day, day_events in itertools.groupby(events, key=lambda event: event["experiment_date"]):
        day_events = list(day_events)
        for before, after in zip(day_events, day_events[1:]):
            if before["event_type"] == "exit":
                continue
            start = parse_time(before["upper_bound_utc"])
            end = parse_time(after["lower_bound_utc"])
            if start and end and start >= end:
                raise ValueError(f"Non-increasing interval: {before['event_id']} / {after['event_id']}")
            rows = count_rows(timestamps, start, end)
            timing_ok = all(event["timing_confidence"] != "approximate" for event in (before, after))
            anchors_matched = all(event["source_match"].startswith("matched") for event in (before, after))
            occupancy_ok = rows > 0 and timing_ok and anchors_matched and before["occupancy_confidence"] == "high"
            door_ok = rows > 0 and timing_ok and anchors_matched and before["door_confidence"] == "high"
            notes = []
            if not timing_ok:
                notes.append("Approximate boundary: exclude from primary model evaluation.")
            if before["door_confidence"] != "high":
                notes.append("Door state requires confirmation; occupancy can be assessed separately.")
            if after["timing_confidence"] == "late_bounded":
                notes.append("End censored at earliest possible departure; uncertain region excluded.")
            if not rows:
                notes.append("No archived readings; preserve annotation as unavailable.")
            intervals.append({
                "interval_id": f"I{len(intervals) + 1:03d}",
                "experiment_date": day,
                "board_id": "0036",
                "start_event_id": before["event_id"],
                "end_event_id": after["event_id"],
                "start_anchor_utc": before["anchor_utc"],
                "end_anchor_utc": after["anchor_utc"],
                "start_utc": format_time(start),
                "end_utc_exclusive": format_time(end),
                "start_local": start.astimezone(LOCAL_ZONE).isoformat() if start else "",
                "end_local_exclusive": end.astimezone(LOCAL_ZONE).isoformat() if end else "",
                "occupancy_count": int(before["occupancy_count_after"]),
                "occupancy_state": "occupied" if int(before["occupancy_count_after"]) else "empty",
                "door_state": before["door_state_after"],
                "occupancy_confidence": before["occupancy_confidence"],
                "door_confidence": before["door_confidence"],
                "timing_review": "anchored_or_bounded" if timing_ok else "approximate",
                "duration_minutes": round((end - start).total_seconds() / 60, 4) if start and end else "",
                "sensor_rows": rows,
                "occupancy_candidate": occupancy_ok,
                "door_candidate": door_ok,
                "preview_2min_trim_rows": count_rows(timestamps, start + timedelta(minutes=2), end - timedelta(minutes=2)) if start and end else 0,
                "preview_5min_trim_rows": count_rows(timestamps, start + timedelta(minutes=5), end - timedelta(minutes=5)) if start and end else 0,
                "notes": " ".join(notes),
            })
        if day_events[-1]["event_type"] != "exit":
            open_ends.append({"date": day, "event_id": day_events[-1]["event_id"], "reason": "No closing event recorded; no interval is extended beyond this event."})
    return intervals, open_ends


def summarize(intervals):
    groups = defaultdict(list)
    for interval in intervals:
        if interval["occupancy_candidate"]:
            groups[("occupancy", interval["occupancy_state"])].append(interval)
        if interval["door_candidate"]:
            groups[("door", interval["door_state"])].append(interval)
        if interval["occupancy_candidate"] and interval["door_candidate"]:
            groups[("joint", f"{interval['occupancy_state']}/{interval['door_state']}")].append(interval)
    return [{
        "target": target,
        "state": state,
        "intervals": len(items),
        "experiment_days": len({item["experiment_date"] for item in items}),
        "duration_minutes": round(sum(item["duration_minutes"] for item in items), 3),
        "sensor_rows": sum(item["sensor_rows"] for item in items),
        "preview_2min_trim_rows": sum(item["preview_2min_trim_rows"] for item in items),
        "preview_5min_trim_rows": sum(item["preview_5min_trim_rows"] for item in items),
    } for (target, state), items in sorted(groups.items())]


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def html_table(rows, columns):
    header = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(row.get(key, '')))}</td>" for key, _ in columns) + "</tr>"
        for row in rows
    )
    return f"<div class='scroll'><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>"


def write_review(path, intervals, summary, events, open_ends):
    summary_table = html_table(summary, [
        ("target", "Target"), ("state", "State"), ("intervals", "Intervals"),
        ("experiment_days", "Days"), ("duration_minutes", "Minutes"), ("sensor_rows", "Readings"),
        ("preview_2min_trim_rows", "After 2 min each end"), ("preview_5min_trim_rows", "After 5 min each end"),
    ])
    interval_table = html_table(intervals, [
        ("interval_id", "Interval"), ("start_local", "Start: Cyprus time"), ("end_local_exclusive", "End: Cyprus time"),
        ("occupancy_count", "People"), ("door_state", "Door"), ("duration_minutes", "Minutes"),
        ("sensor_rows", "Readings"), ("occupancy_candidate", "Occupancy candidate"), ("door_candidate", "Door candidate"),
        ("notes", "Review notes"),
    ])
    unresolved = [event for event in events if event["source_match"] == "unavailable" or event["timing_confidence"] in {"approximate", "late_bounded"} or event["door_confidence"] != "high"]
    review_table = html_table(unresolved, [
        ("event_id", "Event"), ("experiment_date", "Date"), ("seq", "Sequence"),
        ("source_match", "Data match"), ("timing_confidence", "Time confidence"), ("notes", "Source notes"),
    ])
    ending_text = " ".join(f"{item['date']} ({item['event_id']}): {item['reason']}" for item in open_ends)
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Experiment label review</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;margin:32px;color:#172235;background:#f5f7fa}}main{{max-width:1500px;margin:auto}}h1,h2{{color:#183d69}}section{{background:white;border:1px solid #dce3ec;border-radius:10px;padding:20px;margin:20px 0}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #dce3ec;padding:8px;text-align:left;vertical-align:top}}th{{background:#eaf1f8}}tr:nth-child(even){{background:#f8fafc}}.scroll{{overflow:auto}}.notice{{border-left:4px solid #d18c16;padding:10px 16px;background:#fff8e6}}@media print{{body{{margin:8px;background:white}}section{{break-inside:auto}}}}</style>
</head><body><main><h1>Board 0036: experiment label review</h1>
<p>Prepared from the November 30 PDF, earlier clarifications, and verified local snapshots. These are manual annotations for review; no model has been trained.</p>
<section><h2>How to read this report</h2><p>Each interval describes the state after one recorded action and before the next. Readings at the ending boundary belong to the next interval. Times below use Asia/Nicosia and include the appropriate UTC offset.</p>
<p>Only intervals bracketed by recorded actions are included. Final departures do not label later unobserved hours as empty, and states do not carry across experiment days. People counts are the recorded counts, not predictions.</p>
<p class="notice">Candidate means sufficiently anchored and reported with high confidence for later analysis. It does not mean validated training data. Sensor validity and response delay still need checks. The trimming columns are sensitivity previews; no transition buffer has been applied.</p></section>
<section><h2>Available states and class balance</h2>{summary_table}<p>Rows in the occupancy, door, and joint sections describe overlapping data for different targets; do not add them together. Minutes measure labeled elapsed time and readings are correlated samples. Compare the number of independent experiment days as well.</p></section>
<section><h2>Intervals</h2>{interval_table}</section>
<section><h2>Missing or uncertain events</h2>{review_table}<p>{html.escape(ending_text)}</p></section>
<section><h2>Next step</h2><p>Review the labels, inspect sensor values around transitions, and choose a documented treatment of uncertain/transition periods before fitting classifiers. Keep whole days separate during model evaluation.</p></section>
</main></body></html>
"""
    with path.open("x", encoding="utf-8") as handle:
        handle.write(document)


def main():
    parser = argparse.ArgumentParser(description="Build a versioned review of manual occupancy and door labels.")
    parser.add_argument("--version", default="v1")
    arguments = parser.parse_args()
    if not re.fullmatch(r"v[1-9][0-9]*", arguments.version):
        parser.error("--version must be v1, v2, etc.")
    destination = ROOT / "data/events" / f"prepared_{arguments.version}"
    if destination.exists():
        parser.error(f"Output already exists: {destination}. Use a new version.")
    timestamps, records, sequences, sources = load_readings()
    event_path = ROOT / "data/events/event_log.csv"
    events = audit_events(event_path, records, sequences)
    intervals, open_ends = build_intervals(events, timestamps)
    summary = summarize(intervals)
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / "event_audit.csv", events)
    write_csv(destination / "intervals.csv", intervals)
    write_csv(destination / "state_summary.csv", summary)
    write_review(destination / "label_review.html", intervals, summary, events, open_ends)
    manifest = {
        "created_at_utc": format_time(datetime.now(timezone.utc)),
        "status": "draft_labels_for_review",
        "event_log_sha256": checksum(event_path),
        "source_pdf_sha256": checksum(ROOT / "data/events/READING_NOTES_11_30.pdf"),
        "script_sha256": checksum(Path(__file__)),
        "reading_sources": sources,
        "unique_archived_readings": len(records),
        "event_count": len(events),
        "matched_events": sum(event["source_match"].startswith("matched") for event in events),
        "unavailable_events": sum(event["source_match"] == "unavailable" for event in events),
        "approximate_events": sum(event["timing_confidence"] == "approximate" for event in events),
        "interval_count": len(intervals),
        "intervals_with_data": sum(interval["sensor_rows"] > 0 for interval in intervals),
        "experiment_days_with_data": len({interval["experiment_date"] for interval in intervals if interval["sensor_rows"] > 0}),
        "transition_buffer_applied": False,
        "unbounded_final_states": open_ends,
        "outputs": {name: checksum(destination / name) for name in ["event_audit.csv", "intervals.csv", "state_summary.csv", "label_review.html"]},
    }
    with (destination / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print(f"Saved label review: {(destination / 'label_review.html').relative_to(ROOT)}")
    print(f"Events: {len(events)} | matched: {manifest['matched_events']} | unavailable: {manifest['unavailable_events']}")
    print(f"Intervals: {len(intervals)} | with data: {manifest['intervals_with_data']} | days: {manifest['experiment_days_with_data']}")
    for item in summary:
        print(f"  {item['target']}: {item['state']} | {item['duration_minutes']} min | {item['sensor_rows']} readings | {item['experiment_days']} days")


if __name__ == "__main__":
    main()
