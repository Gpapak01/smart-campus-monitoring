import argparse
import csv
import hashlib
import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parent
BASE_URL = "https://kiosapps.ucy.ac.cy/kiosiot/channels/feed.json/"
BOARD_ID = "0036"
CHANNEL_ID = 123
CHANNELS = {
    "0036": {"channel_id": 123, "channel_name": "NODE 36"},
    "0020": {"channel_id": 124, "channel_name": "20"},
}
SENSOR_FIELDS = [
    "SEQ", "ID", "PM1", "PM2.5", "PM4", "PM10", "VOC", "NOx",
    "SEN_T", "SEN_H", "BME_T", "BME_H", "PRESS", "AX", "AY", "AZ", "BATT",
]


def read_key(board_id=BOARD_ID):
    settings = {}
    for line in (ROOT / "KIOS_KEYS.local.env").read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            name, value = stripped.split("=", 1)
            settings[name.strip()] = value.strip().strip("\"").strip("'")
    variable_name = f"KIOS_NODE_{board_id}_READ_KEY"
    key = settings.get(variable_name)
    if not key:
        raise ValueError(f"{variable_name} is missing from KIOS_KEYS.local.env.")
    return key


def make_session():
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    retries = Retry(
        total=2,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def fetch_day(session, key, start, end):
    try:
        response = session.get(
            BASE_URL,
            params={"api_key": key, "start": start.isoformat(), "end": end.isoformat()},
            timeout=(10, 60),
        )
    except requests.RequestException as error:
        raise RuntimeError(f"Network request failed for {start}: {type(error).__name__}") from None
    if response.status_code != 200:
        raise RuntimeError(f"KIOS returned HTTP {response.status_code} for {start}.")
    try:
        return response.json()
    except ValueError:
        raise ValueError(f"KIOS returned invalid JSON for {start}.") from None


def validate_day(payload, start, end, board_id=BOARD_ID, channel_id=CHANNEL_ID):
    if not isinstance(payload, dict) or not isinstance(payload.get("feeds"), list):
        raise ValueError(f"Unexpected KIOS response structure for {start}.")
    channel = payload.get("channel", {})
    if not isinstance(channel, dict) or str(channel.get("id")) != str(channel_id):
        raise ValueError(f"Unexpected KIOS channel for {start}; expected {channel_id}.")
    feeds = payload["feeds"]
    if len(feeds) >= 8000:
        raise ValueError(f"{start} reached the API limit; completeness cannot be assumed.")
    lower = datetime.combine(start, time.min, tzinfo=timezone.utc)
    upper = datetime.combine(end, time.min, tzinfo=timezone.utc)
    rows = []
    boundary_rows = 0
    for feed in feeds:
        if not isinstance(feed, dict) or any(field not in feed for field in ["created_at", *SENSOR_FIELDS]):
            raise ValueError(f"A feed on {start} is missing expected telemetry fields.")
        try:
            timestamp = datetime.fromisoformat(str(feed["created_at"]).replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"Invalid timestamp in a feed on {start}.") from None
        if timestamp.utcoffset() is None:
            raise ValueError(f"Timestamp without timezone on {start}.")
        if not lower <= timestamp <= upper:
            raise ValueError(f"Date filtering failed for {start}; KIOS returned other dates.")
        try:
            board = int(feed["ID"])
        except (TypeError, ValueError):
            raise ValueError(f"Invalid board ID on {start}.") from None
        if board != int(board_id):
            raise ValueError(f"Unexpected board ID on {start}; expected {board_id}.")
        if timestamp == upper:
            boundary_rows += 1
        else:
            rows.append(feed)
    return rows, {
        "date_utc": start.isoformat(),
        "returned_rows": len(feeds),
        "retained_rows": len(rows),
        "end_boundary_rows_excluded": boundary_rows,
        "first_timestamp": min((row["created_at"] for row in rows), default=None),
        "last_timestamp": max((row["created_at"] for row in rows), default=None),
    }


def write_json(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    today_utc = datetime.now(timezone.utc).date()
    parser = argparse.ArgumentParser(description="Archive a working KIOS board to a new dated snapshot.")
    parser.add_argument("--board", choices=CHANNELS, default=BOARD_ID)
    parser.add_argument("--start", type=date.fromisoformat, default=today_utc - timedelta(days=31))
    parser.add_argument("--end", type=date.fromisoformat, default=today_utc + timedelta(days=1), help="Exclusive end date (UTC).")
    parser.add_argument("--check-only", action="store_true", help="Validate responses without saving files.")
    arguments = parser.parse_args()
    if arguments.start >= arguments.end:
        parser.error("--start must be before --end.")
    started = datetime.now(timezone.utc)
    board_id = arguments.board
    channel = CHANNELS[board_id]
    channel_id = channel["channel_id"]
    snapshot = None
    manifest = {
        "status": "in_progress",
        "board_id": board_id,
        "channel_id": channel_id,
        "source_endpoint": BASE_URL,
        "start_date_utc": arguments.start.isoformat(),
        "end_date_utc_exclusive": arguments.end.isoformat(),
        "download_started_at_utc": started.isoformat(),
        "includes_current_or_future_day": arguments.end > started.date(),
        "notes": "Current-day data is a partial snapshot; experiment notes supply labels separately.",
        "days": [],
    }
    try:
        key = read_key(board_id)
        if not arguments.check_only:
            name = (
                f"node{board_id}_experiments_{arguments.start}_to_{arguments.end - timedelta(days=1)}"
                f"_download_{started.strftime('%Y%m%dT%H%M%S%fZ')}"
            )
            snapshot = ROOT / "data" / "raw" / name
            snapshot.mkdir(parents=True, exist_ok=False)
            print(f"Snapshot: {snapshot.relative_to(ROOT)}", flush=True)
        all_rows = []
        current = arguments.start
        with make_session() as session:
            while current < arguments.end:
                following = current + timedelta(days=1)
                print(f"Fetching {current} ...", flush=True)
                payload = fetch_day(session, key, current, following)
                raw_path = None
                if snapshot is not None:
                    raw_path = snapshot / f"{current}.json"
                    write_json(raw_path, payload)
                rows, summary = validate_day(payload, current, following, board_id, channel_id)
                if raw_path is not None:
                    summary["raw_file"] = raw_path.name
                    summary["sha256"] = sha256(raw_path)
                manifest["days"].append(summary)
                all_rows.extend(rows)
                print(f"  {len(rows)} rows | {summary['first_timestamp']} -> {summary['last_timestamp']}", flush=True)
                current = following
        if arguments.check_only:
            print(f"Validated {len(all_rows)} feeds across {len(manifest['days'])} day(s); no files written.")
            return 0
        if not all_rows:
            raise ValueError("No feeds were returned; no combined CSV was created.")
        unique_rows = {}
        for row in all_rows:
            unique_rows.setdefault(json.dumps(row, sort_keys=True), row)
        rows = sorted(unique_rows.values(), key=lambda row: datetime.fromisoformat(row["created_at"].replace("Z", "+00:00")))
        extra_fields = sorted(set().union(*(row.keys() for row in rows)) - {"created_at", *SENSOR_FIELDS})
        fieldnames = ["created_at", *SENSOR_FIELDS, *extra_fields, "channel_name", "board_id"]
        csv_path = snapshot / "readings.csv"
        with csv_path.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, "channel_name": channel["channel_name"], "board_id": board_id})
        manifest.update({
            "status": "complete",
            "row_count": len(rows),
            "exact_duplicates_removed": len(all_rows) - len(rows),
            "first_timestamp": rows[0]["created_at"],
            "last_timestamp": rows[-1]["created_at"],
            "csv_file": csv_path.name,
            "csv_sha256": sha256(csv_path),
            "download_completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "empty_response_dates": [day["date_utc"] for day in manifest["days"] if not day["retained_rows"]],
        })
        write_json(snapshot / "manifest.json", manifest)
        print(f"Saved {len(rows)} rows to {csv_path.relative_to(ROOT)}", flush=True)
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Download stopped: {error}", file=sys.stderr, flush=True)
        if snapshot is not None:
            manifest.update({"status": "failed", "error": str(error)})
            manifest_path = snapshot / "manifest.json"
            if not manifest_path.exists():
                write_json(manifest_path, manifest)
            print(f"Already downloaded daily JSON files remain in {snapshot.relative_to(ROOT)}.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
