"""Reconstructed December scoring for Section 5.4. Reads saved predictions, never fits models."""

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean


SESSIONS = {
    "17 morning": ("20261217T072428", 9),
    "17 evening": ("20261217T184120", 4),
    "18 morning": ("20261218T084039", 9),
    "18 afternoon": ("20261218T144155", 8),
    "18 evening": ("20261218T185439", 7),
}


@dataclass(frozen=True)
class Reading:
    source: datetime
    issued: datetime
    door: str
    occupancy: str
    states: dict[str, str]


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def intervals(session, observations):
    if len(observations) != SESSIONS[session][1]:
        raise ValueError(f"Unexpected observation count for {session}")
    for index, (before, after) in enumerate(zip(observations, observations[1:])):
        start = datetime.fromisoformat(before["observed_at_utc"])
        end = datetime.fromisoformat(after["observed_at_utc"])
        if end <= start:
            raise ValueError("Observations must be in time order")
        if session == "18 morning" and index == 1:
            continue
        if session == "18 afternoon" and index == 1:
            end -= timedelta(minutes=1)
        if session != "18 evening" and not after["previous_states_held_until_this_observation"]:
            continue
        occupancy = "Empty" if session == "18 evening" and index == 2 else before["occupancy"]
        yield start, end, before["door"], occupancy


def select_rows(packets, blocks):
    readings = []
    latest = {}
    for packet in packets:
        source = datetime.fromisoformat(packet["source_timestamp_utc"])
        issued = datetime.fromisoformat(packet["issued_at_utc"])
        if packet["delivery_kind"] != "live" or not 0 <= (issued - source).total_seconds() <= 90:
            continue
        latest[issued] = max(source, latest.get(issued, source))
        for start, end, door, occupancy in blocks:
            if start <= source < end:
                states = {row["key"]: row["state"] for row in packet["rows"]}
                readings.append(Reading(source, issued, door, occupancy, states))
                break
    readings.sort(key=lambda row: (row.issued, row.source))
    updates = [row for row in readings if latest[row.issued] == row.source]
    return readings, updates


def load_session(root, session):
    prefix, _ = SESSIONS[session]
    matches = list(root.glob(f"node0036_{prefix}Z_*"))
    if len(matches) != 1:
        raise ValueError(f"Expected one recording for {session} in {root}")
    folder = matches[0]
    blocks = list(intervals(session, records(folder / "observations.jsonl")))
    readings, updates = select_rows(records(folder / "predictions.jsonl"), blocks)
    if not updates:
        raise ValueError(f"No eligible updates for {session}")
    return blocks, readings, updates


def recalls(rows, predictions, task):
    labels = ("Open", "Closed") if task == "door" else ("Occupied", "Empty")
    counts = dict.fromkeys(labels, 0)
    hits = dict.fromkeys(labels, 0)
    for row, prediction in zip(rows, predictions, strict=True):
        truth = getattr(row, task)
        if truth in labels and prediction in labels:
            counts[truth] += 1
            hits[truth] += prediction == truth
    rates = {label: 100 * hits[label] / counts[label] for label in labels if counts[label]}
    if len(rates) == 2:
        rates["BA"] = mean(rates.values())
    return rates


def replay(updates, model, confirmations):
    displayed = None
    previous = None
    streak = 0
    states = []
    for row in updates:
        prediction = row.states[model]
        if prediction not in ("Open", "Closed"):
            raise ValueError(f"Unavailable prediction in {model} replay")
        if previous is not None and (row.source - previous).total_seconds() >= 95:
            streak = 0
        if displayed is None or prediction == displayed:
            displayed = prediction
            streak = 0
        else:
            streak += 1
            if streak >= confirmations:
                displayed = prediction
                streak = 0
        states.append(displayed)
        previous = row.source
    return states


def first_matches(blocks, updates, states):
    for before, after in zip(blocks, blocks[1:]):
        start, _, door, _ = after
        if before[1] != start or before[2] == door:
            continue
        end = next((block[0] for block in blocks if block[0] > start and block[2] != door), blocks[-1][1])
        first = next((row for row, state in zip(updates, states)
                      if start <= row.issued < end and state == door), None)
        yield door, start, first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Private live_validation directory for 17–18 December 2026")
    args = parser.parse_args()
    totals = {count: [] for count in (1, 2, 3)}
    for session in SESSIONS:
        try:
            blocks, readings, updates = load_session(args.root, session)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"\n{session}: {len(readings)} readings, {len(updates)} updates")
        for model in sorted(readings[0].states):
            task = model.split("_")[0]
            rates = recalls(readings, [row.states[model] for row in readings], task)
            print(model, " ".join(f"{key}={value:.3f}%" for key, value in rates.items()))
        for model, rules in (("door_E", (1, 2, 3)), ("door_E17", (1,)), ("door_E2", (1, 2))):
            if model not in updates[0].states:
                continue
            for count in rules:
                states = replay(updates, model, count)
                accuracy = recalls(updates, states, "door")["BA"]
                switches = sum(left != right for left, right in zip(states, states[1:]))
                print(f"{model} x{count}: BA={accuracy:.2f}%, switches={switches}")
                if model == "door_E":
                    totals[count].append((accuracy, switches))
                if session in ("18 afternoon", "18 evening"):
                    for door, start, first in first_matches(blocks, updates, states):
                        result = "none"
                        if first:
                            result = f"{(first.issued - start).total_seconds():.1f}s"
                            if first.source < start:
                                result += " (reading predates change)"
                        print(f"  First matching issue after {door}: {result}")
    for count, values in totals.items():
        scores, changes = zip(*values)
        print(f"E x{count}: mean BA={mean(scores):.2f}%, total switches={sum(changes)}")


if __name__ == "__main__":
    main()
