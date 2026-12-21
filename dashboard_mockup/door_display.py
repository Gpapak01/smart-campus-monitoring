from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class DoorDisplay:
    timestamp: datetime
    state: str
    pending: bool = False


def update_door(previous, packet):
    if not packet or packet["delivery_kind"] != "live" or not packet["source_timestamp_utc"]:
        return None
    state = next((row["state"] for row in packet["rows"] if row["key"] == "door_E2"), None)
    if state not in ("Open", "Closed"):
        return None
    timestamp = datetime.fromisoformat(packet["source_timestamp_utc"])
    if previous is None:
        return DoorDisplay(timestamp, state)
    elapsed = (timestamp - previous.timestamp).total_seconds()
    if elapsed <= 0:
        return previous
    if state != previous.state and (not previous.pending or elapsed >= 95):
        return DoorDisplay(timestamp, previous.state, True)
    return DoorDisplay(timestamp, state)
