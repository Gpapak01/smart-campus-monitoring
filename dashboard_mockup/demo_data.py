from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from zoneinfo import ZoneInfo


DEMO_TIME = datetime(2026, 12, 7, 14, 30, tzinfo=ZoneInfo("Asia/Nicosia"))
PM25_DAILY_REFERENCE = 15
PM10_DAILY_REFERENCE = 45
PROFILES = {
    "Heating guide": (20.0, 24.0),
    "Cooling guide": (23.0, 26.0),
    "Guide not selected": None,
}
SCENARIOS = (
    "VOC response",
    "Typical conditions",
    "Warm room",
    "Cool room",
    "High humidity",
    "Particle rise",
    "24-hour particle elevation",
    "Stale readings",
    "Insufficient history",
)


@dataclass(frozen=True)
class DemoRoom:
    board_id: str
    name: str
    description: str
    temperature: float
    humidity: float
    voc: float
    nox: float
    pm25: float
    pm10: float
    pm25_24h: float | None
    pm10_24h: float | None
    observed_age_seconds: int = 30
    history_minutes: int = 1500
    coverage_24h: float = 99.0
    temperature_confirmed: bool = False
    humidity_confirmed: bool = False
    voc_active: bool = False
    particle_rise: bool = False
    voc_direction: str = "Little recent change"
    voc_forecast: float | None = None

    @property
    def stale(self) -> bool:
        return self.observed_age_seconds > 120

    @property
    def particle_history_ready(self) -> bool:
        return (
            self.history_minutes >= 1440
            and self.coverage_24h >= 95.0
            and self.pm25_24h is not None
            and self.pm10_24h is not None
        )


@dataclass(frozen=True)
class Condition:
    title: str
    value: str
    unit: str
    status: str
    tone: str
    description: str
    detail: str
    action: str = ""
    outlook: str = ""


def example_rooms() -> list[DemoRoom]:
    return [
        DemoRoom("0020", "Office", "Office / seated work", 23.2, 44.0, 104.0, 1.0, 1.8, 3.2, 1.4, 2.8),
        DemoRoom("0036", "Study Room", "Study / seated work", 22.8, 48.0, 106.0, 1.0, 2.4, 4.1, 2.1, 3.7),
    ]


def apply_scenario(room: DemoRoom, scenario: str) -> DemoRoom:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown preview scenario: {scenario}")
    if scenario == "VOC response":
        return replace(room, voc=186.0, voc_active=True, voc_direction="Decreasing", voc_forecast=162.0)
    if scenario == "Warm room":
        return replace(room, temperature=28.1, temperature_confirmed=True)
    if scenario == "Cool room":
        return replace(room, temperature=18.5, temperature_confirmed=True)
    if scenario == "High humidity":
        return replace(room, humidity=64.0, humidity_confirmed=True)
    if scenario == "Particle rise":
        return replace(room, pm25=28.0, pm10=42.0, particle_rise=True)
    if scenario == "24-hour particle elevation":
        return replace(room, pm25=7.0, pm10=12.0, pm25_24h=18.0, pm10_24h=48.0)
    if scenario == "Stale readings":
        return replace(room, observed_age_seconds=2700)
    if scenario == "Insufficient history":
        return replace(room, history_minutes=10, coverage_24h=0.0, pm25_24h=None, pm10_24h=None)
    return room


def build_conditions(room: DemoRoom, profile: str) -> dict[str, Condition]:
    if profile not in PROFILES:
        raise ValueError(f"Unknown temperature profile: {profile}")
    if room.stale:
        return {
            key: Condition(title, "—", unit, "Current state unavailable", "muted",
                           "The last observation is stale.",
                           "Last-known values are in the details, not shown as current.")
            for key, title, unit in (
                ("temperature", "Temperature", "°C"),
                ("humidity", "Humidity", "% RH"),
                ("particles", "Particles · PM2.5", "µg/m³"),
                ("voc", "VOC response", "index"),
            )
        }

    bounds = PROFILES[profile]
    temperature_status, temperature_tone = "Guide not selected", "muted"
    temperature_description = "Choose a heating or cooling guide to compare this reading."
    temperature_detail = "Air-temperature screening only; not a full comfort assessment."
    temperature_action = ""
    if bounds is not None:
        lower, upper = bounds
        temperature_detail = f"{profile}: {lower:g}–{upper:g} °C · provisional seated-work reference."
        if lower <= room.temperature <= upper:
            temperature_status, temperature_tone = "Within selected guide", "ok"
            temperature_description = "Inside the selected temperature band."
        else:
            below = room.temperature < lower
            temperature_status = "Below selected guide" if below else "Above selected guide"
            temperature_tone = ("cool" if below else "warm") if room.temperature_confirmed else "neutral"
            temperature_description = (
                "A sustained departure from the selected guide."
                if room.temperature_confirmed else "Outside the band now; sustained departure not confirmed."
            )
            if room.temperature_confirmed:
                temperature_action = "If persistent, review room settings or contact facilities."

    humidity_status, humidity_tone = "Within preferred target", "ok"
    humidity_description = "Inside the preferred 30–50% moisture-control target."
    humidity_action = ""
    if room.humidity < 30 or room.humidity > 60:
        humidity_status = "Low humidity" if room.humidity < 30 else "High humidity"
        humidity_tone = "attention" if room.humidity_confirmed else "neutral"
        humidity_description = (
            "Persistently below the monitoring band." if room.humidity < 30 else "Persistently above the monitoring band."
        ) if room.humidity_confirmed else "Outside the monitoring band; sustained condition not confirmed."
        if room.humidity_confirmed:
            humidity_action = "Review moisture sources and HVAC conditions; this is not mold detection."
    elif room.humidity > 50:
        humidity_status, humidity_tone = "Above preferred target", "neutral"
        humidity_description = "Still inside the broad 30–60% monitoring band; informational only."

    particle_status, particle_tone = "No sustained particle rise", "ok"
    particle_description = "Recent response and 24-hour context are separate checks."
    particle_action = ""
    if room.particle_rise:
        particle_status, particle_tone = "Sustained particle rise", "attention"
        particle_description = "A recent sustained rise; its source is not identified."
        particle_action = "Check possible sources and outdoor conditions before changing ventilation."
    if room.particle_history_ready:
        exceeds = room.pm25_24h > PM25_DAILY_REFERENCE or room.pm10_24h > PM10_DAILY_REFERENCE
        particle_detail = (
            f"24 h PM2.5: {room.pm25_24h:.1f} / reference 15 µg/m³ · "
            f"PM10: {room.pm10_24h:.1f} / reference 45 µg/m³."
        )
        if exceeds:
            particle_status, particle_tone = "24-hour estimate above reference", "attention"
            particle_description = "Long-window comparison, not an instantaneous alarm or compliance result."
            particle_action = "Review sustained particle conditions and possible sources."
    else:
        particle_detail = "24-hour assessment unavailable · insufficient covered history."
        if not room.particle_rise:
            particle_status, particle_tone = "24-hour context unavailable", "muted"

    voc_status = "Sustained relative response" if room.voc_active else "No sustained VOC response"
    voc_tone = "attention" if room.voc_active else "ok"
    voc_description = f"Measured direction: {room.voc_direction.lower()}."
    if not room.voc_active and room.voc > 150:
        voc_status, voc_tone = "Response not yet confirmed", "neutral"
    if room.history_minutes < 15:
        voc_status, voc_tone = "Response history unavailable", "muted"
        voc_description = "Current index is available; sustained-response context is incomplete."
    voc_outlook = ""
    if room.history_minutes < 31:
        voc_outlook = "Outlook unavailable · about 31 continuous minute bins are needed."
    elif room.voc_forecast is not None:
        future = room.voc_forecast
        future_state = "above the 150 response boundary" if future > 150 else "at or below the 150 response boundary"
        voc_outlook = f"Expected index: {future:.0f} · {future_state}."

    return {
        "temperature": Condition("Temperature", f"{room.temperature:.1f}", "°C", temperature_status,
                                 temperature_tone, temperature_description, temperature_detail, temperature_action),
        "humidity": Condition("Humidity", f"{room.humidity:.0f}", "% RH", humidity_status,
                              humidity_tone, humidity_description,
                              "Monitoring band 30–60% RH · preferred target 30–50% where feasible.", humidity_action),
        "particles": Condition("Particles · PM2.5", f"{room.pm25:.1f}", "µg/m³", particle_status,
                               particle_tone, particle_description, particle_detail, particle_action),
        "voc": Condition("VOC response", f"{room.voc:.0f}", "index", voc_status, voc_tone,
                         voc_description, "Relative to an adaptive reference · not a concentration or safety rating.",
                         "Check recent activities or sources; review ventilation where appropriate." if room.voc_active else "",
                         voc_outlook),
    }


def review_items(conditions: dict[str, Condition]) -> list[Condition]:
    return [condition for condition in conditions.values() if condition.tone in {"attention", "cool", "warm"}]
