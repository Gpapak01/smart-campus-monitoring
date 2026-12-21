from pathlib import Path

import pandas as pd


RAW_FILE = Path("data/raw/iot_raw_readings.csv")
CLEAN_FILE = Path("data/clean/iot_clean_readings.csv")
RESAMPLED_FILE = Path("data/clean/iot_1min_readings.csv")
GAPS_FILE = Path("data/quality/gaps.csv")
DAILY_COUNTS_FILE = Path("data/quality/daily_counts.csv")

LOCAL_TIMEZONE = "Asia/Nicosia"
EXPECTED_SAMPLE_SECONDS = 30
EXPECTED_DAILY_ROWS = int(24 * 60 * 60 / EXPECTED_SAMPLE_SECONDS)
GAP_THRESHOLD_SECONDS = 45

NUMERIC_COLUMNS = [
    "SEQ",
    "ID",
    "PM1",
    "PM2.5",
    "PM4",
    "PM10",
    "VOC",
    "NOx",
    "SEN_T",
    "SEN_H",
    "BME_T",
    "BME_H",
    "PRESS",
    "AX",
    "AY",
    "AZ",
    "BATT",
]

RESAMPLE_NUMERIC_COLUMNS = [
    "PM1",
    "PM2.5",
    "PM4",
    "PM10",
    "VOC",
    "NOx",
    "SEN_T",
    "SEN_H",
    "BME_T",
    "BME_H",
    "PRESS",
    "AX",
    "AY",
    "AZ",
    "battery_percent",
]


def normalize_board_id(value):
    if pd.isna(value):
        return pd.NA

    text = str(value).strip()
    if not text:
        return pd.NA

    try:
        return f"{int(float(text)):04d}"
    except ValueError:
        return text.zfill(4)


def load_raw_data():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Missing raw file: {RAW_FILE}")

    df = pd.read_csv(RAW_FILE, dtype={"board_id": "string", "ID": "string"})

    df["timestamp_utc"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp_utc"])

    df["board_id"] = df["board_id"].map(normalize_board_id)
    df["device_id"] = df["ID"].map(normalize_board_id)

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.drop_duplicates(subset=["board_id", "timestamp_utc"])
    df = df.sort_values(["board_id", "timestamp_utc"]).reset_index(drop=True)

    return df


def apply_validity_rules(df):
    pm_columns = ["PM1", "PM2.5", "PM4", "PM10"]
    for column in pm_columns:
        df.loc[df[column] < 0, column] = pd.NA

    for column in ["VOC", "NOx"]:
        df.loc[df[column] < 0, column] = pd.NA

    for column in ["SEN_H", "BME_H"]:
        df.loc[~df[column].between(0, 100), column] = pd.NA

    for column in ["SEN_T", "BME_T"]:
        df.loc[~df[column].between(-20, 80), column] = pd.NA

    df.loc[~df["PRESS"].between(850, 1100), "PRESS"] = pd.NA

    df["on_usb"] = df["BATT"] == -1
    df["battery_percent"] = df["BATT"].where(df["BATT"].between(0, 100), pd.NA)

    df["timestamp_local"] = df["timestamp_utc"].dt.tz_convert(LOCAL_TIMEZONE)
    df["date_utc"] = df["timestamp_utc"].dt.date
    df["date_local"] = df["timestamp_local"].dt.date
    df["hour_local"] = df["timestamp_local"].dt.hour
    df["weekday_local"] = df["timestamp_local"].dt.day_name()

    return df


def build_daily_counts(df):
    daily = (
        df.groupby(["board_id", "date_utc"], as_index=False)
        .agg(
            rows=("timestamp_utc", "size"),
            first_timestamp=("timestamp_utc", "min"),
            last_timestamp=("timestamp_utc", "max"),
        )
        .sort_values(["board_id", "date_utc"])
    )
    daily["expected_rows"] = EXPECTED_DAILY_ROWS
    daily["coverage_ratio"] = (daily["rows"] / daily["expected_rows"]).clip(upper=1)
    return daily


def detect_gaps(df):
    gap_frames = []

    for board_id, group in df.groupby("board_id", sort=True):
        timestamps = group["timestamp_utc"].sort_values()
        delta_seconds = timestamps.diff().dt.total_seconds()
        gaps = group.loc[delta_seconds > GAP_THRESHOLD_SECONDS, ["board_id", "channel_name", "timestamp_utc"]].copy()

        if gaps.empty:
            continue

        gaps["gap_end"] = gaps["timestamp_utc"]
        gaps["gap_start"] = gaps["gap_end"] - pd.to_timedelta(delta_seconds[delta_seconds > GAP_THRESHOLD_SECONDS], unit="s")
        gaps["duration_seconds"] = delta_seconds[delta_seconds > GAP_THRESHOLD_SECONDS].to_numpy()
        gaps["estimated_missing_rows"] = (gaps["duration_seconds"] / EXPECTED_SAMPLE_SECONDS).round().astype(int) - 1
        gaps = gaps.drop(columns=["timestamp_utc"])
        gap_frames.append(gaps)

    if not gap_frames:
        return pd.DataFrame(
            columns=[
                "board_id",
                "channel_name",
                "gap_start",
                "gap_end",
                "duration_seconds",
                "estimated_missing_rows",
            ]
        )

    return pd.concat(gap_frames, ignore_index=True).sort_values(["board_id", "gap_start"])


def build_resampled_1min(df):
    frames = []

    for board_id, group in df.groupby("board_id", sort=True):
        group = group.sort_values("timestamp_utc").set_index("timestamp_utc")
        channel_name = group["channel_name"].dropna().iloc[0]

        resampled = group[RESAMPLE_NUMERIC_COLUMNS].resample("1min").mean()
        resampled["sample_count"] = group["PM2.5"].resample("1min").count()
        resampled["board_id"] = board_id
        resampled["channel_name"] = channel_name
        frames.append(resampled.reset_index())

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    result["timestamp_local"] = result["timestamp_utc"].dt.tz_convert(LOCAL_TIMEZONE)
    result["date_utc"] = result["timestamp_utc"].dt.date
    result["date_local"] = result["timestamp_local"].dt.date
    result["hour_local"] = result["timestamp_local"].dt.hour
    return result.sort_values(["board_id", "timestamp_utc"])


def main():
    df = load_raw_data()
    df = apply_validity_rules(df)

    daily_counts = build_daily_counts(df)
    gaps = detect_gaps(df)
    resampled = build_resampled_1min(df)

    CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    GAPS_FILE.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(CLEAN_FILE, index=False)
    resampled.to_csv(RESAMPLED_FILE, index=False)
    gaps.to_csv(GAPS_FILE, index=False)
    daily_counts.to_csv(DAILY_COUNTS_FILE, index=False)

    print(f"Saved {CLEAN_FILE} rows={len(df)}")
    print(f"Saved {RESAMPLED_FILE} rows={len(resampled)}")
    print(f"Saved {GAPS_FILE} rows={len(gaps)}")
    print(f"Saved {DAILY_COUNTS_FILE} rows={len(daily_counts)}")
    print()
    print("Rows per board:")
    print(df.groupby("board_id").size())
    print()
    print("Lowest daily coverage:")
    print(daily_counts.sort_values("coverage_ratio").head(10).to_string(index=False))


if __name__ == "__main__":
    main()
