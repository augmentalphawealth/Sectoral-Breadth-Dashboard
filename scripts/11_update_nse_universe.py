# scripts/11_update_nse_universe.py
# Classification handoff: successful universe updates trigger the ISIN-verified
# classification pipeline; non-EQ series are excluded from EQ coverage/retry queues.
# Daily NSE universe refresh only.
# This script preserves valid existing classifications and adds newly detected
# NSE EQ listings as PENDING. Dedicated BSE/Yahoo scripts classify them later.

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MASTER_FILE = PROCESSED / "nse_mainboard_master_bse_classified.parquet"

NSE_MASTER_FILE = PROCESSED / "nse_mainboard_master.parquet"

MASTER_COLUMNS = [
    "symbol",
    "company_name",
    "series",
    "isin",
    "listing_date",
    "sector",
    "industry",
    "basic_industry",
    "classification_status",
    "classification_source",
    "classification_failure_reason",
    "yahoo_ticker",
    "yahoo_sector",
    "yahoo_industry",
    "yahoo_quote_type",
    "yahoo_attempted",
    "yahoo_failure_reason",
    "fallback_bse_attempted",
    "last_classification_attempt_utc",
    "bse_attempt_count",
    "bse_last_attempt_utc",
    "bse_code",
    "fallback_bse_attempt_count",
    "fallback_bse_last_attempt_utc",
    "yahoo_attempt_count",
    "yahoo_last_attempt_utc",
    "face_value",
    "master_downloaded_at_utc",
]


def clean(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def clean_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def load_latest_nse_eq_master() -> pd.DataFrame:
    """Use the official NSE EQUITY_L.csv already downloaded by workflow step 05."""
    if not NSE_MASTER_FILE.is_file():
        raise FileNotFoundError(
            f"Missing freshly downloaded NSE equity master: {NSE_MASTER_FILE}. "
            "Run scripts/05_download_nse_master.py first."
        )

    frame = pd.read_parquet(NSE_MASTER_FILE)
    required = ["symbol", "company_name", "series", "isin", "listing_date"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Official NSE equity master is missing columns: {missing}")

    for column in ["symbol", "company_name", "series", "isin"]:
        frame[column] = clean_series(frame[column])

    frame["listing_date"] = pd.to_datetime(frame["listing_date"], errors="coerce")
    frame = frame[
        frame["series"].eq("EQ")
        & frame["symbol"].ne("")
        & frame["isin"].ne("")
    ].copy()
    frame = frame.drop_duplicates(subset=["isin"], keep="last")
    frame = frame.sort_values(["symbol", "series", "isin"]).reset_index(drop=True)

    if len(frame) < 1000:
        raise ValueError(
            "Official NSE EQ master is unexpectedly small; refusing to modify "
            f"the classified universe ({len(frame):,} EQ records)."
        )

    print(f"Official NSE EQ master rows: {len(frame):,}")
    if "master_downloaded_at_utc" in frame.columns and not frame.empty:
        stamps = clean_series(frame["master_downloaded_at_utc"])
        latest_stamp = stamps[stamps.ne("")]
        if not latest_stamp.empty:
            print(f"Official NSE master downloaded at: {latest_stamp.iloc[-1]}")
    return frame


def ensure_master_schema(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()

    for column in MASTER_COLUMNS:
        if column not in data.columns:
            data[column] = ""

    for column in [
        "symbol",
        "company_name",
        "series",
        "isin",
        "sector",
        "industry",
        "basic_industry",
        "classification_status",
        "classification_source",
        "classification_failure_reason",
        "yahoo_ticker",
        "yahoo_sector",
        "yahoo_industry",
        "yahoo_quote_type",
        "yahoo_attempted",
        "yahoo_failure_reason",
        "fallback_bse_attempted",
        "last_classification_attempt_utc",
    ]:
        data[column] = clean_series(data[column])

    data["listing_date"] = pd.to_datetime(data["listing_date"], errors="coerce")
    for column in ["bse_attempt_count", "fallback_bse_attempt_count", "yahoo_attempt_count"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0).astype(int)
    return data


def is_complete_classification(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["sector"].ne("")
        & frame["industry"].ne("")
        & frame["basic_industry"].ne("")
    )


def main() -> None:
    print("========== NSE UNIVERSE UPDATE START ==========")

    if not MASTER_FILE.exists():
        raise FileNotFoundError(
            f"Missing classified master file: {MASTER_FILE}. "
            "Run scripts/05_download_nse_master.py and the mapping pipeline first."
        )

    current = ensure_master_schema(pd.read_parquet(MASTER_FILE))
    current = current[(current["isin"] != "") & (current["symbol"] != "")].copy()

    latest = load_latest_nse_eq_master()
    print(f"Existing classified-master rows: {len(current):,}")

    current_isins = set(current["isin"])
    new_rows = latest[~latest["isin"].isin(current_isins)].copy()

    # Existing securities may have changed NSE trading symbol or company name.
    # Refresh only identity fields; retain all established mapping/classification.
    latest_lookup = latest.set_index("isin")
    matching_isins = current["isin"].isin(latest_lookup.index)
    matching_rows = current.loc[matching_isins, "isin"]
    for column in ["symbol", "company_name", "series", "listing_date"]:
        mapped = matching_rows.map(latest_lookup[column])
        valid_indices = mapped.index[mapped.notna()]
        current.loc[valid_indices, column] = mapped.loc[valid_indices].values

    now_text = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    if not new_rows.empty:
        for column in MASTER_COLUMNS:
            if column not in new_rows.columns:
                new_rows[column] = ""
        new_rows["listing_date"] = pd.to_datetime(new_rows["listing_date"], errors="coerce")
        new_rows["classification_status"] = "PENDING"
        new_rows["classification_source"] = ""
        new_rows["classification_failure_reason"] = "New NSE listing awaiting classification"
        new_rows["last_classification_attempt_utc"] = ""
        for column in ["bse_attempt_count", "fallback_bse_attempt_count", "yahoo_attempt_count"]:
            new_rows[column] = 0
        print(f"New NSE listings added as PENDING: {len(new_rows):,}")
    else:
        print("No new NSE EQ listings detected.")

    all_columns = list(dict.fromkeys([*current.columns, *new_rows.columns, *MASTER_COLUMNS]))
    for column in all_columns:
        if column not in current.columns:
            current[column] = ""
        if column not in new_rows.columns:
            new_rows[column] = ""
    updated = pd.concat([current[all_columns], new_rows[all_columns]], ignore_index=True)
    updated = updated.drop_duplicates(subset=["isin"], keep="last")
    updated = ensure_master_schema(updated)

    # Do not overwrite established classifications or existing retry states.
    # Only blank statuses are initialized from the verified hierarchy fields.
    complete = is_complete_classification(updated)
    blank_status = updated["classification_status"].eq("")
    incomplete = ~complete
    updated.loc[blank_status & complete, "classification_status"] = "CLASSIFIED"
    updated.loc[blank_status & incomplete, "classification_status"] = "PENDING"
    # Preserve existing retry states and attempt counters. Only blank statuses are initialized above.

    updated = updated.sort_values(["symbol", "series", "isin"]).reset_index(drop=True)
    MASTER_FILE.parent.mkdir(parents=True, exist_ok=True)
    updated.to_parquet(MASTER_FILE, index=False)

    pending = int(updated["classification_status"].eq("PENDING").sum())
    review = int(updated["classification_status"].eq("REVIEW_REQUIRED").sum())
    complete_count = int(is_complete_classification(updated).sum())

    print("========== NSE UNIVERSE UPDATE COMPLETE ==========")
    print(f"Master rows: {len(updated):,}")
    print(f"Complete Sector/Industry/Basic Industry mappings: {complete_count:,}")
    print(f"Pending new mappings: {pending:,}")
    print(f"Incomplete mappings requiring review/retry: {review:,}")
    print(f"Updated: {MASTER_FILE}")
    print(f"Run timestamp: {now_text}")


if __name__ == "__main__":
    main()
