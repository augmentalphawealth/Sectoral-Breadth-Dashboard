# scripts/03_run_eod_pipeline.py
# GitHub Actions EOD orchestration. All calculations and display-file creation
# happen here; Streamlit later reads only finished date snapshots.

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def run(script_name: str) -> None:
    script_path = ROOT / "scripts" / script_name
    if not script_path.is_file():
        raise FileNotFoundError(f"Pipeline script missing: {script_path}")
    print(f"\n========== RUNNING {script_name} ==========")
    subprocess.run([sys.executable, str(script_path)], check=True, cwd=ROOT)


def validate_outputs(expected_source_latest: pd.Timestamp | None = None) -> None:
    required_files = [
        PROCESSED / "stock_daily_features.parquet",
        PROCESSED / "basic_industry_daily_features.parquet",
        PROCESSED / "industry_daily_features.parquet",
        PROCESSED / "sector_daily_features.parquet",
        PROCESSED / "dashboard_basic_industry_history.parquet",
        PROCESSED / "dashboard_industry_history.parquet",
        PROCESSED / "dashboard_sector_history.parquet",
        PROCESSED / "dashboard_dates.parquet",
        PROCESSED / "dashboard_snapshots",
        PROCESSED / "dashboard_metadata.json",
    ]
    missing = [
        str(path.relative_to(ROOT))
        for path in required_files
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "EOD pipeline did not produce required outputs:\n" + "\n".join(missing)
        )

    dates = pd.read_parquet(PROCESSED / "dashboard_dates.parquet")
    if dates.empty or "date" not in dates.columns:
        raise ValueError("dashboard_dates.parquet is empty or missing the date column")
    dates["date"] = pd.to_datetime(dates["date"], errors="coerce").dt.normalize()
    dates = dates.dropna(subset=["date"])
    if dates.empty:
        raise ValueError("dashboard_dates.parquet contains no valid dates")

    latest = dates["date"].max()
    if expected_source_latest is not None and latest != expected_source_latest.normalize():
        raise ValueError(
            "Latest dashboard date does not match source prices: "
            f"dashboard={latest.date()}, source={expected_source_latest.date()}"
        )

    latest_key = latest.strftime("%Y-%m-%d")
    latest_snapshot = PROCESSED / "dashboard_snapshots" / latest_key
    expected_snapshot_files = [
        latest_snapshot / "basic_industry_snapshot.parquet",
        latest_snapshot / "industry_snapshot.parquet",
        latest_snapshot / "sector_snapshot.parquet",
        latest_snapshot / "stock_snapshot.parquet",
        latest_snapshot / "top_buy_candidates.parquet",
        latest_snapshot / "ipo_watchlist.parquet",
        latest_snapshot / "metadata.json",
    ]
    absent = [
        str(path.relative_to(ROOT))
        for path in expected_snapshot_files
        if not path.is_file() or path.stat().st_size == 0
    ]
    if absent:
        raise FileNotFoundError(
            "Latest date snapshot is incomplete: " + ", ".join(absent)
        )

    basic = pd.read_parquet(latest_snapshot / "basic_industry_snapshot.parquet")
    industry = pd.read_parquet(latest_snapshot / "industry_snapshot.parquet")
    sector = pd.read_parquet(latest_snapshot / "sector_snapshot.parquet")
    stock = pd.read_parquet(latest_snapshot / "stock_snapshot.parquet")
    if basic.empty or industry.empty or sector.empty or stock.empty:
        raise ValueError(f"Latest date snapshot contains an empty core table: {latest_key}")

    print("========== OUTPUT VALIDATION PASSED ==========")
    print(f"Available dashboard dates: {len(dates):,}")
    print(f"Latest snapshot: {latest_key}")
    print(f"Latest Basic Industry rows: {len(basic):,}")
    print(f"Latest Industry rows: {len(industry):,}")
    print(f"Latest Sector rows: {len(sector):,}")
    print(f"Latest stock rows: {len(stock):,}")


def main() -> None:
    print("========== EOD PIPELINE START ==========")
    # The price and classification inputs are prepared by the EOD workflow.
    run("01_build_group_features.py")
    run("12_build_dashboard_history.py")
    run("02_build_dashboard_tables.py")

    prices_file = PROCESSED / "prices.parquet"
    if not prices_file.is_file():
        raise FileNotFoundError(f"Prepared source price file is missing: {prices_file}")
    prices = pd.read_parquet(prices_file, columns=["date"])
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce").dt.normalize()
    prices = prices.dropna(subset=["date"])
    if prices.empty:
        raise ValueError("Prepared source price file contains no valid dates")

    expected_source_latest = prices["date"].max()
    validate_outputs(expected_source_latest=expected_source_latest)

    sync_path = PROCESSED / "last_sync.txt"
    timestamp = (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )
    sync_path.write_text(timestamp, encoding="utf-8")

    print("========== EOD PIPELINE COMPLETE ==========")
    print(f"Latest source market date: {expected_source_latest.date()}")
    print(f"Last sync written: {sync_path}")
    print(f"Timestamp UTC: {timestamp}")


if __name__ == "__main__":
    main()
