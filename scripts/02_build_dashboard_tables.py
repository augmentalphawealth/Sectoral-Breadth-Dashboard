# scripts/02_build_dashboard_tables.py
# Builds compact date snapshots for Basic Industry, Industry, Sector and stocks.

from __future__ import annotations

import filecmp
import json
from pathlib import Path

import pandas as pd

from utils import p, read_parquet_safe

MAX_PER_INDUSTRY = 4
TOP_BUY_COUNT = 20
IPO_COUNT = 15
SNAPSHOT_ROOT_NAME = "dashboard_snapshots"


def require_columns(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def write_parquet_if_changed(frame: pd.DataFrame, path: Path) -> bool:
    """Write a snapshot only when its bytes differ, avoiding unchanged Git churn."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    if path.exists() and filecmp.cmp(temporary, path, shallow=False):
        temporary.unlink()
        return False
    temporary.replace(path)
    return True


def write_text_if_changed(path: Path, content: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return True


def clean_group(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    frame[column] = frame[column].fillna("Unclassified").astype(str).str.strip().replace("", "Unclassified")
    return frame


def prepare(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    data = frame.copy()
    require_columns(data, ["date"], label)
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    data = data.dropna(subset=["date"]).copy()
    return data


def prepare_stock(stock: pd.DataFrame) -> pd.DataFrame:
    data = prepare(stock, "Stock feature file")
    required = ["symbol", "sector", "industry", "basic_industry", "established_buy_setup", "ipo_buy_setup"]
    require_columns(data, required, "Stock feature file")
    data["symbol"] = data["symbol"].fillna("").astype(str).str.strip()
    data = data[data["symbol"] != ""].drop_duplicates(["date", "symbol"], keep="last")
    for column in ["sector", "industry", "basic_industry"]:
        data = clean_group(data, column)
    for column in ["established_buy_setup", "ipo_buy_setup"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0).astype(int)
    return data


def add_priority(stock: pd.DataFrame) -> pd.DataFrame:
    data = stock.copy()
    def numeric(column: str) -> pd.Series:
        if column in data.columns:
            return pd.to_numeric(data[column], errors="coerce")
        return pd.Series(0.0, index=data.index)
    def pct_rank(values: pd.Series, ascending: bool) -> pd.Series:
        return values.rank(pct=True, ascending=ascending, na_option="keep").fillna(0.0) * 100.0
    data["buy_priority_score"] = (
        0.30 * pct_rank(numeric("tight_3d_range"), False)
        + 0.25 * pct_rank(numeric("vol_ratio_50"), False)
        + 0.20 * pct_rank(numeric("gain_6m"), True)
        + 0.15 * pct_rank(numeric("up_down_ratio"), True)
        + 0.10 * pct_rank(numeric("stock_strength_score"), True)
    ).round(1)
    return data


def build_snapshot(date: pd.Timestamp, basic: pd.DataFrame, industry: pd.DataFrame, sector: pd.DataFrame, stock: pd.DataFrame, root: Path) -> dict:
    key = date.strftime("%Y-%m-%d")
    folder = root / key
    folder.mkdir(parents=True, exist_ok=True)

    basic_day = basic[basic["date"] == date].copy()
    industry_day = industry[industry["date"] == date].copy()
    sector_day = sector[sector["date"] == date].copy()
    stock_day = stock[stock["date"] == date].copy()

    sort_columns = ["leadership_score", "actionability_score"]
    if all(column in basic_day.columns for column in sort_columns):
        basic_day = basic_day.sort_values(sort_columns, ascending=[False, False])
    if all(column in industry_day.columns for column in sort_columns):
        industry_day = industry_day.sort_values(sort_columns, ascending=[False, False])
    if all(column in sector_day.columns for column in sort_columns):
        sector_day = sector_day.sort_values(sort_columns, ascending=[False, False])

    stock_day = add_priority(stock_day)
    stock_day = stock_day.sort_values("buy_priority_score", ascending=False)

    write_parquet_if_changed(basic_day, folder / "basic_industry_snapshot.parquet")
    write_parquet_if_changed(industry_day, folder / "industry_snapshot.parquet")
    write_parquet_if_changed(sector_day, folder / "sector_snapshot.parquet")
    write_parquet_if_changed(stock_day, folder / "stock_snapshot.parquet")

    buy = stock_day[stock_day["established_buy_setup"] == 1].copy()
    buy["_industry_rank"] = buy.groupby("basic_industry").cumcount()
    buy = buy[buy["_industry_rank"] < MAX_PER_INDUSTRY].drop(columns="_industry_rank").head(TOP_BUY_COUNT)
    ipo = stock_day[stock_day["ipo_buy_setup"] == 1].copy().head(IPO_COUNT)
    write_parquet_if_changed(buy, folder / "top_buy_candidates.parquet")
    write_parquet_if_changed(ipo, folder / "ipo_watchlist.parquet")

    metadata = {
        "date": key,
        "basic_industry_rows": int(len(basic_day)),
        "industry_rows": int(len(industry_day)),
        "sector_rows": int(len(sector_day)),
        "stock_rows": int(len(stock_day)),
        "top_buy_rows": int(len(buy)),
        "ipo_rows": int(len(ipo)),
    }
    write_text_if_changed(folder / "metadata.json", json.dumps(metadata, indent=2) + "\n")
    return metadata


def main() -> None:
    processed = p("data", "processed")
    basic = prepare(read_parquet_safe(processed / "basic_industry_daily_features.parquet"), "Basic Industry feature file")
    industry = prepare(read_parquet_safe(processed / "industry_daily_features.parquet"), "Industry feature file")
    sector = prepare(read_parquet_safe(processed / "sector_daily_features.parquet"), "Sector feature file")
    stock = prepare_stock(read_parquet_safe(processed / "stock_daily_features.parquet"))

    for frame, column in [(basic, "basic_industry"), (industry, "industry"), (sector, "sector")]:
        require_columns(frame, [column, "leadership_score", "members"], f"{column} feature file")
        clean_group(frame, column)

    common_dates = sorted(set(basic["date"]) & set(industry["date"]) & set(sector["date"]) & set(stock["date"]))
    if not common_dates:
        raise ValueError("No common dates across Basic Industry, Industry, Sector and Stock features")

    snapshot_root = processed / SNAPSHOT_ROOT_NAME
    snapshot_root.mkdir(parents=True, exist_ok=True)
    # Preserve all previously published historical snapshots. A missing date in
    # a partial rebuild must never delete an existing dated snapshot directory.
    metadata = [
        build_snapshot(pd.Timestamp(date), basic, industry, sector, stock, snapshot_root)
        for date in common_dates
    ]
    new_dates = pd.DataFrame(metadata)
    require_columns(new_dates, ["date"], "New dashboard date index")
    new_dates["date"] = pd.to_datetime(
        new_dates["date"], errors="coerce"
    ).dt.normalize()
    new_dates = new_dates.dropna(subset=["date"]).copy()
    dates_file = processed / "dashboard_dates.parquet"

    if dates_file.exists():
        previous_dates = pd.read_parquet(dates_file)
        require_columns(previous_dates, ["date"], "Existing dashboard date index")
        previous_dates["date"] = pd.to_datetime(
            previous_dates["date"], errors="coerce"
        ).dt.normalize()
        previous_dates = previous_dates.dropna(subset=["date"]).copy()
        dates = pd.concat([previous_dates, new_dates], ignore_index=True, sort=False)
        dates = (
            dates.drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )
    else:
        dates = new_dates.sort_values("date").reset_index(drop=True)

    write_parquet_if_changed(dates, dates_file)

    latest = pd.Timestamp(common_dates[-1])
    summary = {
        "latest_date": latest.strftime("%Y-%m-%d"),
        "dates": int(len(dates)),
        "sector_snapshots": int(
            sum(
                1
                for date in dates["date"]
                if (snapshot_root / pd.Timestamp(date).strftime("%Y-%m-%d") / "sector_snapshot.parquet").is_file()
            )
        ),
    }
    write_text_if_changed(
        processed / "dashboard_snapshot_metadata.json",
        json.dumps(summary, indent=2) + "\n",
    )
    print(f"dashboard snapshots ready: {len(common_dates):,} dates through {latest.date()}")


if __name__ == "__main__":
    main()
