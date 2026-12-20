from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SOURCE_REPO = Path("../Situational-Awareness").resolve()
INTRADAY_STOCK_FILE = SOURCE_REPO / "dashboard_data.parquet"
SOURCE_AUDIT_DIR = SOURCE_REPO / "intraday_audits"
MASTER_FILE = PROCESSED / "nse_mainboard_master_bse_classified.parquet"
OUTPUT_FILE = PROCESSED / "intraday_sector_movers.parquet"
TOP_STOCKS_FILE = PROCESSED / "intraday_top_stocks.parquet"

IST = ZoneInfo("Asia/Kolkata")
NOW_IST = datetime.now(IST)
TODAY = pd.Timestamp(NOW_IST.date())
REQUIRED_STOCK_COLUMNS = [
    "Date",
    "Symbol",
    "Active_Universe",
    "Daily_Pct",
    "Gainer",
    "Above_20_EMA",
    "Above_50_EMA",
    "Above_200_EMA",
    "Volume_Surge",
    "Is_Breakout",
    "Up_Volume",
    "Down_Volume",
    "New_52W_High",
    "New_52W_Low",
]
REQUIRED_MASTER_COLUMNS = [
    "symbol",
    "series",
    "basic_industry",
    "industry",
    "sector",
]


def latest_current_session_audit() -> dict | None:
    if not SOURCE_AUDIT_DIR.exists():
        raise FileNotFoundError(f"Missing source audit directory: {SOURCE_AUDIT_DIR}")

    today_text = TODAY.strftime("%Y-%m-%d")
    audits = []
    for path in sorted(SOURCE_AUDIT_DIR.glob("intraday_run_*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Skipping unreadable source audit {path.name}: {exc}")
            continue
        if record.get("date") == today_text:
            audits.append((path.name, record))

    if not audits:
        print(
            f"No published source intraday audit for {today_text}; "
            "this is a non-trading day or the source update has not completed. Skipping."
        )
        return None

    _, audit = max(audits, key=lambda item: item[0])
    if audit.get("status") != "LIVE_INTRADAY":
        raise ValueError(f"Unexpected source intraday status: {audit.get('status')!r}")

    coverage = pd.to_numeric(audit.get("coverage"), errors="coerce")
    minimum_coverage = pd.to_numeric(audit.get("minimum_coverage"), errors="coerce")
    if pd.isna(coverage) or pd.isna(minimum_coverage) or coverage < minimum_coverage:
        raise ValueError(
            "Source intraday coverage is missing or below its own required threshold: "
            f"coverage={audit.get('coverage')}, minimum={audit.get('minimum_coverage')}"
        )
    if audit.get("critical_missing"):
        raise ValueError(
            "Source intraday audit reports critical missing symbols: "
            f"{audit['critical_missing']}"
        )

    run_time_text = str(audit.get("time_ist", "")).strip()
    try:
        run_time = datetime.strptime(run_time_text, "%I:%M %p IST").time()
    except ValueError as exc:
        raise ValueError(f"Unexpected source audit time format: {run_time_text!r}") from exc

    run_datetime = datetime.combine(NOW_IST.date(), run_time, tzinfo=IST)
    age = NOW_IST - run_datetime
    if age < timedelta(minutes=-5):
        raise ValueError(f"Source audit time is unexpectedly in the future: {run_time_text}")
    if age > timedelta(minutes=90):
        print(
            f"Source intraday audit is {age.total_seconds() / 60:.0f} minutes old; "
            "not publishing stale intraday data."
        )
        return None

    audit["source_coverage_pct"] = round(float(coverage) * 100.0, 2)
    audit["source_run_time_ist"] = run_time_text
    return audit


def normalize_boolean(series: pd.Series) -> pd.Series:
    """Normalize bool, numeric and text-backed parquet flags without treating 'False' as True."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series.dtype):
        return pd.to_numeric(series, errors="coerce").fillna(0).ne(0)

    normalized = series.fillna("").astype(str).str.strip().str.lower()
    true_values = {"true", "1", "yes", "y", "t"}
    false_values = {"false", "0", "no", "n", "f", ""}
    unknown = ~normalized.isin(true_values | false_values)
    if unknown.any():
        examples = sorted(normalized.loc[unknown].unique().tolist())[:5]
        print(
            f"Warning: {int(unknown.sum()):,} unrecognized boolean values "
            f"treated as False: {examples}"
        )
    return normalized.isin(true_values)


def atomic_write_parquet(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(destination)


def main() -> None:
    print("========== INTRADAY SECTOR PANEL BUILD START ==========")
    audit = latest_current_session_audit()
    if audit is None:
        return

    if not INTRADAY_STOCK_FILE.is_file():
        raise FileNotFoundError(
            f"Missing current-session stock data: {INTRADAY_STOCK_FILE}. "
            "The source workflow must publish dashboard_data.parquet on market-data."
        )
    if not MASTER_FILE.is_file():
        raise FileNotFoundError(
            f"Missing classified NSE master: {MASTER_FILE}. "
            "Run the NSE universe/classification workflow first."
        )

    intraday = pd.read_parquet(INTRADAY_STOCK_FILE)
    missing_stock = [column for column in REQUIRED_STOCK_COLUMNS if column not in intraday.columns]
    if missing_stock:
        raise ValueError(f"Source dashboard_data.parquet is missing columns: {missing_stock}")

    intraday["Date"] = pd.to_datetime(intraday["Date"], errors="coerce").dt.normalize()
    intraday["Symbol"] = intraday["Symbol"].fillna("").astype(str).str.strip().str.upper()
    intraday = intraday.dropna(subset=["Date"])
    intraday_today = intraday[intraday["Date"] == TODAY].copy()

    if intraday_today.empty:
        print(f"Source dashboard_data.parquet has no rows for {TODAY.date()}; skipping.")
        return

    intraday_today["Active_Universe"] = normalize_boolean(
        intraday_today["Active_Universe"]
    )
    intraday_today = intraday_today[
        intraday_today["Active_Universe"]
    ].copy()
    intraday_today = intraday_today[intraday_today["Symbol"] != ""].copy()
    intraday_today = intraday_today.drop_duplicates("Symbol", keep="last")
    if intraday_today.empty:
        raise ValueError("No active-universe stock rows remain for the current session.")

    master = pd.read_parquet(MASTER_FILE)
    missing_master = [column for column in REQUIRED_MASTER_COLUMNS if column not in master.columns]
    if missing_master:
        raise ValueError(f"Classified NSE master is missing columns: {missing_master}")

    master["symbol"] = master["symbol"].fillna("").astype(str).str.strip().str.upper()
    master["series"] = master["series"].fillna("").astype(str).str.strip().str.upper()
    master_eq = master[master["series"] == "EQ"].copy()
    master_eq = master_eq[master_eq["symbol"] != ""].drop_duplicates("symbol", keep="last")
    if master_eq.empty:
        raise ValueError("Classified NSE master contains no EQ securities.")

    intraday_today = intraday_today.merge(
        master_eq[["symbol", "basic_industry", "industry", "sector"]],
        left_on="Symbol",
        right_on="symbol",
        how="left",
        validate="many_to_one",
    )

    for column in ["basic_industry", "industry", "sector"]:
        intraday_today[column] = (
            intraday_today[column].fillna("").astype(str).str.strip().replace("", "Unclassified")
        )

    numeric_columns = ["Daily_Pct", "Up_Volume", "Down_Volume"]
    for column in numeric_columns:
        intraday_today[column] = pd.to_numeric(intraday_today[column], errors="coerce").fillna(0.0)

    boolean_columns = [
        "Gainer",
        "Above_20_EMA",
        "Above_50_EMA",
        "Above_200_EMA",
        "Volume_Surge",
        "Is_Breakout",
        "New_52W_High",
        "New_52W_Low",
    ]
    for column in boolean_columns:
        intraday_today[column] = normalize_boolean(intraday_today[column])

    sector_metrics = (
        intraday_today.groupby("basic_industry", dropna=False)
        .agg(
            members=("Symbol", "nunique"),
            avg_intraday_return=("Daily_Pct", "mean"),
            median_intraday_return=("Daily_Pct", "median"),
            pct_gainers=("Gainer", "mean"),
            pct_above_20_ema=("Above_20_EMA", "mean"),
            pct_above_50_ema=("Above_50_EMA", "mean"),
            pct_above_200_ema=("Above_200_EMA", "mean"),
            volume_surge_count=("Volume_Surge", "sum"),
            volume_surge_pct=("Volume_Surge", "mean"),
            breakout_count=("Is_Breakout", "sum"),
            breakout_pct=("Is_Breakout", "mean"),
            total_up_volume=("Up_Volume", "sum"),
            total_down_volume=("Down_Volume", "sum"),
            new_high_count=("New_52W_High", "sum"),
            new_low_count=("New_52W_Low", "sum"),
        )
        .reset_index()
    )

    sector_metrics["net_volume"] = (
        sector_metrics["total_up_volume"] - sector_metrics["total_down_volume"]
    )
    sector_metrics["net_breakouts"] = sector_metrics["breakout_count"]
    sector_metrics["net_new_highs"] = (
        sector_metrics["new_high_count"] - sector_metrics["new_low_count"]
    )
    sector_metrics["intraday_strength_score"] = (
        sector_metrics["avg_intraday_return"].rank(pct=True) * 40
        + sector_metrics["volume_surge_pct"].rank(pct=True) * 30
        + sector_metrics["breakout_pct"].rank(pct=True) * 20
        + sector_metrics["pct_gainers"].rank(pct=True) * 10
    )
    sector_metrics = sector_metrics.sort_values(
        "intraday_strength_score", ascending=False
    ).reset_index(drop=True)
    sector_metrics["sector_rank"] = range(1, len(sector_metrics) + 1)

    source_fields = {
        "source_date": TODAY.strftime("%Y-%m-%d"),
        "source_run_time_ist": audit["source_run_time_ist"],
        "source_coverage_pct": audit["source_coverage_pct"],
        "pipeline_updated_at_ist": NOW_IST.strftime("%d %b %Y %I:%M:%S %p IST"),
    }
    for column, value in source_fields.items():
        sector_metrics[column] = value

    top_basic_industries = sector_metrics.head(10)["basic_industry"].tolist()
    top_stocks = intraday_today[
        intraday_today["basic_industry"].isin(top_basic_industries)
    ].copy()
    top_stocks = top_stocks.sort_values(
        ["basic_industry", "Daily_Pct"], ascending=[True, False]
    )
    for column, value in source_fields.items():
        top_stocks[column] = value

    atomic_write_parquet(sector_metrics, OUTPUT_FILE)
    atomic_write_parquet(top_stocks, TOP_STOCKS_FILE)

    unclassified = int(intraday_today["basic_industry"].eq("Unclassified").sum())
    print("========== INTRADAY SECTOR PANEL BUILD COMPLETE ==========")
    print(f"Market date: {TODAY.date()}")
    print(f"Source run: {audit['source_run_time_ist']}")
    print(f"Source coverage: {audit['source_coverage_pct']:.2f}%")
    print(f"Active stock rows: {len(intraday_today):,}")
    print(f"Unclassified stock rows: {unclassified:,}")
    print(f"Basic-industry groups: {len(sector_metrics):,}")
    print(f"Top-stock rows: {len(top_stocks):,}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Top stocks: {TOP_STOCKS_FILE}")
    print("Top 5 Basic Industries by Intraday Strength:")
    for _, row in sector_metrics.head(5).iterrows():
        print(
            f"  {row['sector_rank']}. {row['basic_industry']}: "
            f"{row['avg_intraday_return']:.2f}% return, "
            f"{row['volume_surge_pct'] * 100:.1f}% volume surge, "
            f"{int(row['breakout_count'])} breakouts"
        )


if __name__ == "__main__":
    main()
