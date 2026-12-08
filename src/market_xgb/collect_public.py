from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode


BASE_URL = "https://external-api.kalshi.com/trade-api/v2"
OUTPUT_COLUMNS = [
    "event_id", "market_ticker", "target_term", "event_start_time", "open_time",
    "close_time", "decision_time", "yes_bid", "yes_ask", "last_price",
    "volume_30m", "volume_60m", "open_interest", "mid_change_5m",
    "mid_change_30m", "bid_change_30m", "hours_since_open", "minutes_history",
    "outcome_yes",
]


def get_json(url: str, attempts: int = 5) -> dict[str, Any]:
    for attempt in range(attempts):
        response = subprocess.run(
            ["curl", "-fsS", "--max-time", "45", "-A", "kalshi-xgb-research/1.0", url],
            check=False,
            capture_output=True,
            text=True,
        )
        if response.returncode == 0:
            return json.loads(response.stdout)
        if attempt + 1 >= attempts:
            raise RuntimeError(f"curl failed ({response.returncode}): {response.stderr.strip()}")
        time.sleep(min(2**attempt, 16))
    raise RuntimeError("Kalshi API request failed after retries")


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone(timezone.utc)


def number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def fetch_markets(series_ticker: str, max_markets: int) -> list[dict[str, Any]]:
    markets: list[dict[str, Any]] = []
    cursor = ""
    while len(markets) < max_markets:
        page_limit = min(1000, max_markets - len(markets))
        params: dict[str, str | int] = {"series_ticker": series_ticker, "limit": page_limit}
        if cursor:
            params["cursor"] = cursor
        payload = get_json(f"{BASE_URL}/historical/markets?{urlencode(params)}")
        page = payload.get("markets", [])
        markets.extend(page)
        cursor = payload.get("cursor") or ""
        if not page or not cursor:
            break
    return markets[:max_markets]


def fetch_market_row(
    market: dict[str, Any], decision_minutes: int, lookback_minutes: int
) -> dict[str, Any] | None:
    result = str(market.get("result", "")).lower()
    if result not in {"yes", "no"}:
        return None
    open_dt = parse_time(market.get("open_time"))
    close_dt = parse_time(market.get("close_time"))
    if not open_dt or not close_dt:
        return None
    event_time = parse_time(market.get("occurrence_datetime")) or close_dt
    # Some markets close after the speech has already happened. Anchor the
    # snapshot before the earlier of market close and the recorded occurrence.
    decision_anchor = min(close_dt, event_time)
    decision_ts = int(decision_anchor.timestamp()) - decision_minutes * 60
    start_ts = max(int(open_dt.timestamp()), decision_ts - lookback_minutes * 60)
    if start_ts >= decision_ts:
        return None
    query = urlencode(
        {
            "start_ts": start_ts,
            "end_ts": decision_ts,
            "period_interval": 1,
        }
    )
    ticker = str(market["ticker"])
    payload = get_json(f"{BASE_URL}/historical/markets/{ticker}/candlesticks?{query}")
    candles = [
        candle
        for candle in payload.get("candlesticks", [])
        if int(candle.get("end_period_ts", 0)) <= decision_ts
    ]
    candles.sort(key=lambda candle: int(candle.get("end_period_ts", 0)))
    if not candles:
        return None

    # Keep the last candle with a complete YES quote. Candles expose prices and
    # volume, not historical displayed size/depth.
    valid: list[tuple[dict[str, Any], float, float]] = []
    for candle in candles:
        bid = number((candle.get("yes_bid") or {}).get("close"))
        ask = number((candle.get("yes_ask") or {}).get("close"))
        if bid is None or ask is None or not (0 <= bid <= ask <= 1):
            continue
        valid.append((candle, bid, ask))
    if not valid:
        return None
    latest, yes_bid, yes_ask = valid[-1]
    latest_ts = int(latest["end_period_ts"])
    yes_mid = (yes_bid + yes_ask) / 2

    def quote_at_or_before(target_ts: int) -> tuple[float, float] | None:
        earlier = [entry for entry in valid if int(entry[0]["end_period_ts"]) <= target_ts]
        if not earlier:
            return None
        _, bid, ask = earlier[-1]
        return bid, ask

    five_minute_quote = quote_at_or_before(latest_ts - 5 * 60)
    thirty_minute_quote = quote_at_or_before(latest_ts - 30 * 60)
    five_minute_mid = sum(five_minute_quote) / 2 if five_minute_quote else yes_mid
    thirty_minute_mid = sum(thirty_minute_quote) / 2 if thirty_minute_quote else yes_mid
    thirty_minute_bid = thirty_minute_quote[0] if thirty_minute_quote else yes_bid
    recent_30 = [c for c in candles if int(c["end_period_ts"]) > latest_ts - 30 * 60]
    recent_60 = [c for c in candles if int(c["end_period_ts"]) > latest_ts - 60 * 60]
    volume_30 = sum(number(c.get("volume")) or 0.0 for c in recent_30)
    volume_60 = sum(number(c.get("volume")) or 0.0 for c in recent_60)
    last_price = number((latest.get("price") or {}).get("close"))
    open_interest = number(latest.get("open_interest")) or 0.0
    observed_dt = datetime.fromtimestamp(latest_ts, tz=timezone.utc)
    term = market.get("yes_sub_title") or market.get("no_sub_title") or "unknown"

    return {
        "event_id": market.get("event_ticker", ""),
        "market_ticker": ticker,
        "target_term": " ".join(str(term).casefold().split()),
        "event_start_time": event_time.isoformat(),
        "open_time": open_dt.isoformat(),
        "close_time": close_dt.isoformat(),
        "decision_time": observed_dt.isoformat(),
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "last_price": last_price if last_price is not None else yes_mid,
        "volume_30m": volume_30,
        "volume_60m": volume_60,
        "open_interest": open_interest,
        "mid_change_5m": yes_mid - five_minute_mid,
        "mid_change_30m": yes_mid - thirty_minute_mid,
        "bid_change_30m": yes_bid - thirty_minute_bid,
        "hours_since_open": max(0.0, (observed_dt - open_dt).total_seconds() / 3600),
        "minutes_history": len(candles),
        "outcome_yes": int(result == "yes"),
    }


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    ordered = sorted(rows, key=lambda row: (row["event_start_time"], row["market_ticker"]))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(ordered)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect free resolved KXTRUMPMENTION markets and archived candles."
    )
    parser.add_argument("--series-ticker", default="KXTRUMPMENTION")
    parser.add_argument("--max-markets", type=int, default=1000)
    parser.add_argument("--decision-minutes-before-close", type=int, default=10)
    parser.add_argument("--lookback-minutes", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default="data/public_observations.csv")
    args = parser.parse_args()
    if args.max_markets < 1 or args.workers < 1:
        parser.error("--max-markets and --workers must be positive")
    if not 1 <= args.decision_minutes_before_close <= 360:
        parser.error("decision horizon must be between 1 and 360 minutes")
    if not 5 <= args.lookback_minutes <= 5000:
        parser.error("--lookback-minutes must be between 5 and 5000")

    markets = fetch_markets(args.series_ticker, args.max_markets)
    print(f"Fetched {len(markets)} market records; downloading archived candles...", flush=True)
    rows: list[dict[str, Any]] = []
    errors: list[tuple[str, str]] = []
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                fetch_market_row,
                market,
                args.decision_minutes_before_close,
                args.lookback_minutes,
            ): str(market.get("ticker", ""))
            for market in markets
        }
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                row = future.result()
                if row:
                    rows.append(row)
            except Exception as exc:  # Preserve a partial public-data run.
                errors.append((futures[future], str(exc)))
            if index % 100 == 0 or index == len(futures):
                write_rows(output, rows)
                print(f"Processed {index}/{len(futures)} markets; usable rows={len(rows)}", flush=True)

    write_rows(output, rows)
    print(f"Wrote {len(rows)} observations to {output}", flush=True)
    if errors:
        print(f"{len(errors)} market candle requests failed; first examples: {errors[:5]}", flush=True)


if __name__ == "__main__":
    main()
