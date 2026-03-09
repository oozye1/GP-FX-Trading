"""
Download 5-minute OHLC forex data from Dukascopy (free, no API key needed).
Saves CSVs in the format expected by the GP trading system.
"""

import struct
import lzma
import time as _time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

import pandas as pd

# Pairs and their pipette divisors
PAIRS = {
    "EURUSD": 100_000,
    "GBPUSD": 100_000,
    "AUDUSD": 100_000,
    "USDJPY": 1_000,
}

START = datetime(2022, 7, 5)
END   = datetime(2025, 7, 5)
OUT_DIR = Path(".")


def _fetch_day(pair: str, date: datetime) -> list:
    """Download and parse 1-minute BID candles for one day from Dukascopy."""
    year  = date.year
    month = date.month - 1          # Dukascopy uses 0-indexed months
    day   = date.day

    url = (f"https://datafeed.dukascopy.com/datafeed/{pair}/"
           f"{year}/{month:02d}/{day:02d}/BID_candles_min_1.bi5")

    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(req, timeout=15) as resp:
            raw = resp.read()
    except (HTTPError, URLError, TimeoutError):
        return []

    if len(raw) == 0:
        return []

    try:
        data = lzma.decompress(raw)
    except lzma.LZMAError:
        return []

    # Each record: 5 × uint32 (BE) + 1 × float32 (BE) = 24 bytes
    RECORD = 24
    point  = PAIRS[pair]
    rows   = []

    for offset in range(0, len(data) - RECORD + 1, RECORD):
        t_sec, o, h, l, c = struct.unpack_from(">5I", data, offset)
        vol = struct.unpack_from(">f", data, offset + 20)[0]

        ts = date + timedelta(seconds=t_sec)
        rows.append((ts, o / point, h / point, l / point, c / point, vol))

    return rows


def download_pair(pair: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Download full date range for one pair, resample to 5-min bars."""
    all_rows = []
    current  = start
    total    = (end - start).days + 1
    day_num  = 0

    while current <= end:
        day_num += 1
        if day_num % 50 == 1:
            print(f"  {pair}: day {day_num}/{total}  ({current.date()})")

        rows = _fetch_day(pair, current)
        all_rows.extend(rows)
        current += timedelta(days=1)

        # Tiny sleep to avoid hammering the server
        if day_num % 10 == 0:
            _time.sleep(0.1)

    if not all_rows:
        raise RuntimeError(f"No data downloaded for {pair}")

    df = pd.DataFrame(all_rows,
                      columns=["Gmt time", "Open", "High", "Low", "Close", "Volume"])
    df = df.set_index("Gmt time").sort_index()

    # Remove duplicate timestamps (if any) and resample to 5-min
    df = df[~df.index.duplicated(keep="first")]
    df_5m = df.resample("5min", label="right", closed="right").agg({
        "Open": "first", "High": "max", "Low": "min",
        "Close": "last", "Volume": "sum",
    }).dropna()

    return df_5m


def main():
    print(f"Downloading 5-min FX data: {START.date()} to {END.date()}")
    print(f"Pairs: {list(PAIRS.keys())}\n")

    for pair in PAIRS:
        t0 = _time.time()
        print(f"[{pair}] Downloading...")
        df = download_pair(pair, START, END)

        fname = f"{pair}_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv"
        path  = OUT_DIR / fname
        df.to_csv(path, index_label="Gmt time")

        elapsed = _time.time() - t0
        print(f"[{pair}] Done: {len(df):,} bars saved to {fname} ({elapsed:.0f}s)\n")

    print("All downloads complete.")


if __name__ == "__main__":
    main()
