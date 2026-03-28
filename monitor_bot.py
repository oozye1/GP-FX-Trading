"""
Bot Monitor — Live Dashboard
==============================
Reads the bot's log file and MT5 account to show live status.
Run this in a separate terminal to watch the bot.

Usage:
    python monitor_bot.py              # auto-refresh every 30s
    python monitor_bot.py --once       # show once and exit
"""

import sys
sys.stdout.reconfigure(line_buffering=True)

import time
import os
from datetime import datetime, timezone
from pathlib import Path

try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    HAS_MT5 = False

LOG_FILE = "mt5_ml_bot_log.txt"
MAGIC_NUMBER = 271828
REFRESH_SECONDS = 30


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def get_account_info():
    if not HAS_MT5:
        return None
    if not mt5.initialize():
        return None
    info = mt5.account_info()
    if info is None:
        mt5.shutdown()
        return None
    return {
        "balance": info.balance,
        "equity": info.equity,
        "profit": info.profit,
        "margin": info.margin,
        "free_margin": info.margin_free,
        "login": info.login,
        "server": info.server,
        "currency": info.currency,
    }


def get_open_positions():
    if not HAS_MT5:
        return []
    positions = mt5.positions_get()
    if positions is None:
        return []
    our_positions = []
    for pos in positions:
        if pos.magic == MAGIC_NUMBER:
            our_positions.append({
                "ticket": pos.ticket,
                "symbol": pos.symbol,
                "type": "BUY" if pos.type == 0 else "SELL",
                "volume": pos.volume,
                "price_open": pos.price_open,
                "price_current": pos.price_current,
                "sl": pos.sl,
                "tp": pos.tp,
                "profit": pos.profit,
                "time": datetime.fromtimestamp(pos.time, tz=timezone.utc),
            })
    return our_positions


def get_todays_trades():
    if not HAS_MT5:
        return []
    from datetime import timedelta
    now = datetime.now(timezone.utc)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    deals = mt5.history_deals_get(start, now)
    if deals is None:
        return []
    our_deals = []
    for deal in deals:
        if deal.magic == MAGIC_NUMBER and deal.entry in (0, 1):  # entry or exit
            our_deals.append({
                "ticket": deal.ticket,
                "type": "BUY" if deal.type == 0 else "SELL",
                "volume": deal.volume,
                "price": deal.price,
                "profit": deal.profit,
                "time": datetime.fromtimestamp(deal.time, tz=timezone.utc),
                "entry": "OPEN" if deal.entry == 0 else "CLOSE",
            })
    return our_deals


def get_recent_log_lines(n=20):
    p = Path(LOG_FILE)
    if not p.exists():
        return ["(no log file yet)"]
    lines = p.read_text(encoding="utf-8", errors="replace").strip().split("\n")
    return lines[-n:]


def display(once=False):
    while True:
        clear_screen()
        now = datetime.now(timezone.utc)
        print("=" * 65)
        print(f"  ML SCALPER BOT MONITOR  |  {now:%Y-%m-%d %H:%M:%S} UTC")
        print("=" * 65)

        # Account
        acct = get_account_info()
        if acct:
            pnl_color = "+" if acct["profit"] >= 0 else ""
            print(f"\n  Account: {acct['login']} ({acct['server']})")
            print(f"  Balance:     {acct['balance']:>10.2f} {acct['currency']}")
            print(f"  Equity:      {acct['equity']:>10.2f} {acct['currency']}")
            print(f"  Open P/L:    {pnl_color}{acct['profit']:>10.2f} {acct['currency']}")
            print(f"  Free Margin: {acct['free_margin']:>10.2f} {acct['currency']}")
        else:
            print("\n  [MT5 not connected]")

        # Open positions
        positions = get_open_positions()
        print(f"\n  Open Positions ({len(positions)}):")
        if positions:
            for p in positions:
                age = now - p["time"]
                age_min = int(age.total_seconds() / 60)
                pnl = p["profit"]
                print(f"    {p['type']:4s} {p['volume']} lot @ {p['price_open']:.5f} "
                      f"-> {p['price_current']:.5f} | "
                      f"SL={p['sl']:.5f} TP={p['tp']:.5f} | "
                      f"P/L: {pnl:+.2f} | {age_min}min")
        else:
            print("    (none)")

        # Today's trades
        deals = get_todays_trades()
        closed_deals = [d for d in deals if d["entry"] == "CLOSE"]
        if closed_deals:
            today_pnl = sum(d["profit"] for d in closed_deals)
            wins = sum(1 for d in closed_deals if d["profit"] > 0)
            losses = len(closed_deals) - wins
            wr = wins / len(closed_deals) * 100 if closed_deals else 0
            print(f"\n  Today's Closed Trades: {len(closed_deals)}")
            print(f"    Wins: {wins} | Losses: {losses} | WR: {wr:.0f}%")
            print(f"    Today P/L: {today_pnl:+.2f}")
            print(f"    Last 5:")
            for d in closed_deals[-5:]:
                print(f"      {d['time']:%H:%M} {d['type']:4s} {d['volume']} lot "
                      f"@ {d['price']:.5f} | {d['profit']:+.2f}")
        else:
            print(f"\n  Today's Closed Trades: 0")

        # Recent log
        print(f"\n  Recent Log:")
        for line in get_recent_log_lines(10):
            # Truncate long lines
            if len(line) > 63:
                line = line[:60] + "..."
            print(f"    {line}")

        print(f"\n{'=' * 65}")
        if once:
            break
        print(f"  Refreshing every {REFRESH_SECONDS}s... (Ctrl+C to quit)")

        if HAS_MT5:
            mt5.shutdown()

        time.sleep(REFRESH_SECONDS)


if __name__ == "__main__":
    once = "--once" in sys.argv
    try:
        display(once=once)
    except KeyboardInterrupt:
        print("\nMonitor stopped.")
    finally:
        if HAS_MT5:
            try:
                mt5.shutdown()
            except:
                pass
