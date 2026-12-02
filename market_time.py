"""
market_time.py  (v1.2.1 — 2026-11-30: 2028 calendar (N124); v1.2 2026-11-29; v1.1 2026-11-25; v1 August 2026)
──────────────────────────────────
Eastern-time display and trading-calendar helpers, shared by all three
dashboards and the scheduled logger.

WHY THIS EXISTS
───────────────
Every timestamp in the stack was rendered with a naive `datetime.now()`,
which returns the SERVER's local time. On Streamlit Community Cloud that is
UTC — so a dashboard refreshed at 4:05pm ET displayed "20:05", and a user
reading it as Eastern would believe the data was four to five hours staler
(or fresher) than it actually was. For a system whose entire staleness
discipline depends on knowing when a number was captured, an unlabeled
wrong-zone timestamp is worse than no timestamp.

Everything here is timezone-AWARE. The rule adopted across the codebase:

    * DISPLAY in America/New_York, always with an explicit ET/EDT/EST label
    * STORE in UTC ISO-8601, always
    * KEY logs by the ET trading date, never by UTC date

That last point matters more than it looks. A job running at 22:30 UTC in
summer is 18:30 ET the SAME day, but at 01:30 UTC in winter it would be
20:30 ET the PREVIOUS day. Keying a daily log by UTC date would silently
mislabel every winter entry.

EVENING JOBS AFTER MIDNIGHT (v1.1)
──────────────────────────────────
GitHub starts scheduled runs late — on 2026-11-23/24 the 6:45 PM ET swing brief
and the 5:20 PM leader screen fired at 00:01–01:09 ET the next day. Their gates
compared the CALENDAR date with an evening start hour, so every late run said
"before window" and skipped: no swing brief after 2026-11-20 (DATA_FAIL #10).
`evening_session(now, start_hour)` answers "which session is this evening job
for?": today from `start_hour` on a trading day, or the PREVIOUS trading day when
it fires after midnight and before CATCHUP_UNTIL (9:00 ET), long before the next
open. Outside both, None.

DST IS HANDLED BY zoneinfo, NOT BY ARITHMETIC
─────────────────────────────────────────────
No fixed -5/-4 offsets anywhere. ZoneInfo("America/New_York") resolves the
correct offset for any given instant, including the transition weekends.
"""

from __future__ import annotations

from datetime import datetime, date, time, timedelta, timezone
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = timezone.utc

MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)

# US equity market holidays. Extend annually — an unmaintained list silently
# starts logging holidays as missed sessions, so `holidays_through` below
# reports the last covered year and the caller can warn.
MARKET_HOLIDAYS = {
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
    # 2028 (NYSE Group holiday and early-closings calendar). New Year's Day falls on Saturday 2028-01-01: no holiday observed.
    "2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19",
    "2028-07-04", "2028-09-04", "2028-11-23", "2028-12-25",
}
HOLIDAYS_THROUGH = 2028

# Early closes (1:00pm ET). Data settles earlier on these days.
EARLY_CLOSES = {
    "2026-11-27", "2026-12-24",
    "2027-11-26",
    "2028-07-03", "2028-11-24",
}


def now_et() -> datetime:
    """Current time, timezone-aware, in Eastern."""
    return datetime.now(ET)


def now_utc() -> datetime:
    return datetime.now(UTC)


def to_et(dt: datetime) -> datetime:
    """Convert any datetime to Eastern. Naive input is ASSUMED UTC.

    That assumption is deliberate: naive datetimes in this codebase come from
    servers running UTC. Assuming local time would produce a plausible-looking
    but wrong timestamp, which is the failure mode being fixed.
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(ET)


def fmt_et(dt: datetime | None = None, fmt: str = "%b %d, %Y %I:%M %p") -> str:
    """Display string with an explicit zone label — e.g. 'Aug 09, 2026 07:27 AM EDT'.

    The label is never omitted. An unlabeled timestamp is what created the
    original ambiguity.
    """
    d = to_et(dt) if dt else now_et()
    return f"{d.strftime(fmt)} {d.tzname()}"


def fmt_et_short(dt: datetime | None = None) -> str:
    d = to_et(dt) if dt else now_et()
    return f"{d.strftime('%I:%M %p')} {d.tzname()}"


def et_date(dt: datetime | None = None) -> date:
    """The ET calendar date — the correct key for any daily log."""
    return (to_et(dt) if dt else now_et()).date()


def is_holiday(d: date | None = None) -> bool:
    return (d or et_date()).isoformat() in MARKET_HOLIDAYS


def is_trading_day(d: date | None = None) -> bool:
    d = d or et_date()
    return d.weekday() < 5 and not is_holiday(d)


def calendar_stale() -> bool:
    """True when the holiday list no longer covers the current year."""
    return et_date().year > HOLIDAYS_THROUGH


def close_time(d: date | None = None) -> time:
    d = d or et_date()
    return time(13, 0) if d.isoformat() in EARLY_CLOSES else MARKET_CLOSE


def is_market_open(dt: datetime | None = None) -> bool:
    d = to_et(dt) if dt else now_et()
    if not is_trading_day(d.date()):
        return False
    return MARKET_OPEN <= d.time() < close_time(d.date())


def minutes_since_close(dt: datetime | None = None) -> float | None:
    """Minutes since today's close. None when today isn't a trading day."""
    d = to_et(dt) if dt else now_et()
    if not is_trading_day(d.date()):
        return None
    close_dt = datetime.combine(d.date(), close_time(d.date()), tzinfo=ET)
    return (d - close_dt).total_seconds() / 60.0


def last_trading_day(d: date | None = None) -> date:
    """Most recent trading day at or before `d`."""
    d = d or et_date()
    for _ in range(10):
        if is_trading_day(d):
            return d
        d -= timedelta(days=1)
    return d


def market_status() -> dict:
    """Everything a dashboard header needs, in one call."""
    n = now_et()
    trading = is_trading_day(n.date())
    open_now = is_market_open(n)
    mins = minutes_since_close(n)

    if not trading:
        label = "Holiday" if is_holiday(n.date()) else "Weekend"
        status = f"Market closed — {label}"
    elif open_now:
        status = "Market open"
    elif n.time() < MARKET_OPEN:
        status = "Pre-market"
    else:
        status = "After hours"

    return {
        "now_et": n,
        "display": fmt_et(n),
        "is_trading_day": trading,
        "is_open": open_now,
        "status": status,
        "minutes_since_close": mins,
        "et_date": n.date().isoformat(),
        "utc_iso": now_utc().isoformat(timespec="seconds"),
        "calendar_stale": calendar_stale(),
    }


CATCHUP_UNTIL = time(9, 0)      # a late evening run may still count for the previous session until 9:00 ET


def evening_session(dt: datetime | None = None, start_hour: int = 18) -> date | None:
    """The trading session an evening job firing at `dt` belongs to, or None (outside the window)."""
    d = to_et(dt) if dt else now_et()
    if is_trading_day(d.date()) and d.hour >= start_hour:
        return d.date()
    if d.time() < CATCHUP_UNTIL:
        prev = last_trading_day(d.date() - timedelta(days=1))
        if (d.date() - prev).days <= 4:
            return prev
    return None


def latest_opened_session(dt: datetime | None = None) -> date:
    """The newest regular session that has OPENED by `dt` (today from 09:30 ET on a trading day,
    else the previous trading day). v1.2 (2026-11-29): from 2026-12-06 Nasdaq and NYSE Arca trade
    23/5 (night session 21:00-04:00 ET; trades after 21:00 carry the NEXT day's trade date), so a
    daily price history read late in the evening or before the open can hold a bar for a session
    that has not opened. Any bar dated after this session is a future bar."""
    d = to_et(dt) if dt else now_et()
    if is_trading_day(d.date()) and d.time() >= MARKET_OPEN:
        return d.date()
    return last_trading_day(d.date() - timedelta(days=1))


def clip_future_bars(obj, dt: datetime | None = None):
    """Drop rows of a daily price Series/DataFrame dated after latest_opened_session(dt).
    Bars of the current session during regular hours are kept (live intraday reads unchanged).
    Anything without a date index is returned as is."""
    try:
        if obj is None or len(obj) == 0:
            return obj
        import pandas as _pd
        idx = _pd.DatetimeIndex(obj.index)
        if idx.tz is not None:
            # a daily bar stamped at midnight in its own zone (UTC, Chicago...) carries its session date as
            # written; converting 12-08 00:00Z to ET would read 12-07 and keep a future bar
            idx = (idx.tz_localize(None) if (idx.hour == 0).all() and (idx.minute == 0).all()
                   else idx.tz_convert(ET).tz_localize(None))
        keep = idx.normalize() <= _pd.Timestamp(latest_opened_session(dt))
        return obj if keep.all() else obj[keep]
    except Exception:
        return obj


def is_session_date(value) -> bool:
    """True when `value` (a date, or a string starting YYYY-MM-DD such as '2026-11-22_daily.md') is a
    trading session. v1.2 (2026-11-29): the old weekly run filed Sunday "daily" rows and reports
    (Friday's data under a non-session date); readers use this to keep them off every screen."""
    try:
        if isinstance(value, datetime):               # includes pandas Timestamp (a datetime subclass)
            d = value.date()
        elif isinstance(value, date):
            d = value
        else:
            d = date.fromisoformat(str(value).strip()[:10])
        return is_trading_day(d)
    except (ValueError, TypeError):
        return False


def drop_non_sessions(df, col: str = "et_date"):
    """Rows of a daily-log DataFrame whose `col` is a trading session (others dropped). Unchanged
    when the column is absent."""
    try:
        if df is None or len(df) == 0 or col not in df:
            return df
        keep = [is_session_date(v) for v in df[col]]
        return df if all(keep) else df[keep].reset_index(drop=True)
    except Exception:
        return df


def future_bar_probe(fn, at: datetime | None = None):
    """Selftest helper (v1.2): run fn() with a stub `yfinance` whose daily OHLCV history (420 sessions,
    Close 12.0) ends with a bar for a session that has not opened (Tue 2026-12-08, Close 99.0) while the
    clock reads Tue 01:13 ET; restores both afterwards. Single tickers get flat columns; lists get
    (field, ticker) columns, or (ticker, field) with group_by="ticker". A caller that clips correctly
    sees 2026-12-07 as its last bar and 12.0 as its last close."""
    import sys as _sys, types as _types
    import numpy as _np
    import pandas as _pd
    idx = _pd.bdate_range(end="2026-12-08", periods=420)          # ends Mon 12-07, then the future Tue 12-08
    close = _np.full(len(idx), 12.0)
    close[-1] = 99.0
    base = _pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                          "Volume": _np.full(len(idx), 1e6)}, index=idx)

    def _download(tickers=None, *a, **k):
        many = isinstance(tickers, (list, tuple, set))
        tk = sorted(tickers) if many else [tickers]
        if not many:
            return base.copy()
        if k.get("group_by") == "ticker":
            return _pd.concat({t: base for t in tk}, axis=1)
        out = _pd.concat({t: base for t in tk}, axis=1).swaplevel(0, 1, axis=1)
        return out.sort_index(axis=1)
    yf = _types.ModuleType("yfinance")
    yf.download = _download

    class _T:
        def __init__(self, *a, **k):
            pass

        def history(self, *a, **k):
            return base.copy()
    yf.Ticker = _T
    g = globals()
    saved_yf, saved_now = _sys.modules.get("yfinance"), g["now_et"]
    _sys.modules["yfinance"] = yf
    frozen = at or datetime(2026, 12, 8, 1, 13, tzinfo=ET)
    g["now_et"] = lambda *a, **k: frozen
    try:
        return fn()
    finally:
        g["now_et"] = saved_now
        if saved_yf is None:
            _sys.modules.pop("yfinance", None)
        else:
            _sys.modules["yfinance"] = saved_yf


def generated_after_close(generated_utc_iso: str | None, session: date, minutes: int = 30) -> bool:
    """True when a file stamped `generated_utc_iso` (UTC ISO-8601) was written at least `minutes`
    after `session`'s close (so it contains that session's settled bar)."""
    if not generated_utc_iso:
        return False
    try:
        g = datetime.fromisoformat(str(generated_utc_iso).replace("Z", "+00:00"))
        if g.tzinfo is None:
            g = g.replace(tzinfo=UTC)
    except Exception:
        return False
    close_dt = datetime.combine(session, close_time(session), tzinfo=ET) + timedelta(minutes=minutes)
    return g.astimezone(ET) >= close_dt


def selftest() -> dict:
    """Verify DST handling and calendar logic on known dates."""
    failures = []

    # v1.1 evening jobs: on time, late after midnight, weekend catch-up, daytime, holidays
    def at(y, m, dd, hh, mm=0):
        return datetime(y, m, dd, hh, mm, tzinfo=ET)
    cases = [(at(2026, 11, 24, 18, 45), 18, date(2026, 11, 24)),     # on time
             (at(2026, 11, 25, 0, 40), 18, date(2026, 11, 24)),      # the 11-24 run that fired at 00:40
             (at(2026, 11, 25, 8, 59), 18, date(2026, 11, 24)),
             (at(2026, 11, 25, 9, 0), 18, None),                     # too late: next day's open is near
             (at(2026, 11, 25, 12, 0), 18, None),                    # daytime
             (at(2026, 11, 25, 17, 30), 18, None),                   # before the window
             (at(2026, 11, 25, 17, 30), 17, date(2026, 11, 25)),     # leader screen window starts at 17:00
             (at(2026, 11, 21, 0, 30), 18, date(2026, 11, 20)),      # Friday's run landing on Saturday
             (at(2026, 11, 21, 19, 0), 18, None),                    # Saturday evening: no session
             (at(2026, 11, 26, 19, 0), 18, None),                    # Thanksgiving evening
             (at(2026, 11, 27, 0, 30), 18, date(2026, 11, 25)),      # after Thanksgiving: Wednesday's session
             (at(2026, 11, 30, 0, 30), 18, date(2026, 11, 27))]      # Monday 00:30: Friday (early close)
    for dt_, h_, want in cases:
        got = evening_session(dt_, h_)
        if got != want:
            failures.append(f"evening_session({dt_:%Y-%m-%d %H:%M}, {h_}) = {got}, want {want}")
    if not generated_after_close("2026-11-24T21:31:00+00:00", date(2026, 11, 24)) or \
            generated_after_close("2026-11-24T21:29:00+00:00", date(2026, 11, 24)) or \
            not generated_after_close("2026-11-27T18:31:00Z", date(2026, 11, 27)) or \
            generated_after_close(None, date(2026, 11, 24)) or generated_after_close("junk", date(2026, 11, 24)):
        failures.append("generated_after_close: 30 minutes after the close (13:00 on early closes), UTC input")

    # DST transition weekends — offsets must differ.
    summer = datetime(2026, 7, 15, 12, 0, tzinfo=UTC).astimezone(ET)
    winter = datetime(2026, 1, 15, 12, 0, tzinfo=UTC).astimezone(ET)
    if summer.utcoffset() == winter.utcoffset():
        failures.append("DST not applied — summer and winter offsets identical")
    if summer.tzname() != "EDT":
        failures.append(f"July should be EDT, got {summer.tzname()}")
    if winter.tzname() != "EST":
        failures.append(f"January should be EST, got {winter.tzname()}")

    # The winter-UTC-date trap: 01:30 UTC on Jan 6 is Jan 5 in ET.
    late = datetime(2026, 1, 6, 1, 30, tzinfo=UTC)
    if et_date(late) != date(2026, 1, 5):
        failures.append(f"UTC->ET date rollover wrong: {et_date(late)}")

    if is_trading_day(date(2026, 7, 4)) or is_trading_day(date(2026, 7, 5)):
        failures.append("Weekend/holiday flagged as trading day")
    if not is_trading_day(date(2026, 8, 7)):
        failures.append("2026-08-07 (Friday) should be a trading day")
    if is_trading_day(date(2026, 12, 25)):
        failures.append("Christmas flagged as a trading day")
    if close_time(date(2026, 11, 27)) != time(13, 0):
        failures.append("Early close not detected")

    # v1.2.1 (N124): the 2028 calendar
    if is_trading_day(date(2028, 1, 17)) or not is_trading_day(date(2027, 12, 31)) \
            or is_trading_day(date(2028, 7, 4)) or close_time(date(2028, 7, 3)) != time(13, 0) \
            or close_time(date(2028, 12, 22)) != MARKET_CLOSE or HOLIDAYS_THROUGH != 2028:
        failures.append("2028 calendar: MLK closed, 2027-12-31 open, Jul 4 closed, Jul 3 early close")
    if last_trading_day(date(2028, 12, 25)) != date(2028, 12, 22):
        failures.append("2028-12-25 (Mon) holiday: previous session is Fri 12-22")

    # v1.2: future bars (23/5 trading from 2026-12-06)
    import pandas as _pd
    _e = lambda y, m, dd, h, mi: datetime(y, m, dd, h, mi, tzinfo=ET)
    for when, want in ((_e(2026, 12, 8, 1, 13), date(2026, 12, 7)), (_e(2026, 12, 7, 22, 0), date(2026, 12, 7)),
                       (_e(2026, 12, 7, 9, 29), date(2026, 12, 4)), (_e(2026, 12, 7, 9, 30), date(2026, 12, 7)),
                       (_e(2026, 12, 6, 21, 30), date(2026, 12, 4)), (_e(2026, 11, 26, 12, 0), date(2026, 11, 25)),
                       (_e(2027, 1, 19, 1, 0), date(2027, 1, 15))):
        if latest_opened_session(when) != want:
            failures.append(f"latest_opened_session({when:%a %m-%d %H:%M}) = {latest_opened_session(when)}, want {want}")
    _s = _pd.Series([1.0, 2.0, 3.0], index=_pd.to_datetime(["2026-12-04", "2026-12-07", "2026-12-08"]))
    if list(clip_future_bars(_s, _e(2026, 12, 8, 1, 13)).index.date) != [date(2026, 12, 4), date(2026, 12, 7)]:
        failures.append("a bar dated after the latest opened session must be dropped")
    if len(clip_future_bars(_s, _e(2026, 12, 8, 11, 0))) != 3:
        failures.append("during regular hours the current session's bar is kept")
    _tz = _pd.Series([1.0, 2.0], index=_pd.DatetimeIndex(["2026-12-07 00:00", "2026-12-08 00:00"]).tz_localize("America/New_York"))
    if len(clip_future_bars(_tz, _e(2026, 12, 7, 23, 0))) != 1:
        failures.append("tz-aware daily index: the next-date bar must be dropped")
    _lg = _pd.DataFrame({"et_date": ["2026-11-20", "2026-11-22", "2026-11-23", "bad"], "x": [1, 2, 3, 4]})
    _ts = _pd.DataFrame({"et_date": _pd.to_datetime(["2026-11-25", "2026-11-26", "2026-11-27"])})
    if len(drop_non_sessions(_ts)) != 2:
        failures.append("datetime et_date column: Thanksgiving must be dropped")
    if list(drop_non_sessions(_lg)["et_date"]) != ["2026-11-20", "2026-11-23"]:
        failures.append("drop_non_sessions must drop Sunday and unreadable rows")
    if not is_session_date("2026-11-27_daily.md") or is_session_date("2026-11-22_daily.md") \
            or is_session_date("2026-11-26_daily.md"):
        failures.append("is_session_date: Friday yes; Sunday and Thanksgiving no")
    _u = _pd.Series([1.0, 2.0], index=_pd.DatetimeIndex(["2026-12-07", "2026-12-08"]).tz_localize("UTC"))
    if len(clip_future_bars(_u, _e(2026, 12, 7, 23, 0))) != 1:
        failures.append("UTC-midnight daily index: the next-date bar must be dropped")
    _df = _pd.DataFrame({"Close": [1.0, 2.0]}, index=_pd.to_datetime(["2026-12-07", "2026-12-08"]))
    if len(clip_future_bars(_df, _e(2026, 12, 8, 4, 30))) != 1:
        failures.append("DataFrame: the next-date bar must be dropped")

    return {"ok": not failures, "failures": failures,
            "now": fmt_et(), "status": market_status()["status"],
            "calendar_stale": calendar_stale()}


if __name__ == "__main__":
    import json
    print(json.dumps(selftest(), indent=2, default=str))
