"""
macro_flags.py  (v1 — Sept 2026)
──────────────────────────────────────────────────────────────────────────────
ONE source for the four regime inputs the classifier cannot fetch itself:

    fed_bs_expanding          LIVE  — FRED WALCL, 4-week average weekly change
    top20_concentration_pct   LIVE  — sum of the 20 largest weights in SPY's
                                      daily holdings file (State Street)
    cape                      LIVE  — Shiller CAPE from multpl.com
    deficit_gt_5pct_gdp       MANUAL — annual fiscal fact, dated below

Every LIVE input falls back to the dated MANUAL value when its fetch fails,
and says so. Every value carries its source, as-of date, age and a stale
flag, and get_flags() returns plain-language warnings for anything stale or
fallen back — so a regime call can never again rest on a hand-typed number
without the reader seeing how old it is.

WHY THIS EXISTS
  Until Sept 2026 these four were hand-typed constants, duplicated in
  app.py, auto_log.py (x3 repos) and checklist_tab.py. The valuation guard
  that routes a goldilocks read into `transition_ambiguous` was running on a
  CAPE typed in on 2026-08-10 and a concentration figure from 2026-08-07 —
  past the checklist's own 45-day staleness rule — while FED_BS_EXPANDING was
  hard-set True even though the H.4.1 tab computes the posture live.

  This file is IDENTICAL in all three repos. Change it in one, copy to all.

UPDATING THE MANUAL VALUES
  Edit MANUAL below: change `value` AND `asof` together. The stale flag is
  computed from `asof`, so forgetting the date is what gets flagged.
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta
from typing import Callable, Optional

import pandas as pd

# ── Manual values (fallbacks for the live inputs; primary for the deficit) ──
MANUAL = {
    "cape": {
        "value": 42.0, "asof": "2026-08-10", "source": "multpl.com (manual entry)",
        "stale_after_days": 35,
    },
    "top20_concentration_pct": {
        "value": 50.8, "asof": "2026-08-07", "source": "JPMorgan, cited in 2026-08-07 review (manual entry)",
        "stale_after_days": 35,
    },
    "deficit_gt_5pct_gdp": {
        "value": True, "asof": "2026-08-13",
        "source": "FY2026 deficit $1.9tn = 5.8% of GDP (manual entry)",
        "stale_after_days": 120,
    },
    "fed_bs_expanding": {
        "value": True, "asof": "2026-08-13",
        "source": "reserve-management T-bill purchases (manual entry)",
        "stale_after_days": 21,
    },
}

# Fed posture thresholds — same bands as the Markets dashboard H.4.1 tab.
# Reserve-management growth counts as EXPANSION for the repression score
# (duration-free liquidity added); flat and QT do not.
RESERVE_MGMT_WEEKLY_BN = 5.0
QE_WEEKLY_BN = 20.0
QT_WEEKLY_BN = -5.0
WALCL_MAX_AGE_DAYS = 14          # weekly series; older than 2 prints = stale

SPY_HOLDINGS_URL = ("https://www.ssga.com/library-content/products/fund-data/"
                    "etfs/us/holdings-daily-us-en-spy.xlsx")
CAPE_URL = "https://www.multpl.com/shiller-pe"
CAPE_PLAUSIBLE = (5.0, 80.0)
# N95 (2026-11-29): multpl refuses plain requests from Actions runners, so the live CAPE now tries, in
# order, (1) multpl through a Chrome-impersonating client (curl_cffi, already installed with yfinance),
# (2) Shiller's own monthly ie_data.xls (the file moved from Yale to shillerdata.com; the link is read
# off the page), and only then (3) the manual value. multpl stays primary because the valuation guard's
# 40 threshold was set on multpl readings. Every attempt is recorded in meta["cape"]["attempts"].
SHILLER_PAGE_URL = "https://shillerdata.com/"
SHILLER_LEGACY_XLS = "http://www.econ.yale.edu/~shiller/data/ie_data.xls"   # ended 2023-09; age check rejects it
SHILLER_STALE_DAYS = 45            # monthly series: > 45 days past its month is stale (checklist rule)
CAPE_DIVERGENCE_PCT = 5.0          # multpl vs Shiller differ by more than this -> warning
TOP20_PLAUSIBLE = (15.0, 80.0)

CACHE_TTL_SECONDS = 6 * 3600
_CACHE: dict = {}

_UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124 Safari/537.36"),
       "Accept-Language": "en-US,en;q=0.9"}


# ── helpers ─────────────────────────────────────────────────────────────────

def _today() -> date:
    """The date input ages are measured from. A late scheduled log run (after midnight) passes its
    session in LOG_SESSION_DATE (N96): ages count from that session, not the next calendar day."""
    try:
        import market_time as mt
        t = mt.et_date()
    except Exception:
        t = date.today()
    import os as _os
    v = (_os.environ.get("LOG_SESSION_DATE") or "").strip()
    try:
        d = date.fromisoformat(v)
        if d <= t and (t - d).days <= 4:
            return d
    except ValueError:
        pass
    return t


def _age_days(asof: str | date | None, today: Optional[date] = None) -> Optional[int]:
    if not asof:
        return None
    d = pd.Timestamp(asof).date()
    return ((today or _today()) - d).days


def _manual(name: str, today: Optional[date] = None, why: str = "") -> dict:
    m = MANUAL[name]
    age = _age_days(m["asof"], today)
    return {"value": m["value"], "source": m["source"], "asof": m["asof"],
            "age_days": age, "stale": age is not None and age > m["stale_after_days"],
            "live": False, "detail": why}


def _get(url: str, timeout: int = 30):
    import requests
    r = requests.get(url, timeout=timeout, headers=_UA)
    r.raise_for_status()
    return r


def _browser_get(url: str, timeout: int = 30):
    """GET through curl_cffi's Chrome impersonation (sites that refuse plain clients); plain requests if
    curl_cffi is missing. Returns (response, client_name)."""
    try:
        from curl_cffi import requests as creq
        r = creq.get(url, timeout=timeout, impersonate="chrome", headers={"Accept-Language": "en-US,en;q=0.9"})
        r.raise_for_status()
        return r, "curl_cffi/chrome"
    except Exception as e:                       # missing, unsupported target, TLS, 4xx: try plain requests
        try:
            return _get(url, timeout), "requests"
        except Exception as e2:
            raise RuntimeError(f"curl_cffi: {type(e).__name__}: {str(e)[:80]}; requests: "
                               f"{type(e2).__name__}: {str(e2)[:80]}") from e2


# ── live inputs ─────────────────────────────────────────────────────────────

def fed_posture_from_walcl(walcl: pd.Series, today: Optional[date] = None) -> dict:
    """Classify the Fed balance sheet from WALCL ($ millions, weekly).

    Returns {"expanding", "state", "wk4_bn", "wk13_bn", "asof"}; raises
    ValueError when there is too little or too old data to judge."""
    s = pd.Series(walcl).dropna()
    if len(s) < 5:
        raise ValueError(f"WALCL has {len(s)} observations; need 5+ for a 4-week average")
    asof = pd.Timestamp(s.index[-1]).date()
    age = ((today or _today()) - asof).days
    if age > WALCL_MAX_AGE_DAYS:
        raise ValueError(f"WALCL last print {asof} is {age} days old")
    wk4 = (s.iloc[-1] - s.iloc[-5]) / 4 / 1000.0
    wk13 = (s.iloc[-1] - s.iloc[-14]) / 13 / 1000.0 if len(s) >= 14 else None
    if wk4 >= QE_WEEKLY_BN and (wk13 is None or wk13 > 0):
        state = "QE expansion"
    elif wk4 >= RESERVE_MGMT_WEEKLY_BN:
        state = "reserve-management growth"
    elif wk4 > QT_WEEKLY_BN:
        state = "flat / neutral"
    else:
        state = "QT runoff"
    return {"expanding": state in ("QE expansion", "reserve-management growth"),
            "state": state, "wk4_bn": round(float(wk4), 1),
            "wk13_bn": None if wk13 is None else round(float(wk13), 1),
            "asof": asof.isoformat()}


def top20_from_holdings(raw: bytes) -> tuple[float, int]:
    """Sum the 20 largest weights in an SSGA daily-holdings workbook.
    Returns (pct, n_holdings). Raises ValueError on an unrecognised layout."""
    import io
    grid = pd.read_excel(io.BytesIO(raw), header=None)
    hdr = None
    for i in range(min(len(grid), 40)):
        cells = [str(c).strip().lower() for c in grid.iloc[i].tolist()]
        if "weight" in cells and any(c in ("ticker", "name", "identifier") for c in cells):
            hdr = i
            break
    if hdr is None:
        raise ValueError("no header row with 'Weight' and 'Ticker'/'Name' in the first 40 rows")
    df = grid.iloc[hdr + 1:].copy()
    df.columns = [str(c).strip().lower() for c in grid.iloc[hdr].tolist()]
    w = pd.to_numeric(df["weight"], errors="coerce").dropna()
    w = w[w > 0]
    if len(w) < 100:
        raise ValueError(f"only {len(w)} weighted holdings parsed — not the full SPY basket")
    total = float(w.sum())
    if total < 1.5:                       # weights given as fractions, not percent
        w = w * 100
    pct = float(w.sort_values(ascending=False).head(20).sum())
    return round(pct, 2), int(len(w))


def cape_from_multpl(html: str) -> float:
    import re
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text)
    m = re.search(r"Current Shiller PE Ratio[^0-9]{0,40}([\d]{1,3}\.\d{1,2})", text, re.I)
    if not m:
        raise ValueError("no 'Current Shiller PE Ratio' value on page")
    v = float(m.group(1))
    if not (CAPE_PLAUSIBLE[0] <= v <= CAPE_PLAUSIBLE[1]):
        raise ValueError(f"implausible CAPE {v}")
    return v


def shiller_xls_link(html: str, base: str = SHILLER_PAGE_URL) -> str:
    """The ie_data.xls(x) link on Shiller's data page (absolute)."""
    import re
    from urllib.parse import urljoin
    for m in re.finditer(r"""href\s*=\s*["']([^"']+)["']""", html, re.I):
        import html as _html
        h = _html.unescape(m.group(1).strip())
        if re.search(r"ie_data[^/?#]*\.xlsx?(?:[?#].*)?$", h, re.I):
            return urljoin(base, h)
    raise ValueError("no ie_data.xls link on Shiller's data page")


def cape_from_shiller_xls(raw: bytes) -> tuple:
    """Latest monthly CAPE in Shiller's ie_data.xls ('Data' sheet). Returns (value, asof) where asof is the
    month's last day, capped at today (the current month's row uses a month-to-date price)."""
    import io
    import calendar
    df = pd.read_excel(io.BytesIO(raw), sheet_name="Data", header=None)
    hdr = None
    for i in range(min(40, len(df))):
        row = [str(x).strip() for x in df.iloc[i].tolist()]
        if row and row[0] == "Date" and "CAPE" in row:
            hdr = i
            break
    if hdr is None:
        raise ValueError("Shiller file: no header row with Date and CAPE")
    cols = [str(x).strip() for x in df.iloc[hdr].tolist()]
    body = df.iloc[hdr + 1:, [0, cols.index("CAPE")]]
    d = pd.to_numeric(body.iloc[:, 0], errors="coerce")
    v = pd.to_numeric(body.iloc[:, 1], errors="coerce")
    ok = d.notna() & v.notna() & (v > 0)
    if not ok.any():
        raise ValueError("Shiller file: no CAPE values")
    last_d, last_v = float(d[ok].iloc[-1]), float(v[ok].iloc[-1])
    yr = int(last_d)
    mo = int(round((last_d - yr) * 100))               # 2026.1 is October, 2026.01 January
    if not 1 <= mo <= 12:
        raise ValueError(f"Shiller file: unreadable date {last_d}")
    if not (CAPE_PLAUSIBLE[0] <= last_v <= CAPE_PLAUSIBLE[1]):
        raise ValueError(f"implausible CAPE {last_v}")
    asof = date(yr, mo, calendar.monthrange(yr, mo)[1])
    return round(last_v, 2), asof


def _fetch_shiller_xls() -> bytes:
    """Read the xls link off shillerdata.com and download it; the old Yale file only if the page fails."""
    try:
        page, _ = _browser_get(SHILLER_PAGE_URL)
        url = shiller_xls_link(page.text)
    except Exception:
        url = SHILLER_LEGACY_XLS
    r, _ = _browser_get(url)
    return r.content


def _live_cape(f: dict, today: date, offline: bool) -> dict:
    """The CAPE source chain (N95). Returns meta["cape"]."""
    attempts, got = [], {}
    # 1. multpl, Chrome-impersonated
    try:
        if "cape" in f:
            html, client = f["cape"](), "fixture"
        elif offline:
            raise RuntimeError("not supplied (offline test)")
        else:
            r, client = _browser_get(CAPE_URL)
            html = r.text
        got["multpl"] = cape_from_multpl(html)
        attempts.append({"source": "multpl", "ok": True, "value": got["multpl"], "client": client})
    except Exception as e:
        attempts.append({"source": "multpl", "ok": False, "reason": f"{type(e).__name__}: {str(e)[:160]}"})
    # 2. Shiller's monthly file (also the cross-check when multpl worked)
    try:
        if "shiller" in f:
            raw = f["shiller"]()
        elif offline:
            raise RuntimeError("not supplied (offline test)")
        else:
            raw = _fetch_shiller_xls()
        v, asof = cape_from_shiller_xls(raw)
        asof = min(asof, today)
        got["shiller"] = (v, asof)
        attempts.append({"source": "shiller", "ok": True, "value": v, "asof": asof.isoformat()})
    except Exception as e:
        attempts.append({"source": "shiller", "ok": False, "reason": f"{type(e).__name__}: {str(e)[:160]}"})

    cross = None                                  # a stale Shiller month is not a fair cross-check
    if "multpl" in got and "shiller" in got and (today - got["shiller"][1]).days <= SHILLER_STALE_DAYS:
        a, b = got["multpl"], got["shiller"][0]
        cross = {"multpl": a, "shiller": b, "shiller_asof": got["shiller"][1].isoformat(),
                 "diff_pct": round((a / b - 1) * 100, 2)}
    if "multpl" in got:
        m = {"value": got["multpl"], "source": "multpl.com (live)", "asof": today.isoformat(),
             "age_days": 0, "stale": False, "live": True, "detail": ""}
    elif "shiller" in got:
        v, asof = got["shiller"]
        age = (today - asof).days
        man = MANUAL["cape"]
        if date.fromisoformat(man["asof"]) > asof:     # the newer reading wins
            m = _manual("cape", today, f"Shiller file ends {asof} (older than the manual value); multpl failed")
        else:
            m = {"value": v, "source": "Shiller ie_data.xls (live, monthly)", "asof": asof.isoformat(),
                 "age_days": age, "stale": age > SHILLER_STALE_DAYS, "live": True,
                 "detail": "multpl unavailable; Shiller's monthly CAPE used"}
    else:
        m = _manual("cape", today, "live CAPE failed: " + "; ".join(
            f"{x['source']}: {x.get('reason', '')}" for x in attempts))
    m["attempts"] = attempts
    m["cross_check"] = cross
    return m


# ── the one public entry point ──────────────────────────────────────────────

def get_flags(fetch_fred: Optional[Callable] = None, api_key: str = "",
              live: bool = True, today: Optional[date] = None,
              fetchers: Optional[dict] = None) -> dict:
    """All four regime inputs with provenance.

    fetch_fred(series_id, api_key, start) -> pd.Series   (fred_client.fetch_fred)
    fetchers: optional overrides for the selftest — {"walcl", "holdings", "cape"}
              each a zero-arg callable returning the raw input.

    Returns {
        "fed_bs_expanding", "deficit_gt_5pct_gdp", "cape", "top20_concentration_pct",
        "meta": {name: {value, source, asof, age_days, stale, live, detail}},
        "warnings": [str], "fed_state": str | None,
    }"""
    key = ("flags", bool(fetch_fred), live, str(today))
    hit = _CACHE.get(key)
    if hit and fetchers is None and time.time() - hit[0] < CACHE_TTL_SECONDS:
        return hit[1]

    today = today or _today()
    f = fetchers or {}
    meta, warnings, fed_state = {}, [], None

    # Fed balance sheet
    try:
        if not live:
            raise RuntimeError("live fetch disabled")
        if "walcl" in f:
            walcl = f["walcl"]()
        elif fetchers is not None:
            raise RuntimeError("not supplied (offline test)")       # N122: a test never reaches the network
        elif fetch_fred is not None:
            walcl = fetch_fred("WALCL", api_key, (today - timedelta(days=200)).isoformat())
        else:
            raise RuntimeError("no FRED fetcher supplied")
        p = fed_posture_from_walcl(walcl, today)
        fed_state = p["state"]
        meta["fed_bs_expanding"] = {
            "value": p["expanding"], "source": "FRED WALCL (live)", "asof": p["asof"],
            "age_days": _age_days(p["asof"], today), "stale": False, "live": True,
            "detail": (f"{p['state']}: 4-wk avg {p['wk4_bn']:+.1f}B/wk"
                       + (f", 13-wk avg {p['wk13_bn']:+.1f}B/wk" if p["wk13_bn"] is not None else ""))}
    except Exception as e:
        meta["fed_bs_expanding"] = _manual("fed_bs_expanding", today, f"live WALCL failed: {e}")

    # Top-20 concentration
    try:
        if not live:
            raise RuntimeError("live fetch disabled")
        if "holdings" in f:
            raw = f["holdings"]()
        elif fetchers is not None:
            raise RuntimeError("not supplied (offline test)")       # N122
        else:
            raw = _get(SPY_HOLDINGS_URL).content
        pct, n = top20_from_holdings(raw)
        if not (TOP20_PLAUSIBLE[0] <= pct <= TOP20_PLAUSIBLE[1]):
            raise ValueError(f"implausible top-20 weight {pct}%")
        meta["top20_concentration_pct"] = {
            "value": pct, "source": f"SPY daily holdings, State Street (live, {n} names)",
            "asof": today.isoformat(), "age_days": 0, "stale": False, "live": True,
            "detail": "top 20 SPY weights summed"}
    except Exception as e:
        meta["top20_concentration_pct"] = _manual("top20_concentration_pct", today, f"live SPY holdings failed: {e}")

    # CAPE (N95 source chain: multpl -> Shiller's monthly file -> manual)
    if not live:
        meta["cape"] = _manual("cape", today, "live CAPE failed: live fetch disabled")
    else:
        try:
            meta["cape"] = _live_cape(f, today, offline=fetchers is not None)
        except Exception as e:
            meta["cape"] = _manual("cape", today, f"live CAPE failed: {e}")

    # Deficit — manual by design
    meta["deficit_gt_5pct_gdp"] = _manual("deficit_gt_5pct_gdp", today)

    for name, m in meta.items():
        label = name.replace("_", " ")
        if m["stale"]:
            kind = "manual value" if not m["live"] else m["source"]
            warnings.append(f"{label} = {m['value']} is STALE — {kind} from {m['asof']} "
                            f"({m['age_days']}d old). {m['detail']}".strip())
        elif not m["live"] and name != "deficit_gt_5pct_gdp":
            warnings.append(f"{label} = {m['value']} is a manual fallback from {m['asof']} "
                            f"({m['age_days']}d old). {m['detail']}".strip())

    cc = meta["cape"].get("cross_check")
    if cc and abs(cc["diff_pct"]) > CAPE_DIVERGENCE_PCT:
        warnings.append(f"cape sources disagree: multpl {cc['multpl']} vs Shiller {cc['shiller']} "
                        f"({cc['shiller_asof']}), {cc['diff_pct']:+.1f}% — check before relying on the "
                        f"valuation guard (blocks at 40)")

    out = {"fed_bs_expanding": bool(meta["fed_bs_expanding"]["value"]),
           "deficit_gt_5pct_gdp": bool(meta["deficit_gt_5pct_gdp"]["value"]),
           "cape": float(meta["cape"]["value"]),
           "top20_concentration_pct": float(meta["top20_concentration_pct"]["value"]),
           "meta": meta, "warnings": warnings, "fed_state": fed_state}
    if fetchers is None:
        _CACHE[key] = (time.time(), out)
    return out


def classifier_kwargs(flags: dict) -> dict:
    """The four keyword arguments full_assessment()/render_regime_section() take."""
    return {k: flags[k] for k in ("fed_bs_expanding", "deficit_gt_5pct_gdp",
                                  "cape", "top20_concentration_pct")}


def summary_lines(flags: dict) -> list[str]:
    """One markdown line per input, for logs and UI captions."""
    L = []
    for name in ("cape", "top20_concentration_pct", "fed_bs_expanding", "deficit_gt_5pct_gdp"):
        m = flags["meta"][name]
        tag = ("⚠ STALE live" if m["stale"] else "live") if m["live"] else ("⚠ STALE manual" if m["stale"] else "manual")
        age = f", {m['age_days']}d old" if (not m["live"] or m["stale"]) and m["age_days"] is not None else ""
        extra = f" — {m['detail']}" if m["live"] and m["detail"] else ""
        cc = m.get("cross_check")
        if cc:
            extra += f" · Shiller cross-check {cc['shiller']} ({cc['shiller_asof']}, {cc['diff_pct']:+.1f}%)"
        L.append(f"{name.replace('_', ' ')}: **{m['value']}** ({tag}, as of {m['asof']}{age}){extra}")
    return L


# ── selftest (offline) ──────────────────────────────────────────────────────

def selftest() -> dict:
    import io
    fails = []
    today = date(2026, 9, 26)

    # WALCL: +$6B/wk for 20 weeks -> reserve-management growth, expanding
    idx = pd.date_range(end="2026-09-23", periods=20, freq="7D")
    walcl_up = pd.Series([6_700_000 + 6_000 * i for i in range(20)], index=idx, dtype=float)
    walcl_qt = pd.Series([6_900_000 - 10_000 * i for i in range(20)], index=idx, dtype=float)
    walcl_old = pd.Series(walcl_up.values, index=idx - pd.Timedelta(days=60))

    # SPY holdings: 503 names, top 20 = 40% by construction
    rows = [["SPDR S&P 500 ETF Trust", None, None, None], ["Holdings: As of 25-Sep-2026", None, None, None],
            [None, None, None, None], ["Name", "Ticker", "Identifier", "Weight"]]
    rows += [[f"Big{i}", f"B{i}", f"X{i}", 2.0] for i in range(20)]
    rows += [[f"Small{i}", f"S{i}", f"Y{i}", 60.0 / 483] for i in range(483)]
    buf = io.BytesIO(); pd.DataFrame(rows).to_excel(buf, header=False, index=False)
    cape_html = "<div id='current'><b>Current Shiller PE Ratio:</b> 41.37 <span>+0.12</span></div>"

    ok = get_flags(today=today, fetchers={"walcl": lambda: walcl_up, "holdings": lambda: buf.getvalue(),
                                           "cape": lambda: cape_html})
    if not (ok["fed_bs_expanding"] is True and ok["fed_state"] == "reserve-management growth"):
        fails.append(f"WALCL +6B/wk must be reserve-management growth / expanding: {ok['meta']['fed_bs_expanding']}")
    if abs(ok["top20_concentration_pct"] - 40.0) > 0.01:
        fails.append(f"top-20 should be 40.0: {ok['top20_concentration_pct']}")
    if ok["cape"] != 41.37:
        fails.append(f"CAPE should parse 41.37: {ok['cape']}")
    if ok["warnings"]:
        fails.append(f"all-live run must carry no warnings except the deficit (manual by design): {ok['warnings']}")

    qt = get_flags(today=today, fetchers={"walcl": lambda: walcl_qt, "holdings": lambda: buf.getvalue(),
                                           "cape": lambda: cape_html})
    if qt["fed_bs_expanding"] is not False or qt["fed_state"] != "QT runoff":
        fails.append("WALCL -10B/wk must be QT runoff / not expanding")

    def boom():
        raise RuntimeError("network down")
    fb = get_flags(today=today, fetchers={"walcl": lambda: walcl_old, "holdings": boom, "cape": boom})
    m = fb["meta"]
    if m["cape"]["live"] or m["cape"]["value"] != MANUAL["cape"]["value"] or not m["cape"]["stale"]:
        fails.append(f"failed CAPE fetch must fall back to the manual value and flag it stale: {m['cape']}")
    if m["fed_bs_expanding"]["live"] or "days old" not in m["fed_bs_expanding"]["detail"]:
        fails.append(f"a 60-day-old WALCL must be rejected and fall back: {m['fed_bs_expanding']}")
    if not any("cape" in w and "STALE" in w for w in fb["warnings"]):
        fails.append(f"stale CAPE must produce a warning: {fb['warnings']}")
    if set(classifier_kwargs(fb)) != {"fed_bs_expanding", "deficit_gt_5pct_gdp", "cape", "top20_concentration_pct"}:
        fails.append("classifier_kwargs keys wrong")
    if len(summary_lines(fb)) != 4:
        fails.append("summary_lines must return 4 lines")

    try:
        cape_from_multpl("<p>Current Shiller PE Ratio: 420.5</p>"); fails.append("implausible CAPE must raise")
    except ValueError:
        pass
    # 2026-11-29 (N96): a late log run measures input ages from its session
    import os as _os
    _was = _os.environ.get("LOG_SESSION_DATE")
    try:
        _t = _today()
        _os.environ["LOG_SESSION_DATE"] = (_t - timedelta(days=1)).isoformat()
        if _today() != _t - timedelta(days=1):
            fails.append("LOG_SESSION_DATE (yesterday) must set the age reference date")
        for bad in ((_t - timedelta(days=9)).isoformat(), (_t + timedelta(days=1)).isoformat(), "junk"):
            _os.environ["LOG_SESSION_DATE"] = bad
            if _today() != _t:
                fails.append(f"LOG_SESSION_DATE {bad!r} must be ignored")
    finally:
        _os.environ.pop("LOG_SESSION_DATE", None) if _was is None else _os.environ.__setitem__("LOG_SESSION_DATE", _was)
    # N122: with a fetchers dict, a source it does not supply is never fetched from the network
    import socket as _so
    _real = _so.socket.connect
    def _blocked(*a, **k):
        raise AssertionError("NETWORK REACHED")
    try:
        _so.socket.connect = _blocked
        off = get_flags(today=date(2026, 11, 29), fetch_fred=lambda *a: (_ for _ in ()).throw(AssertionError("fred")),
                        fetchers={"cape": lambda: "<html></html>"})
        for k in ("fed_bs_expanding", "top20_concentration_pct"):
            if "not supplied (offline test)" not in (off["meta"][k].get("detail") or ""):
                fails.append(f"N122: {k} must not be fetched when a fetchers dict omits it: {off['meta'][k].get('detail')}")
    except AssertionError as e:
        fails.append(f"N122: an offline get_flags reached out: {e}")
    finally:
        _so.socket.connect = _real
    # N95: the CAPE source chain — multpl -> Shiller's monthly file -> manual, every attempt recorded
    def _shiller_fixture(rows):
        buf = io.BytesIO()
        hdr = ["Date", "P", "D", "E", "CPI", "Fraction", "Rate GS10", "Real Price", "Real Dividend",
               "Real TR Price", "Real Earnings", "Real TR Scaled Earnings", "CAPE"]
        grid = [["Stock Market Data"] + [None] * 12, [None] * 13, hdr]
        grid += [[d] + [None] * 11 + [v] for d, v in rows]
        grid += [[None] * 12 + ["NA"]]
        pd.DataFrame(grid).to_excel(buf, sheet_name="Data", header=False, index=False)
        return buf.getvalue()
    t95 = date(2026, 11, 29)
    xls_ok = _shiller_fixture([(2026.09, 40.1), (2026.1, 39.8), (2026.11, 39.4)])
    xls_old = _shiller_fixture([(2023.08, 31.0), (2023.09, 30.81)])
    page = "<a href='/s/ie_data.xls?dl=1'>US Stock Markets 1871-Present and CAPE Ratio</a>"
    if shiller_xls_link(page) != "https://shillerdata.com/s/ie_data.xls?dl=1":
        fails.append(f"N95: the xls link must be read off the page and made absolute: {shiller_xls_link(page)}")
    try:
        shiller_xls_link("<a href='/data.htm'>data</a>"); fails.append("N95: a page with no xls link must raise")
    except ValueError:
        pass
    if cape_from_shiller_xls(_shiller_fixture([(2026.1, 39.8)])) != (39.8, date(2026, 10, 31)):
        fails.append("N95: Shiller's 2026.1 is October")
    if cape_from_shiller_xls(xls_ok) != (39.4, date(2026, 11, 30)):
        fails.append(f"N95: latest Shiller row is Nov 2026 39.4: {cape_from_shiller_xls(xls_ok)}")
    base = {"walcl": lambda: walcl_up, "holdings": lambda: book}
    a = get_flags(today=t95, fetchers={**base, "cape": lambda: cape_html, "shiller": lambda: xls_ok})
    ca = a["meta"]["cape"]
    if ca["value"] != 41.37 or ca["source"] != "multpl.com (live)" or not ca["cross_check"] \
            or ca["cross_check"]["shiller_asof"] != "2026-11-29" or [x["ok"] for x in ca["attempts"]] != [True, True]:
        fails.append(f"N95: multpl primary, Shiller as cross-check (asof capped at today): {ca}")
    if any("disagree" in w for w in a["warnings"]):
        fails.append(f"N95: 41.37 vs 39.4 (+5.0%) is within tolerance: {a['warnings']}")
    b = get_flags(today=t95, fetchers={**base, "cape": boom, "shiller": lambda: xls_ok})
    cb = b["meta"]["cape"]
    if cb["value"] != 39.4 or not cb["live"] or cb["stale"] or "Shiller" not in cb["source"] \
            or cb["attempts"][0]["ok"] or "offline" in cb["attempts"][0]["reason"]:
        fails.append(f"N95: multpl down -> Shiller's monthly value, live and fresh: {cb}")
    c = get_flags(today=t95, fetchers={**base, "cape": boom, "shiller": boom})
    cc = c["meta"]["cape"]
    if cc["live"] or cc["value"] != MANUAL["cape"]["value"] or len(cc["attempts"]) != 2 \
            or not all(x.get("reason") for x in cc["attempts"]) or "multpl" not in cc["detail"]:
        fails.append(f"N95: both sources down -> manual, with both reasons recorded: {cc}")
    dv = get_flags(today=t95, fetchers={**base, "cape": lambda: cape_html,
                                         "shiller": lambda: _shiller_fixture([(2026.11, 36.0)])})
    if not any("disagree" in w and "+14.9%" in w for w in dv["warnings"]):
        fails.append(f"N95: multpl 41.37 vs Shiller 36.0 must warn: {dv['warnings']}")
    old = get_flags(today=t95, fetchers={**base, "cape": boom, "shiller": lambda: xls_old})
    if old["meta"]["cape"]["live"] or old["meta"]["cape"]["value"] != MANUAL["cape"]["value"]:
        fails.append(f"N95: a Shiller file older than the manual value must not replace it: {old['meta']['cape']}")
    t_late = date(2027, 2, 1)
    late = get_flags(today=t_late, fetchers={**base, "cape": boom, "shiller": lambda: xls_ok})["meta"]["cape"]
    if not (late["live"] and late["stale"] and late["age_days"] == 63):
        fails.append(f"N95: a Shiller month > 45 days old is used but flagged stale: {late}")
    if not any("Shiller cross-check 39.4 (2026-11-29, +5.0%)" in l for l in summary_lines(a)):
        fails.append(f"N95: the summary line must show the Shiller cross-check: {summary_lines(a)}")
    if not any(l.startswith("cape:") and "STALE live" in l and "63d old" in l
               for l in summary_lines(get_flags(today=t_late, fetchers={**base, "cape": boom,
                                                                         "shiller": lambda: xls_ok}))):
        fails.append("N95: a stale Shiller value must be tagged STALE with its age in the summary line")
    _man = MANUAL["cape"]["asof"]
    try:
        MANUAL["cape"]["asof"] = "2026-11-20"           # manual reading newer than Shiller's October month
        nw = get_flags(today=t95, fetchers={**base, "cape": boom,
                                            "shiller": lambda: _shiller_fixture([(2026.1, 39.8)])})["meta"]["cape"]
        if nw["live"]:
            fails.append(f"N95: a newer manual reading beats an older Shiller month even when both are fresh: {nw}")
    finally:
        MANUAL["cape"]["asof"] = _man
    st = get_flags(today=t_late, fetchers={**base, "cape": lambda: cape_html, "shiller": lambda: xls_ok})
    if st["meta"]["cape"]["cross_check"] is not None or any("disagree" in w for w in st["warnings"]):
        fails.append("N95: a stale Shiller month must not be used as a cross-check")
    if shiller_xls_link("<a href='/f/ie_data.xls?a=1&amp;b=2'>x</a>") != "https://shillerdata.com/f/ie_data.xls?a=1&b=2":
        fails.append("N95: HTML entities in the link must be unescaped")
    return {"ok": not fails, "failures": fails, "example": summary_lines(ok)}


if __name__ == "__main__":
    import json
    print(json.dumps(selftest(), indent=2, default=str))
