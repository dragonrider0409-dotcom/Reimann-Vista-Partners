#!/usr/bin/env python3
"""
quant_app.py — Monte Carlo -> fundamental valuation -> pairs trading, with a Python-only UI

A three-stage, PE-style screen for one stock, engine + UI in a single file.
Type a ticker in the sidebar, press Run, and every stage is shown: process log, data,
Monte Carlo fan chart + walk-forward calibration, valuation (DCF + multiples + sensitivity),
pairs screen + walk-forward backtest, and the evidence-gated verdict.

The engine is pure NumPy: no pandas import anywhere in this file. Prices live in a small
NumPy container (dates + matrix), OLS/ADF/cointegration/EWMA/bootstrap are hand-written.
Note: yfinance itself returns pandas objects, so it is converted to NumPy arrays at the
single boundary in load_prices(); everything after that is arrays.

  Stage 1  Monte Carlo     Filtered-historical-simulation (EWMA vol + block bootstrap)
                           of the stock's price at 1d / 5d / 21d, PLUS a walk-forward
                           test of how well that simulator would actually have forecast
                           this stock in the past (accuracy, Brier skill, interval coverage).
  Stage 2  Valuation       DCF (growth fade, CAPM/WACC, terminal value, sensitivity grid)
                           blended with peer multiples (P/E, EV/Sales, EV/EBITDA).
                           Output: fair value and margin of safety vs. current price.
  Stage 3  Pairs trading   Screens peers for cointegration (Engle-Granger), then runs a
                           walk-forward pairs backtest (re-fit hedge ratio every quarter,
                           trade z-score of the spread, transaction costs included).
  Verdict  Evidence-gated vote: a leg only gets a vote if its own backtest shows an edge.

Usage
  pip install numpy streamlit plotly yfinance
  python quant_app.py          # launches the UI in your browser (or: streamlit run quant_app.py)
  Tick "Synthetic data" in the sidebar for an offline self-test.
  Leave "Peers" blank to screen same-sector names from a default universe for cointegrated peers.
  Named peers are always backtested, even if they fail the cointegration screen.

IMPORTANT LIMITATIONS (read these)
  * Daily/weekly direction is close to a coin flip for liquid stocks. Expect 50-54%
    accuracy at best. Real edge comes from sizing, costs, and spread trades, not from
    calling direction. The walk-forward report in Stage 1 tells you the truth per ticker.
  * yfinance fundamentals are a CURRENT snapshot, not point-in-time. The valuation leg
    therefore cannot be honestly backtested here (that needs Compustat/FactSet/etc.).
  * Screening many pairs inflates false positives (multiple testing). The pairs
    backtest is walk-forward but the peer *choice* still uses the full history.
  * The Engle-Granger test has LOW POWER at these sample sizes: in simulation, a pair that truly
    mean-reverts with a 20-day half-life passes at 5% only ~50% of the time on 2 years of data
    (~20% at a 40-day half-life). A failed screen means "not proven", not "unrelated", so the
    walk-forward P&L is the real arbiter.
  * A valuation gap beyond +/-40% (MAX_CREDIBLE_MOS) is treated as an assumptions problem and gets no vote.
  * Not investment advice. Paper trade first.
"""
import math
import subprocess
import sys
import time
import warnings
import zlib
from dataclasses import dataclass

import numpy as np

try:                                   # the only yfinance import in the file
    import yfinance as yf
except ImportError:
    yf = None

warnings.filterwarnings("ignore")
TD = 252
MAX_CREDIBLE_MOS = 0.40   # |fair/price - 1| beyond this is treated as a model/assumption problem, not a signal

DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "META", "AMZN", "NVDA", "AMD", "INTC", "AVGO", "ORCL",
    "CRM", "ADBE", "CSCO", "IBM", "QCOM", "TXN", "JPM", "BAC", "WFC", "C", "GS",
    "MS", "V", "MA", "XOM", "CVX", "COP", "KO", "PEP", "KDP", "MNST", "PG", "CL", "KMB", "MDLZ", "GIS", "HSY", "KHC", "PM", "MO",
    "WMT", "COST", "TGT",
    "HD", "LOW", "MCD", "SBUX", "JNJ", "PFE", "MRK", "UNH", "CVS", "DIS", "NFLX",
    "T", "VZ", "BA", "LMT", "CAT", "DE",
]

# Business-similarity groups used to pick VALUATION comps (pairs use statistics; comps must use business).
# GROUP = close comparables, SECTOR = fallback when a group has too few names.
GROUP = {
    "KO": "beverages", "PEP": "beverages", "KDP": "beverages", "MNST": "beverages", "PG": "household",
    "CL": "household", "KMB": "household", "MDLZ": "packaged food", "GIS": "packaged food",
    "HSY": "packaged food", "KHC": "packaged food", "PM": "tobacco", "MO": "tobacco",
    "WMT": "mass retail", "COST": "mass retail",
    "TGT": "mass retail", "JPM": "banks", "BAC": "banks", "WFC": "banks", "C": "banks", "GS": "capital markets",
    "MS": "capital markets", "V": "payments", "MA": "payments", "XOM": "oil majors", "CVX": "oil majors",
    "COP": "oil majors", "HD": "home improvement", "LOW": "home improvement", "MCD": "restaurants",
    "SBUX": "restaurants", "JNJ": "pharma", "PFE": "pharma", "MRK": "pharma", "UNH": "managed care",
    "CVS": "managed care", "T": "telecom", "VZ": "telecom", "DIS": "media", "NFLX": "media",
    "GOOGL": "internet", "META": "internet", "NVDA": "semis", "AMD": "semis", "INTC": "semis",
    "AVGO": "semis", "QCOM": "semis", "TXN": "semis", "MSFT": "software", "ORCL": "software",
    "CRM": "software", "ADBE": "software", "AAPL": "hardware", "CSCO": "hardware", "IBM": "hardware",
    "BA": "aerospace", "LMT": "aerospace", "CAT": "machinery", "DE": "machinery",
}
SECTOR = {
    **dict.fromkeys(["KO", "PEP", "KDP", "MNST", "PG", "CL", "KMB", "MDLZ", "GIS", "HSY", "KHC", "PM", "MO",
                     "WMT", "COST", "TGT"], "Consumer Defensive"),
    **dict.fromkeys(["JPM", "BAC", "WFC", "C", "GS", "MS", "V", "MA"], "Financial Services"),
    **dict.fromkeys(["XOM", "CVX", "COP"], "Energy"),
    **dict.fromkeys(["HD", "LOW", "MCD", "SBUX", "AMZN"], "Consumer Cyclical"),
    **dict.fromkeys(["JNJ", "PFE", "MRK", "UNH", "CVS"], "Healthcare"),
    **dict.fromkeys(["T", "VZ", "DIS", "NFLX", "GOOGL", "META"], "Communication Services"),
    **dict.fromkeys(["AAPL", "MSFT", "NVDA", "AMD", "INTC", "AVGO", "ORCL", "CRM", "ADBE", "CSCO", "IBM",
                     "QCOM", "TXN"], "Technology"),
    **dict.fromkeys(["BA", "LMT", "CAT", "DE"], "Industrials"),
}


def valuation_peers(target, info_sector=None, k=6):
    """Comparable companies for multiples: same group first, then same sector until we have >= 4."""
    grp, sec = GROUP.get(target), SECTOR.get(target) or info_sector
    peers = [t for t in DEFAULT_UNIVERSE if t != target and grp and GROUP.get(t) == grp]
    if len(peers) < 4 and sec:
        peers += [t for t in DEFAULT_UNIVERSE if t != target and SECTOR.get(t) == sec and t not in peers]
    return peers[:k], (grp, sec)


# ============================================================================
# Data layer (NumPy only)
# ============================================================================
@dataclass
class Prices:
    """Aligned price history: dates (n,) datetime64[D], names (k,), mat (n, k) with NaN = missing."""
    dates: np.ndarray
    names: list
    mat: np.ndarray

    def __contains__(self, name):
        return name in self.names

    def __len__(self):
        return len(self.dates)

    def col(self, name):
        return self.mat[:, self.names.index(name)]

    def series(self, name):
        """(dates, values) for one ticker with missing rows removed."""
        v = self.col(name)
        m = np.isfinite(v)
        return self.dates[m], v[m]

    def aligned(self, names):
        """(dates, matrix) keeping only rows where every named ticker has a price."""
        sub = self.mat[:, [self.names.index(n) for n in names]]
        m = np.isfinite(sub).all(axis=1)
        return self.dates[m], sub[m]

    def pair(self, a, b):
        d, m = self.aligned([a, b])
        return d, m[:, 0], m[:, 1]


def synth_prices(target, years, seed=7):
    """Offline test data: target is cointegrated with PEER1, loosely tied to the rest."""
    rng = np.random.default_rng(seed)
    n = years * TD
    today = np.datetime64("today", "D")
    days = np.arange(today - np.timedelta64(int(n * 1.5) + 10, "D"), today)
    dates = days[np.is_busday(days)][-n:]
    mkt = rng.normal(0.0003, 0.010, n)

    def rw(beta, vol, start):
        return np.log(start) + np.cumsum(0.0002 + beta * mkt + rng.normal(0, vol, n))

    peer1 = rw(1.0, 0.008, 100)
    ou = np.zeros(n)
    for t in range(1, n):
        ou[t] = 0.94 * ou[t - 1] + rng.normal(0, 0.011)
    tgt = 0.4 + 0.9 * peer1 + ou
    data = {target: tgt, "PEER1": peer1, "PEER2": rw(0.9, 0.009, 80),
            "PEER3": rw(1.2, 0.012, 50), "PEER4": rw(0.7, 0.007, 120)}
    return Prices(dates, list(data), np.exp(np.column_stack(list(data.values()))))


def load_prices(tickers, years, synthetic):
    if synthetic:
        return synth_prices(tickers[0], years)
    if yf is None:
        raise RuntimeError("yfinance is not installed. Run: pip install yfinance")
    close = yf.download(list(tickers), period=f"{years}y", auto_adjust=True, progress=False)["Close"]
    names = [str(c) for c in getattr(close, "columns", [tickers[0]])]       # Series -> single ticker
    mat = np.asarray(close.to_numpy(dtype=float)).reshape(len(close), -1)    # <- boundary: pandas -> NumPy
    dates = close.index.values.astype("datetime64[D]")
    rows = np.isfinite(mat).any(axis=1)
    mat, dates = mat[rows], dates[rows]
    keep = np.isfinite(mat).mean(axis=0) > 0.8
    return Prices(dates, [n for n, k in zip(names, keep) if k], mat[:, keep])


def load_fundamentals(ticker, synthetic, price=None):
    if synthetic:
        rng = np.random.default_rng(zlib.crc32(ticker.encode()))
        sh = 1e9
        rev = price * sh * rng.uniform(0.15, 0.4)
        return dict(sharesOutstanding=sh, totalRevenue=rev, freeCashflow=rev * rng.uniform(0.05, 0.2),
                    totalDebt=rev * 0.2, totalCash=rev * 0.15, beta=rng.uniform(0.8, 1.3),
                    revenueGrowth=rng.uniform(0.02, 0.12), trailingEps=price / rng.uniform(15, 30),
                    ebitda=rev * rng.uniform(0.15, 0.3), trailingPE=rng.uniform(15, 28),
                    enterpriseToRevenue=rng.uniform(2, 6), enterpriseToEbitda=rng.uniform(10, 18))
    if yf is None:
        return {}
    try:
        return yf.Ticker(ticker).info or {}
    except Exception:
        return {}


# ============================================================================
# Stage 1: Monte Carlo (filtered historical simulation)
# ============================================================================
def ewma_var(r, lam=0.94):
    v = np.empty(len(r))
    v[0] = r[: min(20, len(r))].var()
    for i in range(1, len(r)):
        v[i] = lam * v[i - 1] + (1 - lam) * r[i - 1] ** 2
    return v  # v[i] = variance forecast for r[i] using data through r[i-1]


def mc_paths(r, horizon, n=20000, lam=0.94, block=5, annual_drift=0.07, seed=0):
    """Cumulative log-return paths, shape (n, horizon)."""
    rng = np.random.default_rng(seed)
    r = np.asarray(r, float)
    v = ewma_var(r, lam)
    z = r / np.sqrt(v)
    z = (z - z.mean()) / z.std()                      # zero-mean standardized shocks
    v_next = lam * v[-1] + (1 - lam) * r[-1] ** 2
    nb = math.ceil(horizon / block)
    starts = rng.integers(0, len(z) - block, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :horizon]
    zs = z[idx]                                       # block bootstrap keeps shock clustering
    mu = annual_drift / TD
    out = np.empty((n, horizon))
    vv = np.full(n, v_next)
    for t in range(horizon):
        s = np.sqrt(vv)
        shock = s * zs[:, t]
        out[:, t] = mu - 0.5 * vv + shock
        vv = lam * vv + (1 - lam) * shock ** 2        # vol evolves along each path
    return out.cumsum(axis=1)


def mc_summary(cum, s0, horizon):
    c = cum[:, horizon - 1]
    px = s0 * np.exp(c)
    q = np.quantile(px, [0.05, 0.5, 0.95])
    return dict(h=horizon, p_up=float((c > 0).mean()), exp_ret=float(np.exp(c).mean() - 1),
                p05=q[0], p50=q[1], p95=q[2])


def mc_walkforward(dates, values, horizon, lookback=504, n=1500, band=0.03, cost_bps=5):
    lp = np.log(values)
    r = np.diff(lp)
    rows, ts = [], []
    for t in range(lookback, len(lp) - horizon, horizon):     # non-overlapping forecasts
        cum = mc_paths(r[t - lookback:t], horizon, n=n, seed=t)[:, -1]
        rows.append((float((cum > 0).mean()), *np.quantile(cum, [0.05, 0.95]), lp[t + horizon] - lp[t]))
        ts.append(t)
    a = np.array(rows)
    if len(a) < 20:
        return None
    p, lo, hi, real = a.T
    up = (real > 0).astype(float)
    base = np.r_[0.5, np.cumsum(up)[:-1] / np.arange(1, len(up))]   # expanding base rate, no look-ahead
    brier, brier_base = np.mean((p - up) ** 2), np.mean((base - up) ** 2)
    pos = np.where(p > 0.5 + band, 1, np.where(p < 0.5 - band, -1, 0))
    strat = pos * real - np.abs(pos) * 2 * cost_bps / 1e4
    ann = math.sqrt(TD / horizon)
    return dict(
        h=horizon, n=len(a),
        acc=float(((p > 0.5) == (real > 0)).mean()), acc_always_up=float(up.mean()),
        brier_skill=float(1 - brier / brier_base),
        coverage90=float(((real >= lo) & (real <= hi)).mean()),
        trades=int((pos != 0).sum()),
        strat_sharpe=float(strat.mean() / strat.std() * ann) if strat.std() > 0 else 0.0,
        bh_sharpe=float(real.mean() / real.std() * ann),
        dates=dates[ts], p=p, real=real, strat=strat, lo=lo, hi=hi,   # raw series for plotting
    )


# ============================================================================
# Stage 2: Fundamental valuation
# ============================================================================
def dcf_value(fcf0, g0, wacc, g_term, years, net_debt, shares):
    g = np.linspace(g0, g_term, years)
    fcf = fcf0 * np.cumprod(1 + g)
    disc = (1 + wacc) ** np.arange(1, years + 1)
    ev = (fcf / disc).sum() + fcf[-1] * (1 + g_term) / (wacc - g_term) / disc[-1]
    return (ev - net_debt) / shares


def _num(d, k):
    v = d.get(k)
    return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None


def implied_wacc(price, fcf0, g0, g_term, years, net_debt, shares):
    """Reverse DCF: the discount rate at which the DCF equals today's price (None if no solution)."""
    lo, hi = g_term + 0.002, 0.30
    gap = lambda w: dcf_value(fcf0, g0, w, g_term, years, net_debt, shares) - price
    if gap(lo) < 0 or gap(hi) > 0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def lbo_model(ebitda, fcf, g0, g_term, net_debt, shares, price, exit_mult, rf, lev=5.0, target_irr=0.20,
              hold=5, spread=0.04, tax=0.21, fee=0.02, premium=0.25):
    """
    Simple leveraged-buyout screen. A sponsor borrows `lev` x EBITDA, sweeps all free cash flow to debt
    paydown for `hold` years and exits at `exit_mult` x EBITDA.
      max_price     = the most a sponsor could pay per share and still earn `target_irr`
      irr_at_offer  = the sponsor IRR if it paid today's price plus `premium`
    Cash conversion = FCF / EBITDA (clipped 20-80%), less after-tax interest on the new debt. Approximate.
    """
    if not ebitda or ebitda <= 0 or not exit_mult or exit_mult <= 0:
        return None
    conv = float(np.clip((fcf / ebitda) if fcf else 0.4, 0.2, 0.8))
    eb = ebitda * np.cumprod(1 + np.linspace(g0, g_term, hold))
    debt0 = lev * ebitda
    debt, cash, rate = debt0, 0.0, rf + spread
    for t in range(hold):
        free = conv * eb[t] - rate * debt * (1 - tax)
        new = debt - free
        if new < 0:
            cash, debt = cash - new, 0.0              # excess cash builds once debt is gone
        else:
            debt = new
    eq_exit = exit_mult * eb[-1] - debt + cash
    if eq_exit <= 0:
        return None
    ev_entry = (debt0 + eq_exit / (1 + target_irr) ** hold) / (1 + fee)
    max_price = (ev_entry - net_debt) / shares
    offer = price * (1 + premium)
    uses = (offer * shares + net_debt) * (1 + fee)
    eq0 = uses - debt0
    irr = (eq_exit / eq0) ** (1 / hold) - 1 if eq0 > 0 else None
    return dict(max_price=max_price, irr_at_offer=irr, offer=offer, equity_pct=(eq0 / uses) if eq0 > 0 else 0.0,
                exit_mult=exit_mult, lev=lev, conv=conv, hold=hold, target_irr=target_irr, premium=premium)


def valuation(f, price, peers_f, rf, erp, g_term=0.025, years=10, lev=5.0, target_irr=0.20):
    shares, rev = _num(f, "sharesOutstanding"), _num(f, "totalRevenue")
    if not shares:
        return None
    debt, cash = _num(f, "totalDebt") or 0.0, _num(f, "totalCash") or 0.0
    net_debt = debt - cash
    beta = float(np.clip(_num(f, "beta") or 1.0, 0.6, 1.8))
    mcap = price * shares
    wd = debt / (debt + mcap)
    ke = rf + beta * erp
    wacc = max(ke * (1 - wd) + (rf + 0.02) * (1 - 0.21) * wd, g_term + 0.03)
    g0 = float(np.clip(_num(f, "revenueGrowth") if _num(f, "revenueGrowth") is not None else 0.05, -0.05, 0.25))

    methods, grid, imp_w, lbo = {}, None, None, None
    fcf = _num(f, "freeCashflow")
    if fcf and fcf > 0:
        methods["DCF"] = dcf_value(fcf, g0, wacc, g_term, years, net_debt, shares)
        imp_w = implied_wacc(price, fcf, g0, g_term, years, net_debt, shares)
        dws, dgs = (-0.01, 0, 0.01), (-0.03, 0, 0.03)
        grid = dict(
            rows=[f"WACC {wacc + d:.1%}" for d in dws],
            cols=[f"g0 {g0 + d:.0%}" for d in dgs],
            values=np.array([[dcf_value(fcf, g0 + dg, wacc + dw, g_term, years, net_debt, shares)
                              for dg in dgs] for dw in dws]))

    def peer_med(key):
        vals = [_num(p, key) for p in peers_f]
        vals = [v for v in vals if v and v > 0]
        return float(np.median(vals)) if len(vals) >= 2 else None

    pe, eps = peer_med("trailingPE"), _num(f, "trailingEps")
    if pe and eps and eps > 0:
        methods["Peer P/E"] = pe * eps
    eve, ebitda = peer_med("enterpriseToEbitda"), _num(f, "ebitda")
    if eve and ebitda and ebitda > 0:
        methods["Peer EV/EBITDA"] = (eve * ebitda - net_debt) / shares
    # PE lens: what could a leveraged buyer pay and still earn the target IRR?
    own_mult = _num(f, "enterpriseToEbitda")
    lbo = lbo_model(ebitda, fcf, g0, g_term, net_debt, shares, price, eve or own_mult, rf, lev=lev,
                    target_irr=target_irr)
    if lbo and lbo["max_price"] > 0:
        methods[f"LBO ({target_irr:.0%} IRR)"] = lbo["max_price"]
    methods = {k: v for k, v in methods.items() if np.isfinite(v) and v > 0}

    # EV/Sales ignores margins (a 25%-margin brand vs a 5%-margin retailer), so it is shown for reference and
    # only used as the fair value if nothing better is available.
    reference = {}
    evs = peer_med("enterpriseToRevenue")
    if evs and rev:
        v_evs = (evs * rev - net_debt) / shares
        if np.isfinite(v_evs) and v_evs > 0:
            reference["Peer EV/Sales (reference only)"] = v_evs
    used = methods or {k.replace(" (reference only)", ""): x for k, x in reference.items()}
    if not used:
        return None
    fair = float(np.median(list(used.values())))
    return dict(methods=used, reference=reference if methods else {}, fair=fair, mos=fair / price - 1, wacc=wacc,
                g0=g0, beta=beta, grid=grid, implied_wacc=imp_w, lbo=lbo)


# ============================================================================
# Stage 3: Pairs trading (Engle-Granger + walk-forward backtest)
# ============================================================================
def ols(y, x):
    X = np.column_stack([np.ones_like(x), x])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def adf_t(e, lags=1):
    """Dickey-Fuller t-stat on residuals (no constant), `lags` augmenting terms."""
    de = np.diff(e)
    n = len(de) - lags
    X = np.column_stack([e[lags:len(e) - 1]] + [de[lags - k:len(de) - k] for k in range(1, lags + 1)])
    y = de[lags:]
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ coef
    cov = resid @ resid / (n - X.shape[1]) * np.linalg.inv(X.T @ X)
    return coef[0] / math.sqrt(cov[0, 0]), 1 + coef[0]


COINT_5PCT = -3.34   # MacKinnon asymptotic critical value, 2 series + constant
CRIT = {"1%": -3.90, "5%": -3.34, "10%": -3.04}


def fit_pair(ly, lx):
    a, b = ols(ly, lx)
    e = ly - a - b * lx
    t, phi = adf_t(e)
    hl = -math.log(2) / math.log(phi) if 0 < phi < 1 else float("inf")
    return a, b, e, t, hl


def screen_pairs(P, target, cands, formation, crit=COINT_5PCT, max_hl=120):
    """Rank candidate peers by Engle-Granger t-stat (most negative first). Returns list of dicts.
    `why` lists every criterion a candidate fails, so a rejected pair is never a black box."""
    rows = []
    for c in cands:
        if c not in P:
            continue
        _, y, x = P.pair(target, c)
        y, x = np.log(y[-formation:]), np.log(x[-formation:])
        if len(y) < formation * 0.8:
            continue
        a, b, e, t, hl = fit_pair(y, x)
        fails = []
        if not t < crit:
            fails.append(f"t-stat {t:.2f} is not below {crit:.2f} (no statistical cointegration)")
        if not 0.2 < b < 3:
            fails.append(f"hedge ratio {b:.2f} outside 0.2-3")
        if not 3 <= hl <= max_hl:
            fails.append("half-life " + ("n/a (no mean reversion)" if not np.isfinite(hl) else f"{hl:.0f}d")
                         + f" outside 3-{max_hl}d")
        rows.append(dict(peer=c, tstat=float(t), beta=float(b), half_life=float(hl),
                         corr=float(np.corrcoef(np.diff(y), np.diff(x))[0, 1]),
                         ok=not fails, why="passes" if not fails else "; ".join(fails)))
    return sorted(rows, key=lambda r: r["tstat"])


def pairs_backtest(ly, lx, formation=252, trade=63, entry=2.0, exit_=0.5, stop=4.0, cost_bps=5,
                   crit=COINT_5PCT, require_coint=True):
    """Walk-forward: fit on `formation` days, trade the next `trade`, repeat. With require_coint=False every
    quarter with a sane hedge ratio is traded and the net-of-cost P&L is the evidence; with True only quarters
    whose formation window passes the cointegration test are traded."""
    n = len(ly)
    ry, rx = np.diff(ly, prepend=ly[0]), np.diff(lx, prepend=lx[0])
    pos, beta = np.zeros(n), np.ones(n)
    zfull = np.full(n, np.nan)                             # z-score, only where a window is cointegrated
    windows = coint_windows = traded = 0
    s = formation
    while s < n - 1:
        end = min(s + trade, n - 1)
        a, b, e, t, hl = fit_pair(ly[s - formation:s], lx[s - formation:s])
        windows += 1
        sig = bool(t < crit)
        coint_windows += sig
        if (sig or not require_coint) and 0.2 < b < 3:
            traded += 1
            mu, sd = e.mean(), e.std()
            z = (ly[s:end] - a - b * lx[s:end] - mu) / sd
            zfull[s:end] = z
            cur = 0
            for k, zk in enumerate(z):                     # signal at close of day s+k ...
                if cur == 0 and entry < abs(zk) < stop:
                    cur = 1 if zk < 0 else -1              # +1 = long y / short x
                elif cur == 1 and (zk > -exit_ or zk < -stop):
                    cur = 0
                elif cur == -1 and (zk < exit_ or zk > stop):
                    cur = 0
                if k == len(z) - 1:
                    cur = 0                                # flat before re-fitting
                pos[s + k + 1] = cur                       # ... is held over day s+k+1
                beta[s + k + 1] = b
        s = end
    gross = pos * (ry - beta * rx) / (1 + beta)
    cost = np.abs(np.diff(pos, prepend=0)) * cost_bps / 1e4
    daily = gross - cost

    # per-trade stats
    trades, tp, inpos = [], 0.0, False
    for i in range(n):
        if pos[i] != 0:
            tp += daily[i]
            inpos = True
        if inpos and (pos[i] == 0 or i == n - 1):
            trades.append(tp)
            tp, inpos = 0.0, False
    return dict(daily=daily, windows=windows, coint_windows=coint_windows, traded_windows=traded,
                trades=np.array(trades), z=zfull, pos=pos)


def perf(daily):
    vol = daily.std() * math.sqrt(TD)
    eq = np.cumprod(1 + daily)
    return dict(ann=daily.mean() * TD, vol=vol, sharpe=(daily.mean() * TD / vol) if vol > 0 else 0.0,
                maxdd=float((eq / np.maximum.accumulate(eq) - 1).min()))


# ============================================================================
# Orchestration: runs all three stages and returns everything the UI displays
# ============================================================================
FUND_KEYS = ["sharesOutstanding", "totalRevenue", "revenueGrowth", "freeCashflow", "ebitda", "trailingEps",
             "totalDebt", "totalCash", "beta", "trailingPE", "enterpriseToRevenue", "enterpriseToEbitda",
             "sector", "industry"]


def _d(x):
    """datetime64 -> 'YYYY-MM-DD'."""
    return str(x)[:10]


def run_pipeline(cfg, log=lambda m: None):
    t0 = time.time()
    logs, timings = [], {}

    def L(msg):
        line = f"[{time.time() - t0:6.1f}s] {msg}"
        logs.append(line)
        log(line)

    def stage(name, since):
        timings[name] = time.time() - since

    T = cfg["ticker"].upper().strip()
    peers_in = [p.upper() for p in cfg.get("peers") or []]
    f = None
    if peers_in:
        cands = peers_in
    else:
        sec0 = SECTOR.get(T)
        if not sec0 and not cfg["synthetic"]:
            f = load_fundamentals(T, False)                  # one lookup to learn the sector of an unlisted ticker
            sec0 = f.get("sector")
        same = [u for u in DEFAULT_UNIVERSE if u != T and sec0 and SECTOR.get(u) == sec0]
        cands = same if len(same) >= 3 else [u for u in DEFAULT_UNIVERSE if u != T]
        L("DATA  pair candidates: " + (f"{len(same)} same-sector names ({sec0})" if len(same) >= 3 else
                                       "sector unknown or too small, screening the full universe"))

    # ---- data ----
    ts = time.time()
    L(f"DATA  downloading {cfg['years']}y of prices for {T} + {len(cands)} candidate peers"
      + (" (synthetic)" if cfg["synthetic"] else " via yfinance"))
    px = load_prices(tuple([T] + cands), cfg["years"], cfg["synthetic"])
    if T not in px:
        raise ValueError(f"No price data returned for {T}. Check the ticker.")
    cands = [c for c in px.names if c != T]
    dates, vals = px.series(T)
    s0, r = float(vals[-1]), np.diff(np.log(vals))
    L(f"DATA  {T}: {len(vals)} days ({_d(dates[0])} -> {_d(dates[-1])}), last price {s0:,.2f}; "
      f"{len(cands)} peers with usable history")
    stage("Data", ts)
    res = dict(ticker=T, cfg=cfg, px=px, dates=dates, vals=vals, s0=s0, cands=cands)

    # ---- stage 1: Monte Carlo ----
    ts = time.time()
    L(f"MC    simulating {cfg['paths']:,} paths x 21 days (EWMA vol, block bootstrap, drift {cfg['drift']:.1%}/yr)")
    cum = mc_paths(r[-1260:], 21, n=cfg["paths"], annual_drift=cfg["drift"])
    prices = s0 * np.exp(cum)
    res["sums"] = {h: mc_summary(cum, s0, h) for h in (1, 5, 21)}
    res["bands"] = {q: np.quantile(prices, q, axis=0) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    res["sample_paths"], res["terminal"] = prices[:80], prices[:, -1]
    res["fut_dates"] = np.busday_offset(dates[-1], np.arange(22), roll="forward")
    L("MC    " + " | ".join(f"{h}d P(up)={res['sums'][h]['p_up']:.1%}" for h in (1, 5, 21)))
    res["wf"] = {}
    for h in (5, 21):
        L(f"MC    walk-forward test, {h}-day horizon (non-overlapping forecasts, re-simulated each time)")
        res["wf"][h] = mc_walkforward(dates, vals, h, band=cfg["mc_band"], cost_bps=cfg["cost_bps"])
        w = res["wf"][h]
        L("MC    " + (f"{w['n']} forecasts: acc {w['acc']:.1%} (always-up {w['acc_always_up']:.1%}), "
                      f"Brier skill {w['brier_skill']:+.3f}, 90% coverage {w['coverage90']:.1%}" if w
                      else "not enough history for walk-forward"))
    wf21, p21 = res["wf"][21], res["sums"][21]["p_up"]
    raw = 1 if p21 > 0.5 + cfg["mc_band"] else -1 if p21 < 0.5 - cfg["mc_band"] else 0
    mc_valid = bool(wf21 and wf21["brier_skill"] > 0 and 0.85 <= wf21["coverage90"] <= 0.95
                    and wf21["strat_sharpe"] > 0)
    why = ("walk-forward shows NO demonstrated edge -> vote withheld" if not mc_valid else
           "walk-forward OK, but P(up) is inside the neutral band" if raw == 0 else "walk-forward supports it")
    votes = {"Monte Carlo": raw if mc_valid else 0}
    notes = {"Monte Carlo": f"P(up, 21d) = {p21:.1%}; {why}"}
    res["mc_valid"] = mc_valid
    stage("Monte Carlo", ts)

    # ---- peer screen (feeds valuation peers and pairs) ----
    ts = time.time()
    crit, form = CRIT[cfg["signif"]], min(cfg["formation"], len(px) - 1)
    L(f"PAIRS screening {len(cands)} candidates for cointegration with {T} "
      f"(Engle-Granger, last {form}d, {cfg['signif']} level)")
    scr = screen_pairs(px, T, cands, form, crit=crit)
    res["scr"] = scr
    L(f"PAIRS {sum(x['ok'] for x in scr)} of {len(scr)} candidates pass the screen")
    stage("Peer screen", ts)

    # ---- stage 2: valuation ----
    ts = time.time()
    if f is None:
        f = load_fundamentals(T, cfg["synthetic"], s0)
    comps, (grp, sec) = valuation_peers(T, f.get("sector"))
    vpeers = list(dict.fromkeys(peers_in + comps))[:6]            # business-similar comps, not statistical twins
    if not vpeers:
        vpeers = [x["peer"] for x in scr[:5]]                     # unknown ticker: fall back to closest movers
    L(f"VAL   comps for multiples ({grp or sec or 'no group known'}): {', '.join(vpeers) or '(none)'}")
    pf = [load_fundamentals(p, cfg["synthetic"], float(px.series(p)[1][-1]) if p in px else s0) for p in vpeers]
    v = valuation(f, s0, pf, cfg["rf"], cfg["erp"])
    res.update(v=v, vpeers=vpeers, vgroup=(grp, sec),
               fund_inputs=[{"Field": k, "Value": str(f.get(k))} for k in FUND_KEYS],
               peer_mult=[{"Peer": p, "P/E": d.get("trailingPE"), "EV/Sales": d.get("enterpriseToRevenue"),
                           "EV/EBITDA": d.get("enterpriseToEbitda")} for p, d in zip(vpeers, pf)])
    if not v:
        L("VAL   not enough fundamental data (shares / FCF / peer multiples) -> no valuation")
        votes["Valuation"], notes["Valuation"] = 0, "insufficient data"
    else:
        L(f"VAL   WACC {v['wacc']:.2%}, g0 {v['g0']:.1%}; methods: "
          + ", ".join(f"{k} ${x:,.2f}" for k, x in v["methods"].items()))
        L(f"VAL   fair value ${v['fair']:,.2f} vs price ${s0:,.2f} -> margin of safety {v['mos']:+.1%}")
        base = f"fair ${v['fair']:,.2f} vs ${s0:,.2f} ({v['mos']:+.1%}) from {len(v['methods'])} method(s)"
        if v["implied_wacc"]:
            L(f"VAL   price-implied WACC {v['implied_wacc']:.2%} vs model {v['wacc']:.2%}")
        if len(v["methods"]) < 2:
            votes["Valuation"], notes["Valuation"] = 0, base + "; a single method is not enough to vote"
        elif abs(v["mos"]) > MAX_CREDIBLE_MOS:
            votes["Valuation"] = 0
            notes["Valuation"] = (base + f"; a gap beyond +/-{MAX_CREDIBLE_MOS:.0%} usually means the assumptions "
                                  "(discount rate, growth) are off, not a mispricing -> vote withheld")
        else:
            votes["Valuation"] = 1 if v["mos"] > cfg["mos"] else -1 if v["mos"] < -cfg["mos"] else 0
            notes["Valuation"] = base + "; current-snapshot fundamentals, not backtestable here"
    stage("Valuation", ts)

    # ---- stage 3: pairs backtest ----
    ts = time.time()
    pair_sig, pair_note = 0, "no peer to test"
    res.update(pair_results=[], best=None)
    req = cfg["require_coint"]
    good = [x for x in scr if x["ok"] or not req][:3]          # best-ranked peers; passing the screen is optional
    if not good:
        L("PAIRS no peer passes the screen and cointegration is required -> pairs leg abstains")
        pair_note = "no peer passes the cointegration screen (required by setting)"
    best_sr = -9
    for row in good:
        d, y, x = px.pair(T, row["peer"])
        if len(y) < form + 126:
            L(f"PAIRS {T}/{row['peer']}: only {len(y)} overlapping days, need {form + 126}; skipped")
            continue
        L(f"PAIRS walk-forward backtest {T}/{row['peer']} (fit {form}d, trade 63d, entry |z|>{cfg['entry']}, "
          f"exit |z|<{cfg['exit']}, {cfg['cost_bps']:g} bps, "
          + ("only cointegrated quarters)" if req else "every quarter)"))
        bt = pairs_backtest(np.log(y), np.log(x), formation=form, entry=cfg["entry"], exit_=cfg["exit"],
                            cost_bps=cfg["cost_bps"], crit=crit, require_coint=req)
        p = perf(bt["daily"])
        win = float((bt["trades"] > 0).mean()) if len(bt["trades"]) else 0.0
        pr = dict(peer=row["peer"], perf=p, win=win, n_trades=len(bt["trades"]), bt=bt, dates=d,
                  equity=np.cumprod(1 + bt["daily"]), tstat=row["tstat"], beta=row["beta"],
                  half_life=row["half_life"], ly=np.log(y), lx=np.log(x))
        res["pair_results"].append(pr)
        L(f"PAIRS {T}/{row['peer']}: Sharpe {p['sharpe']:.2f}, ann.ret {p['ann']:.2%}, maxDD {p['maxdd']:.1%}, "
          f"{pr['n_trades']} trades, cointegrated in {bt['coint_windows']}/{bt['windows']} quarters, "
          f"traded {bt['traded_windows']}")
        if p["sharpe"] > best_sr and pr["n_trades"] >= 8:
            best_sr, res["best"] = p["sharpe"], pr
    b = res["best"]
    if res["pair_results"] and b is None:
        pair_note = "too few trades (< 8) in the backtest to judge -> vote withheld"
    elif b:
        aa, bb, ee, tt, hl = fit_pair(b["ly"][-form:], b["lx"][-form:])
        mu, sd = ee.mean(), ee.std()
        z = (ee[-1] - mu) / sd
        cur_coint = bool(tt < crit and 0.2 < bb < 3)
        show_n = min(252, len(ee))
        res["spread"] = dict(dates=b["dates"][-show_n:], vals=ee[-show_n:], mu=mu, sd=sd, z=z, beta=bb, hl=hl,
                             coint_now=cur_coint)
        L(f"PAIRS current z-score vs {b['peer']}: {z:+.2f} (hedge ratio {bb:.2f}, half-life {hl:.0f}d, "
          f"{'cointegrated' if cur_coint else 'NOT cointegrated'} at {cfg['signif']} over the last {form}d)")
        tradable = best_sr > 0.5 and (cur_coint or not req)
        if tradable and z <= -cfg["entry"]:
            pair_sig = 1
        elif tradable and z >= cfg["entry"]:
            pair_sig = -1
        pair_note = (f"z = {z:+.2f} vs {b['peer']}; backtest Sharpe {best_sr:.2f}"
                     + ("" if best_sr > 0.5 else " (< 0.5 -> vote withheld)")
                     + ("" if cur_coint else f"; not cointegrated at {cfg['signif']} right now"))
    votes["Pairs"], notes["Pairs"] = pair_sig, pair_note
    stage("Pairs", ts)

    # ---- verdict ----
    tot = sum(votes.values())
    if tot >= 2 and min(votes.values()) >= 0:
        verdict = "LONG candidate"
    elif tot <= -2 and max(votes.values()) <= 0:
        verdict = "SHORT / avoid candidate"
    else:
        verdict = "NO TRADE: legs do not agree, or lack demonstrated edge"
    L(f"VERDICT votes {votes} -> score {tot:+d}/3 -> {verdict}")
    res.update(votes=votes, notes=notes, tot=tot, verdict=verdict, logs=logs, timings=timings)
    return res


# ============================================================================
# Streamlit UI
# ============================================================================
def _fmt_pct(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.1%}"


def _rnd(v, k=2):
    return round(v, k) if isinstance(v, (int, float)) and np.isfinite(v) else v


def render():
    import streamlit as st
    import plotly.graph_objects as go

    st.set_page_config(page_title="Quant Pipeline", layout="wide")

    # cache the slow network loaders (reassigning module names is picked up by run_pipeline)
    global load_prices, load_fundamentals
    if not getattr(load_prices, "__wrapped__", None):
        load_prices = st.cache_data(ttl=3600, show_spinner=False)(load_prices)
        load_fundamentals = st.cache_data(ttl=3600, show_spinner=False)(load_fundamentals)

    st.title("Quant Pipeline")
    st.caption("Monte Carlo  →  fundamental valuation  →  pairs trading  →  evidence-gated verdict")

    # ---------------- sidebar ----------------
    with st.sidebar:
        with st.form("inputs"):
            ticker = st.text_input("Ticker", "AAPL").strip().upper()
            peers = st.text_input("Peers (optional)", "", help="Space/comma separated. Blank = screen a default "
                                  "same-sector universe for cointegrated peers. Named peers are always backtested.")
            synthetic = st.checkbox("Synthetic data (offline test)", value=False)
            with st.expander("Settings"):
                years = st.slider("Years of history", 5, 15, 10)
                paths = st.select_slider("Monte Carlo paths", [5000, 10000, 20000, 50000], 20000)
                drift = st.number_input("Assumed annual drift", value=0.07, step=0.01, format="%.3f")
                rf = st.number_input("Risk-free rate", value=0.043, step=0.005, format="%.3f")
                erp = st.number_input("Equity risk premium", value=0.05, step=0.005, format="%.3f")
                cost = st.number_input("Costs (bps per notional traded)", value=5.0, step=1.0)
                entry = st.number_input("Pairs entry |z|", value=2.0, step=0.25)
                exit_ = st.number_input("Pairs exit |z|", value=0.5, step=0.25)
                band = st.number_input("MC neutral band around 50%", value=0.03, step=0.01, format="%.2f")
                mos = st.number_input("Valuation margin of safety to vote", value=0.15, step=0.05, format="%.2f")
                signif = st.select_slider("Cointegration significance", ["1%", "5%", "10%"], "10%",
                                          help="Looser = more pairs pass the screen, but more false positives.")
                formation = st.select_slider("Pairs fit window (days)", [252, 504, 756], 504,
                                             help="Longer = the cointegration test is more powerful, but the "
                                                  "hedge ratio adapts more slowly.")
                req = st.checkbox("Only trade quarters that pass the cointegration test", value=False,
                                  help="Off: every quarter is traded and the net-of-cost walk-forward P&L decides. "
                                       "On: stricter, but the test misses real pairs with slow mean reversion.")
            run = st.form_submit_button("Run pipeline", type="primary", width="stretch")
        st.caption("Not investment advice. Paper trade first.")

    if run:
        cfg = dict(ticker=ticker, peers=peers.replace(",", " ").split(), synthetic=synthetic, years=years,
                   paths=paths, drift=drift, rf=rf, erp=erp, cost_bps=cost, entry=entry, exit=exit_,
                   mc_band=band, mos=mos, signif=signif, formation=formation, require_coint=req)
        with st.status(f"Running pipeline for {ticker}...", expanded=True) as status:
            try:
                st.session_state["res"] = run_pipeline(cfg, log=st.write)
                status.update(label=f"Finished {ticker}", state="complete", expanded=False)
            except Exception as exc:
                st.session_state.pop("res", None)
                status.update(label="Failed", state="error")
                st.error(f"{type(exc).__name__}: {exc}")

    res = st.session_state.get("res")
    if not res:
        st.info("Enter a ticker in the sidebar and press **Run pipeline**. Every stage will be shown here.")
        return
    show(res, st, go)


def show(res, st, go):
    T, s0, cfg = res["ticker"], res["s0"], res["cfg"]
    v, votes = res["v"], res["votes"]
    sp = res.get("spread")
    dates, vals = res["dates"], res["vals"]

    # ---- headline ----
    c = st.columns(5)
    c[0].metric(f"{T} price", f"${s0:,.2f}")
    c[1].metric("P(up) 1 month", _fmt_pct(res["sums"][21]["p_up"]))
    c[2].metric("Fair value", f"${v['fair']:,.2f}" if v else "n/a", f"{v['mos']:+.1%}" if v else None)
    c[3].metric("Pair z-score", f"{sp['z']:+.2f}" if sp else "n/a")
    c[4].metric("Verdict", f"{res['tot']:+d}/3")
    (st.success if res["tot"] >= 2 else st.warning if res["tot"] <= -2 else st.info)(f"**{res['verdict']}**")

    tabs = st.tabs(["Process log", "1 · Data", "2 · Monte Carlo", "3 · Valuation", "4 · Pairs", "5 · Verdict"])

    # ---- process log ----
    with tabs[0]:
        st.code("\n".join(res["logs"]), language=None)
        st.dataframe([{"Stage": k, "Seconds": round(x, 2)} for k, x in res["timings"].items()],
                     hide_index=True, width="content")

    # ---- data ----
    with tabs[1]:
        st.write(f"**{T}**: {len(vals):,} trading days, {_d(dates[0])} to {_d(dates[-1])}. "
                 f"{len(res['cands'])} peer candidates with usable history.")
        fig = go.Figure(go.Scatter(x=dates, y=vals, name=T, line=dict(color="#1f4e79")))
        fig.update_layout(title=f"{T} adjusted close", height=360, margin=dict(t=40, b=20))
        st.plotly_chart(fig, width="stretch")
        ret = np.diff(np.log(vals))
        d = st.columns(4)
        d[0].metric("Annualized return", f"{ret.mean() * TD:.1%}")
        d[1].metric("Annualized vol", f"{ret.std() * math.sqrt(TD):.1%}")
        d[2].metric("Worst day", f"{ret.min():.1%}")
        d[3].metric("Best day", f"{ret.max():.1%}")
        if res["cands"]:
            top = res["cands"][:6] if cfg["peers"] else [x["peer"] for x in res["scr"][:6]] or res["cands"][:6]
            names = [T] + [p for p in top if p in res["px"]]
            nd, nm = res["px"].aligned(names)
            nm = nm / nm[0] * 100
            fig = go.Figure([go.Scatter(x=nd, y=nm[:, i], name=n_) for i, n_ in enumerate(names)])
            fig.update_layout(title="Target vs closest peers (rebased to 100)", height=340, margin=dict(t=40, b=20))
            st.plotly_chart(fig, width="stretch")

    # ---- Monte Carlo ----
    with tabs[2]:
        st.markdown("**Method.** Filtered historical simulation: returns are standardized by EWMA volatility, "
                    "re-sampled in 5-day blocks to keep shock clustering, and re-scaled by each path's own evolving "
                    f"volatility. Drift is fixed at {cfg['drift']:.1%}/yr rather than extrapolated from history.")
        st.dataframe([{"Horizon": n_, "P(up)": _fmt_pct(res["sums"][h]["p_up"]),
                       "Expected return": f"{res['sums'][h]['exp_ret']:.2%}",
                       "5th pct": f"${res['sums'][h]['p05']:,.2f}", "Median": f"${res['sums'][h]['p50']:,.2f}",
                       "95th pct": f"${res['sums'][h]['p95']:,.2f}"}
                      for h, n_ in ((1, "1 day"), (5, "1 week"), (21, "1 month"))],
                     hide_index=True, width="stretch")

        hd, hv = dates[-120:], vals[-120:]
        fd, b = res["fut_dates"], res["bands"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hd, y=hv, name="History", line=dict(color="#1f4e79")))
        for pth in res["sample_paths"][:60]:
            fig.add_trace(go.Scatter(x=fd, y=np.r_[s0, pth], mode="lines", showlegend=False,
                                     line=dict(width=0.6, color="rgba(120,120,120,0.18)"), hoverinfo="skip"))
        for lo_, hi_, nm, col in ((0.05, 0.95, "5-95%", "rgba(31,78,121,0.12)"),
                                  (0.25, 0.75, "25-75%", "rgba(31,78,121,0.25)")):
            fig.add_trace(go.Scatter(x=fd, y=np.r_[s0, b[hi_]], mode="lines", line=dict(width=0), showlegend=False,
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=fd, y=np.r_[s0, b[lo_]], mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor=col, name=nm, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fd, y=np.r_[s0, b[0.5]], name="Median", line=dict(color="#c0392b", width=2)))
        fig.update_layout(title="21-day simulated price paths", height=420, margin=dict(t=40, b=20))
        st.plotly_chart(fig, width="stretch")

        term = res["terminal"]
        fig = go.Figure(go.Histogram(x=term, nbinsx=60, marker_color="#1f4e79", opacity=0.8))
        for xv, nm in ((s0, "Price now"), (np.quantile(term, .05), "5%"), (np.quantile(term, .95), "95%")):
            fig.add_vline(x=xv, line_dash="dash", annotation_text=nm)
        fig.update_layout(title="Distribution of price after 21 days", height=320, margin=dict(t=40, b=20),
                          showlegend=False)
        st.plotly_chart(fig, width="stretch")

        st.subheader("How well would this simulator have done on this stock?")
        st.caption("Each forecast was made using only data available at the time, then compared with what happened. "
                   "Forecasts do not overlap.")
        wrows = []
        for h in (5, 21):
            w = res["wf"][h]
            if w:
                wrows.append({"Horizon": f"{h}d", "Forecasts": w["n"], "Direction accuracy": _fmt_pct(w["acc"]),
                              "Always-up accuracy": _fmt_pct(w["acc_always_up"]),
                              "Brier skill (>0 good)": round(w["brier_skill"], 3),
                              "90% interval coverage": _fmt_pct(w["coverage90"]),
                              "Signal trades": w["trades"], "Signal Sharpe": round(w["strat_sharpe"], 2),
                              "Buy&hold Sharpe": round(w["bh_sharpe"], 2)})
        if wrows:
            st.dataframe(wrows, hide_index=True, width="stretch")
            hsel = st.radio("Show charts for horizon", [5, 21], index=1, horizontal=True, key="wfh")
            w = res["wf"][hsel]
            g1, g2 = st.columns(2)
            chunks = np.array_split(np.argsort(w["p"]), 5)                   # 5 equal-count buckets by P(up)
            cal_p = [w["p"][i].mean() for i in chunks if len(i)]
            cal_up = [(w["real"][i] > 0).mean() for i in chunks if len(i)]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0.3, 0.7], y=[0.3, 0.7], name="Perfect", line=dict(dash="dash", color="grey")))
            fig.add_trace(go.Scatter(x=cal_p, y=cal_up, mode="lines+markers", name="Observed",
                                     line=dict(color="#1f4e79")))
            fig.update_layout(title="Calibration: predicted P(up) vs frequency it went up", height=330,
                              xaxis_title="Predicted P(up)", yaxis_title="Realized up-frequency",
                              margin=dict(t=40, b=20))
            g1.plotly_chart(fig, width="stretch")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=w["dates"], y=np.cumsum(w["strat"]), name="MC signal (net of costs)",
                                     line=dict(color="#1f4e79")))
            fig.add_trace(go.Scatter(x=w["dates"], y=np.cumsum(w["real"]), name="Buy & hold",
                                     line=dict(color="grey")))
            fig.update_layout(title="Cumulative log return of acting on the signal", height=330,
                              margin=dict(t=40, b=20))
            g2.plotly_chart(fig, width="stretch")
        else:
            st.warning("Not enough history for a walk-forward test. Increase years of history.")
        st.info("Direction accuracy near 50% is normal for liquid stocks. Treat the simulator as a risk-range "
                "tool; a directional vote is only allowed if it beats the base rate in this test.")

    # ---- valuation ----
    with tabs[3]:
        if not v:
            st.warning("Not enough fundamental data to value this company (needs shares outstanding, and free "
                       "cash flow or peer multiples). Try specifying peers, or a company with positive FCF.")
        else:
            m = st.columns(5)
            m[0].metric("Model WACC", f"{v['wacc']:.2%}")
            m[1].metric("Price-implied WACC", _fmt_pct(v["implied_wacc"]) if v["implied_wacc"] else "n/a",
                        help="The discount rate at which the DCF equals today's price. If it is far below the model "
                             "WACC, the market is pricing in lower risk or faster growth than the model assumes.")
            m[2].metric("Beta (clipped)", f"{v['beta']:.2f}")
            m[3].metric("Starting growth", f"{v['g0']:.1%}")
            m[4].metric("Margin of safety", f"{v['mos']:+.1%}",
                        help="Fair value ÷ price − 1. Negative means the model values the stock below its price. "
                             "It is NOT a profit margin.")
            if abs(v["mos"]) > MAX_CREDIBLE_MOS:
                st.warning(f"A gap of {v['mos']:+.0%} is larger than ±{MAX_CREDIBLE_MOS:.0%}. That usually means the "
                           "model's assumptions (discount rate, growth, a one-off cash flow) differ from what the "
                           "market is pricing, not that the stock is mispriced. The valuation vote is withheld. "
                           "Check the price-implied WACC and the sensitivity grid below.")
            if len(v["methods"]) < 2:
                st.warning("Only one valuation method could be computed, so no vote is cast. Name more peers or "
                           "use a company with positive free cash flow and published multiples.")
            st.caption(f"Cost of equity = {cfg['rf']:.1%} + beta × {cfg['erp']:.1%}. Growth fades linearly to 2.5% "
                       "over 10 years, then a Gordon terminal value. Multiples use the median of business-similar "
                       f"comps ({', '.join(res['vpeers']) or 'none'}). Fair value = median of the methods below.")
            st.dataframe([{"Method": k, "$/share": round(x, 2), "vs price": f"{x / s0 - 1:+.1%}"}
                          for k, x in v["methods"].items()], hide_index=True, width="content")
            for k, x in (v.get("reference") or {}).items():
                st.caption(f"{k}: ${x:,.2f} ({x / s0 - 1:+.1%}). Context only; EV/Sales ignores margin differences.")
            lb = v.get("lbo")
            if lb:
                irr = _fmt_pct(lb["irr_at_offer"]) if lb["irr_at_offer"] is not None else "n/a"
                st.caption(f"PE lens: with {lb['lev']:.0f}x leverage, a {lb['hold']}-year hold and exit at "
                           f"{lb['exit_mult']:.1f}x EBITDA, a sponsor could pay up to ${lb['max_price']:,.2f}/share "
                           f"and still earn {lb['target_irr']:.0%}. Paying a {lb['premium']:.0%} premium "
                           f"(${lb['offer']:,.2f}) would return {irr} IRR on a {lb['equity_pct']:.0%} equity "
                           "cheque. Approximate screen, not a deal model.")
            names, mv = list(v["methods"]) + ["Fair value (median)"], list(v["methods"].values()) + [v["fair"]]
            fig = go.Figure(go.Bar(x=names, y=mv, marker_color=["#7f8c8d"] * (len(names) - 1) + ["#1f4e79"],
                                   text=[f"${x:,.0f}" for x in mv], textposition="outside"))
            fig.add_hline(y=s0, line_dash="dash", line_color="#c0392b", annotation_text=f"Price ${s0:,.2f}")
            fig.update_layout(title="Value per share by method", height=380, margin=dict(t=40, b=20))
            st.plotly_chart(fig, width="stretch")
            if v["grid"] is not None:
                g = v["grid"]
                fig = go.Figure(go.Heatmap(z=g["values"], x=g["cols"], y=g["rows"], zmid=s0,
                                           colorscale="RdYlGn", text=np.round(g["values"], 0),
                                           texttemplate="$%{text}", showscale=False))
                fig.update_layout(title="DCF sensitivity ($/share; green = above current price)", height=300,
                                  margin=dict(t=40, b=20))
                st.plotly_chart(fig, width="stretch")
            a1, a2 = st.columns(2)
            a1.write("**Company inputs (yfinance snapshot)**")
            a1.dataframe(res["fund_inputs"], hide_index=True, width="stretch")
            a2.write("**Peer multiples**")
            a2.dataframe([{k: _rnd(x) for k, x in row.items()} for row in res["peer_mult"]],
                         hide_index=True, width="stretch")
            st.warning("These are today's fundamentals, not point-in-time history, so this leg cannot be "
                       "honestly backtested here. Treat it as a cross-check, not a proven signal.")

    # ---- pairs ----
    with tabs[4]:
        scr = res["scr"]
        if not scr:
            st.warning("No peers had enough overlapping history to screen.")
        else:
            st.write(f"**Cointegration screen** (Engle-Granger on log prices, last "
                     f"{min(cfg['formation'], len(res['px']) - 1)} days, {cfg['signif']} level). A pair passes with "
                     f"t-stat < {CRIT[cfg['signif']]:.2f}, hedge ratio 0.2–3 and half-life 3–120 days.")
            st.dataframe([{**{k: _rnd(x, 3) for k, x in row.items()}, "ok": "yes" if row["ok"] else "no"}
                          for row in scr[:10]], hide_index=True, width="stretch")
            st.caption("**Read this before trusting a 'no'.** In a simulation of this exact test, a pair that truly "
                       "mean-reverts with a 20-day half-life passed the 5% test only about half the time on two "
                       "years of data, and a 40-day half-life only about 1 time in 5. Many real pairs revert "
                       "slowly, so a failed screen means 'not proven', not 'not related'. That is why the "
                       "walk-forward backtest below can still test them. Screening many peers also produces some "
                       "false positives by chance.")
        prs = res["pair_results"]
        if not prs:
            st.warning("No peer was backtested: either none passed the screen while 'only trade cointegrated "
                       "quarters' is on, or there was too little overlapping history.")
        else:
            st.write(f"**Walk-forward backtest** (fit hedge ratio on {cfg['formation']} days, trade the next 63, "
                     f"repeat; entry "
                     f"|z| > {cfg['entry']}, exit |z| < {cfg['exit']}, stop |z| > 4, {cfg['cost_bps']:g} bps costs)")
            st.dataframe([{
                "Pair": f"{T}/{p['peer']}", "Ann. return": _fmt_pct(p["perf"]["ann"]),
                "Vol": _fmt_pct(p["perf"]["vol"]), "Sharpe": round(p["perf"]["sharpe"], 2),
                "Max drawdown": _fmt_pct(p["perf"]["maxdd"]), "Trades": p["n_trades"],
                "Win rate": f"{p['win']:.0%}",
                "Cointegrated quarters": f"{p['bt']['coint_windows']}/{p['bt']['windows']}",
                "Traded quarters": f"{p['bt']['traded_windows']}/{p['bt']['windows']}"} for p in prs],
                hide_index=True, width="stretch")
            fig = go.Figure([go.Scatter(x=p["dates"], y=p["equity"], name=f"{T}/{p['peer']}") for p in prs])
            fig.update_layout(title="Equity curve (growth of $1, on capital deployed)", height=340,
                              margin=dict(t=40, b=20))
            st.plotly_chart(fig, width="stretch")
            b = res["best"]
            if b:
                z = b["bt"]["z"]
                fig = go.Figure(go.Scatter(x=b["dates"], y=z, name="z-score", line=dict(color="#1f4e79")))
                for yv, col in ((cfg["entry"], "#c0392b"), (-cfg["entry"], "#c0392b"),
                                (cfg["exit"], "#7f8c8d"), (-cfg["exit"], "#7f8c8d")):
                    fig.add_hline(y=yv, line_dash="dash", line_color=col)
                longs = np.where(b["bt"]["pos"] == 1, z, np.nan)
                shorts = np.where(b["bt"]["pos"] == -1, z, np.nan)
                fig.add_trace(go.Scatter(x=b["dates"], y=longs, mode="markers", name=f"Long {T} / short peer",
                                         marker=dict(color="#27ae60", size=4)))
                fig.add_trace(go.Scatter(x=b["dates"], y=shorts, mode="markers", name=f"Short {T} / long peer",
                                         marker=dict(color="#c0392b", size=4)))
                fig.update_layout(title=f"Best pair {T}/{b['peer']}: spread z-score and positions "
                                        "(gaps = quarters not traded)", height=360,
                                  margin=dict(t=40, b=20))
                st.plotly_chart(fig, width="stretch")
                if len(b["bt"]["trades"]):
                    fig = go.Figure(go.Histogram(x=b["bt"]["trades"] * 100, nbinsx=25, marker_color="#1f4e79"))
                    fig.update_layout(title="Per-trade return distribution (%)", height=280,
                                      margin=dict(t=40, b=20), showlegend=False)
                    st.plotly_chart(fig, width="stretch")
            if sp:
                fig = go.Figure(go.Scatter(x=sp["dates"], y=sp["vals"], name="Spread", line=dict(color="#1f4e79")))
                for k_ in (-2, -1, 0, 1, 2):
                    fig.add_hline(y=sp["mu"] + k_ * sp["sd"], line_dash="dot" if k_ else "solid",
                                  line_color="#7f8c8d")
                fig.update_layout(title=f"Current spread, last 252 days (z now = {sp['z']:+.2f}, hedge ratio "
                                        f"{sp['beta']:.2f}, half-life {sp['hl']:.0f}d)", height=320,
                                  margin=dict(t=40, b=20))
                st.plotly_chart(fig, width="stretch")

    # ---- verdict ----
    with tabs[5]:
        st.write("A leg only gets a vote if it passed its own test. +1 = bullish, −1 = bearish, 0 = no vote.")
        st.dataframe([{"Leg": k, "Vote": f"{x:+d}", "Why": res["notes"][k]} for k, x in votes.items()],
                     hide_index=True, width="stretch")
        (st.success if res["tot"] >= 2 else st.warning if res["tot"] <= -2 else st.info)(
            f"Score {res['tot']:+d}/3 → **{res['verdict']}**")
        with st.expander("Limitations (read before acting on anything here)", expanded=True):
            st.markdown(
                "- Daily and weekly direction is close to a coin flip on liquid stocks. 50–54% accuracy is a good "
                "result. Edge comes from valuation gaps, spreads, sizing and costs, not from calling direction.\n"
                "- The valuation leg uses a current yfinance snapshot, not point-in-time fundamentals, so it is not "
                "backtested. Doing that properly needs a paid point-in-time dataset.\n"
                "- The peer choice uses the full history even though the backtest is walk-forward, and screening many "
                "peers inflates false positives.\n"
                "- Costs are a flat bps assumption. Real spreads, borrow fees on shorts and slippage can be larger.\n"
                "- Not investment advice. Paper trade first.")


# ============================================================================
# Entry point: `python quant_app.py` launches Streamlit; `streamlit run quant_app.py` renders directly
# ============================================================================
def _in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if _in_streamlit():
        render()
    else:
        import webbrowser
        port = "8501"
        proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", __file__, "--server.headless", "true",
                                 "--server.port", port, "--browser.gatherUsageStats", "false"])
        time.sleep(3)
        webbrowser.open(f"http://localhost:{port}")
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()