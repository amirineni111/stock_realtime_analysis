from __future__ import annotations
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .config import AppSettings
from .models import ArmedSignal, StockBar, StockQuote, StockSnapshot, ScanRequest, ScanSummary
from .yf_client import YFClient, DataFetchError
from .storage import Storage
from .tickers import BENCHMARK
from .indicators import (
    compute_all,
    compute_trend_direction,
    detect_sr_levels,
    range_high_low,
    window_high_low,
)
from .signals import market_trend, score_ticker, MIN_TARGET_PCT
from .features import build_features, FEATURE_VERSION
from .market_hours import (
    current_market_phase,
    market_open_today_utc,
    opening_range_end_utc,
    minutes_since_open,
    minutes_to_close,
)
from .relative_strength import calculate_rs, rs_assessment, rs_bonus

# Reused across scans within one Streamlit session so the 1h/1d TTL caches survive.
_shared_client = YFClient()

# Minutes after the 09:30 open during which actionable signals are NOT armed for
# forward-testing (they still display in the grid). See run_scan for rationale.
OPEN_CHOP_MINUTES = 60


def _prev_session_close(d1_dicts: List[dict], as_of: str) -> Optional[float]:
    """Previous session's daily close relative to ``as_of`` (skips the daily bar of
    the same session so intraday change is measured against yesterday)."""
    if not d1_dicts:
        return None
    if as_of and d1_dicts[-1].get("timestamp", "")[:10] == as_of[:10]:
        return d1_dicts[-2]["close"] if len(d1_dicts) >= 2 else None
    return d1_dicts[-1]["close"]


def _avg_dollar_volume(d1_dicts: List[dict], days: int = 20) -> Optional[float]:
    recent = d1_dicts[-days:]
    if not recent:
        return None
    values = [b["close"] * b["volume"] for b in recent]
    return round(sum(values) / len(values), 0)


def _load_model(storage: Storage, shadow: bool = False):
    """
    The active (gating) model, or with ``shadow=True`` the shadow (logging-only) one.

    Returns None when the loop has not been trained yet, or when the stored model
    was trained against a different feature contract.
    """
    try:
        payload = (
            storage.load_shadow_model_json() if shadow
            else storage.load_active_model_json()
        )
        if not payload:
            return None
        from .model import StockModel
        model = StockModel.from_json(payload)
        # A model trained on a different feature contract would be silently
        # misaligned — refuse it rather than serve garbage probabilities.
        if model.feature_version != FEATURE_VERSION:
            return None
        return model
    except Exception:
        return None


def spy_day_change(spy_5m: List[dict], spy_1d: List[dict]) -> Optional[float]:
    """SPY's change vs its previous session close — the relative-strength anchor."""
    if not spy_5m or not spy_1d:
        return None
    spy_prev = _prev_session_close(spy_1d, spy_5m[-1]["timestamp"])
    if not spy_prev:
        return None
    return round((spy_5m[-1]["close"] - spy_prev) / spy_prev * 100, 3)


def analyze_ticker(
    ticker: str,
    bar_dicts: List[dict],
    h1_dicts: List[dict],
    d1_dicts: List[dict],
    spy_change_pct: Optional[float],
    min_avg_dollar_volume: float,
    now: Optional[datetime] = None,
    model=None,
    shadow_model=None,
    signal_params: Optional[dict] = None,
) -> dict:
    """
    Everything the scanner decides about one ticker, from bars alone.

    Pure with respect to I/O: no fetching, no storage, and the clock comes in as
    ``now`` (None = wall clock). That is what lets ``stocks.backtest`` replay history
    through exactly the code that runs live — a backtest of a re-implementation
    only tests the re-implementation.

    ``signal_params`` is forwarded to ``score_ticker`` (e.g. a different
    ``max_entry_range_pos``) so the backtester can compare rule variants.

    Returns {"indicators", "scoring", "features", "context", "model_error"}.
    """
    phase = current_market_phase(now)
    open_utc = market_open_today_utc(now)
    or_end_utc = opening_range_end_utc(now)
    mins_open = minutes_since_open(now)
    mins_close = minutes_to_close(now)

    indicators = compute_all(bar_dicts)
    as_of = bar_dicts[-1]["timestamp"]
    last = indicators.get("close")

    # Day range since the 09:30 open, EXCLUDING the current bar so its own
    # extreme can actually be "broken". Falls back to a rolling 4h window
    # (48 5m bars) outside market hours or when no session bars exist yet.
    prior_dicts = bar_dicts[:-1] if len(bar_dicts) > 1 else bar_dicts
    day_high, day_low = range_high_low(prior_dicts, open_utc)
    if day_high is None or day_low is None:
        recent = prior_dicts[-48:] if len(prior_dicts) >= 48 else prior_dicts
        day_high = max(b["high"] for b in recent)
        day_low = min(b["low"] for b in recent)
    or_high, or_low = window_high_low(bar_dicts, open_utc, or_end_utc)
    indicators["day_high"] = day_high
    indicators["day_low"] = day_low
    indicators["or_high"] = or_high
    indicators["or_low"] = or_low

    hourly_direction = compute_trend_direction(h1_dicts) if h1_dicts else None
    daily_direction = compute_trend_direction(d1_dicts) if d1_dicts else None

    # Replace the noisy 5-min "day change" with change vs the previous
    # session's daily close — this also drives relative strength vs SPY.
    prev_close = _prev_session_close(d1_dicts, as_of)
    if prev_close and last:
        indicators["day_change_pct"] = round((last - prev_close) / prev_close * 100, 3)

    avg_dollar_volume = _avg_dollar_volume(d1_dicts)

    # S/R levels from daily (longer-term structure) + hourly (shorter-term)
    sr_levels: List[dict] = []
    if d1_dicts:
        sr_levels += detect_sr_levels(d1_dicts, lookback=50)
    if h1_dicts:
        sr_levels += detect_sr_levels(h1_dicts, lookback=30)
    sr_levels.sort(key=lambda x: x["strength"], reverse=True)

    # Relative strength vs SPY. Folded into the score (rather than added
    # afterwards) so the number that drives the decision, the number shown
    # on the dashboard, and the number the model trains on are all the same.
    rs = calculate_rs(indicators.get("day_change_pct"), spy_change_pct)
    assessment = rs_assessment(rs)

    def _score(prob: Optional[float], bonus: float) -> dict:
        return score_ticker(
            ticker=ticker,
            last=last,
            avg_dollar_volume=avg_dollar_volume,
            indicators=indicators,
            phase=phase,
            minutes_since_open=mins_open,
            minutes_to_close=mins_close,
            min_avg_dollar_volume=min_avg_dollar_volume,
            hourly_direction=hourly_direction,
            daily_direction=daily_direction,
            sr_levels=sr_levels,
            model_prob=prob,
            strength_bonus=bonus,
            **(signal_params or {}),
        )

    # RS alignment is judged against the raw directional read, not against
    # the first-pass label — a countertrend setup downgraded to WATCH_ONLY
    # still has a direction, and keying off the label would silently zero
    # the bonus.
    base = _score(None, 0.0)
    dom = base.get("dominant")
    bonus = rs_bonus(
        assessment,
        "STRONG_BUY" if dom == "LONG" else ("STRONG_SHORT" if dom == "SHORT" else "WATCH_ONLY"),
    )
    scoring = _score(None, bonus) if bonus else base

    # Features are built for every directional setup whether or not a model
    # exists yet. Building them only when a model was loaded would deadlock
    # the loop: no model means no logged features, which means no training
    # data, which means a model can never be trained.
    feats: Optional[dict] = None
    model_error: Optional[str] = None
    if scoring.get("dominant") in ("LONG", "SHORT"):
        direction = 1 if scoring["dominant"] == "LONG" else -1
        feat_snap = {
            **indicators, **scoring,
            "stop_pct": scoring.get("prov_stop_pct"),
            "hourly_direction": hourly_direction,
            "daily_direction": daily_direction,
            "avg_dollar_volume": avg_dollar_volume,
            "rs_vs_spy": rs,
            "as_of": as_of,
        }
        feats = build_features(feat_snap, direction)

        scorer = model or shadow_model
        if scorer is not None:
            model_prob: Optional[float]
            try:
                model_prob = round(scorer.predict_proba(feats), 4)
            except Exception as exc:
                model_error = f"Model scoring failed: {exc}"
                model_prob = None
            if model_prob is not None:
                if model is not None:
                    scoring = _score(model_prob, bonus)
                else:
                    # Shadow: record the probability and the bar it would have
                    # had to clear, but leave trade_signal exactly as the rules
                    # set it. Rescoring here would re-introduce the veto by the
                    # back door.
                    scoring = {**scoring, "model_prob": model_prob}

    return {
        "indicators": indicators,
        "scoring": scoring,
        "features": feats,
        "model_error": model_error,
        "context": {
            "as_of": as_of,
            "last": last,
            "prev_close": prev_close,
            "avg_dollar_volume": avg_dollar_volume,
            "day_high": day_high,
            "day_low": day_low,
            "or_high": or_high,
            "or_low": or_low,
            "hourly_direction": hourly_direction,
            "daily_direction": daily_direction,
            "rs": rs,
            "assessment": assessment,
        },
    }


def run_scan(
    settings: AppSettings,
    storage: Storage,
    request: ScanRequest,
) -> ScanSummary:
    client = _shared_client
    summary = ScanSummary()
    scan_id = storage.start_scan(request.source)

    tickers = list(dict.fromkeys(request.tickers))
    fetch_list = tickers + ([BENCHMARK] if BENCHMARK not in tickers else [])

    # Three batched downloads per scan (1h/1d are TTL-cached inside the client).
    def _fetch(interval: str) -> Dict[str, List[StockBar]]:
        try:
            return client.get_bars(fetch_list, interval)
        except DataFetchError as exc:
            storage.log_ticker(scan_id, "ALL", None, str(exc))
            return {}

    bars_5m = _fetch("5m")
    bars_1h = _fetch("1h")
    bars_1d = _fetch("1d")

    phase = current_market_phase()
    mins_open = minutes_since_open()

    # SPY day change anchors the relative-strength post-pass.
    spy_change_pct = spy_day_change(
        [b.model_dump() for b in (bars_5m.get(BENCHMARK) or [])],
        [b.model_dump() for b in (bars_1d.get(BENCHMARK) or [])],
    )
    # Market regime from completed daily bars (the client drops today's forming one).
    regime_params = {
        "market_trend": market_trend([b.close for b in (bars_1d.get(BENCHMARK) or [])]),
        "stand_aside_in_downtrend": settings.market_regime_gate,
    }

    snapshots: List[StockSnapshot] = []
    quotes: List[StockQuote] = []
    bars_by_ticker: Dict[str, List[dict]] = {}
    features_by_ticker: Dict[str, dict] = {}

    # Loaded once per scan. None means the loop has not been trained yet, in which
    # case the scanner runs rules-only and simply logs features.
    model = _load_model(storage)
    # Only consulted when nothing is gating, so a shadow run is never mistaken for a
    # live one and the two can never both touch the same probability.
    shadow_model = _load_model(storage, shadow=True) if model is None else None

    for ticker in tickers:
        try:
            m5_bars = bars_5m.get(ticker) or []
            if not m5_bars:
                summary.errors += 1
                storage.log_ticker(scan_id, ticker, None, "No candle data")
                continue

            bar_dicts = [b.model_dump() for b in m5_bars]
            h1_dicts = [b.model_dump() for b in (bars_1h.get(ticker) or [])]
            d1_dicts = [b.model_dump() for b in (bars_1d.get(ticker) or [])]

            result = analyze_ticker(
                ticker, bar_dicts, h1_dicts, d1_dicts, spy_change_pct,
                request.min_avg_dollar_volume, model=model, shadow_model=shadow_model,
                signal_params=regime_params,
            )
            if result["model_error"]:
                storage.log_ticker(scan_id, ticker, None, result["model_error"])
            indicators = result["indicators"]
            scoring = result["scoring"]
            ctx = result["context"]
            if result["features"] is not None:
                features_by_ticker[ticker] = result["features"]
            as_of = ctx["as_of"]
            last = ctx["last"]
            prev_close = ctx["prev_close"]
            avg_dollar_volume = ctx["avg_dollar_volume"]
            day_high, day_low = ctx["day_high"], ctx["day_low"]
            or_high, or_low = ctx["or_high"], ctx["or_low"]
            hourly_direction = ctx["hourly_direction"]
            daily_direction = ctx["daily_direction"]
            rs, assessment = ctx["rs"], ctx["assessment"]

            snapshot = StockSnapshot(
                ticker=ticker,
                last=last,
                prev_close=prev_close,
                avg_dollar_volume=avg_dollar_volume,
                open=indicators.get("open"),
                high=indicators.get("high"),
                low=indicators.get("low"),
                close=indicators.get("close"),
                day_change_pct=indicators.get("day_change_pct"),
                rsi14=indicators.get("rsi14"),
                ema9=indicators.get("ema9"),
                ema20=indicators.get("ema20"),
                ema50=indicators.get("ema50"),
                macd=indicators.get("macd"),
                macd_signal=indicators.get("macd_signal"),
                macd_histogram=indicators.get("macd_histogram"),
                atr14=indicators.get("atr14"),
                adx14=indicators.get("adx14"),
                bb_upper=indicators.get("bb_upper"),
                bb_middle=indicators.get("bb_middle"),
                bb_lower=indicators.get("bb_lower"),
                bb_width_pct=indicators.get("bb_width_pct"),
                market_phase=scoring.get("market_phase"),
                day_high=day_high,
                day_low=day_low,
                or_high=or_high,
                or_low=or_low,
                momentum_score=scoring.get("momentum_score", 0.0),
                reversion_score=scoring.get("reversion_score", 0.0),
                breakout_score=scoring.get("breakout_score", 0.0),
                regime=scoring.get("regime"),
                total_score=scoring.get("total_score", 0.0),
                trade_signal=scoring.get("trade_signal", "AVOID"),
                signal_reason=scoring.get("signal_reason", ""),
                risk_notes=scoring.get("risk_notes", ""),
                as_of=as_of,
                suggested_entry=scoring.get("suggested_entry"),
                suggested_stop=scoring.get("suggested_stop"),
                suggested_target=scoring.get("suggested_target"),
                stop_dollars=scoring.get("stop_dollars"),
                target_dollars=scoring.get("target_dollars"),
                stop_pct=scoring.get("stop_pct"),
                rr_ratio=scoring.get("rr_ratio"),
                hourly_direction=hourly_direction,
                daily_direction=daily_direction,
                mtf_score=scoring.get("mtf_score", 0.0),
                mtf_confluence=scoring.get("mtf_confluence"),
                nearest_support=scoring.get("nearest_support"),
                nearest_resistance=scoring.get("nearest_resistance"),
                sr_score=scoring.get("sr_score", 0.0),
                at_key_level=scoring.get("at_key_level", False),
                blocked_ahead=scoring.get("blocked_ahead", False),
                sr_levels_json=scoring.get("sr_levels_json"),
                # Relative strength (folded into total_score above)
                rs_vs_spy=rs,
                spy_change_pct=spy_change_pct,
                rs_assessment=assessment,
                # Volume / structure / cost / model gating
                rel_volume=indicators.get("rel_volume"),
                extension_atr=scoring.get("extension_atr"),
                cost_pct=scoring.get("cost_pct"),
                cost_ratio=scoring.get("cost_ratio"),
                model_prob=scoring.get("model_prob"),
                required_prob=scoring.get("required_prob"),
            )
            snapshots.append(snapshot)
            bars_by_ticker[ticker] = bar_dicts
            summary.tickers_scanned += 1
            storage.log_ticker(scan_id, ticker, snapshot.trade_signal, None)
            if snapshot.trade_signal not in ("AVOID", "WATCH_ONLY"):
                summary.signals_found += 1

            # Quote derived from the same bars — no extra API call during a scan.
            if last is not None:
                last_date = as_of[:10]
                day_volume = sum(b["volume"] for b in bar_dicts if b["timestamp"][:10] == last_date)
                quotes.append(StockQuote(
                    ticker=ticker,
                    last=last,
                    prev_close=prev_close,
                    change_pct=indicators.get("day_change_pct"),
                    volume=day_volume,
                    as_of=as_of,
                ))
        except Exception as exc:
            summary.errors += 1
            storage.log_ticker(scan_id, ticker, None, str(exc))

    # Forward-evaluate previously-tracked signals against this scan's fresh bars,
    # then arm any new actionable signals.
    _ACTIONABLE = ("STRONG_BUY", "BUY_CANDIDATE", "STRONG_SHORT", "SHORT_CANDIDATE")
    # First-hour arming gate: forward-testing showed entries armed in the opening
    # hour were the biggest loss bucket (27% win rate, −0.33R/trade — removing them
    # flips the whole system positive). Signals still display; they just aren't
    # forward-tested as trades until the open chop settles.
    opening_chop = (
        phase == "REGULAR"
        and mins_open is not None
        and mins_open < OPEN_CHOP_MINUTES
    )
    # Regular-session gate: outside 09:30-16:00 ET the latest bar is stale (e.g. the
    # 15:55 bar re-scored by an evening dashboard refresh) and the entry can't be
    # taken at that price. The headless runner already skips these scans; this
    # stops the dashboard from arming, tracking and pushing them.
    market_open = phase == "REGULAR"
    for s in snapshots:
        ticker_bars = bars_by_ticker.get(s.ticker) or []
        if ticker_bars:
            try:
                storage.evaluate_tracked_signals(s.ticker, ticker_bars)
            except Exception as exc:
                storage.log_ticker(scan_id, s.ticker, None, f"Tracking eval failed: {exc}")
        # Thin-edge gate: a target under MIN_TARGET_PCT of entry is untradeable
        # noise after commissions/slippage — tracking it pollutes win-rate stats.
        thin_edge = (
            s.suggested_entry is not None
            and s.target_dollars is not None
            and s.suggested_entry > 0
            and (s.target_dollars / s.suggested_entry * 100) < MIN_TARGET_PCT
        )
        if (
            s.trade_signal in _ACTIONABLE
            and s.suggested_stop is not None
            and s.suggested_target is not None
            and ticker_bars
            and not thin_edge
            and not opening_chop
            and market_open
            and request.arm_signals
        ):
            direction = -1 if "SHORT" in s.trade_signal else 1
            try:
                tracking_id = storage.record_tracked_signal(
                    ticker=s.ticker,
                    signal=s.trade_signal,
                    direction=direction,
                    entry=s.suggested_entry,
                    stop=s.suggested_stop,
                    target=s.suggested_target,
                    stop_dollars=s.stop_dollars or 0.0,
                    target_dollars=s.target_dollars or 0.0,
                    atr14=s.atr14 or 0.0,
                    entry_ts=ticker_bars[-1]["timestamp"],
                    # The feature vector as it stood when the trade was armed. This
                    # is the row the next retrain learns from.
                    features=features_by_ticker.get(s.ticker),
                    feature_version=FEATURE_VERSION,
                    model_prob=s.model_prob,
                    required_prob=s.required_prob,
                    cost_pct=s.cost_pct,
                    cost_ratio=s.cost_ratio,
                    total_score=s.total_score,
                    adx14=s.adx14,
                    regime=s.regime,
                    market_phase=s.market_phase,
                    rs_vs_spy=s.rs_vs_spy,
                    model_mode=(
                        "active" if model is not None
                        else ("shadow" if shadow_model is not None else None)
                    ),
                )
                # A None id means dedupe/cooldown suppressed it — already alerted.
                if tracking_id is not None:
                    summary.armed.append(ArmedSignal(
                        tracking_id=tracking_id,
                        ticker=s.ticker,
                        signal=s.trade_signal,
                        entry=s.suggested_entry,
                        stop=s.suggested_stop,
                        target=s.suggested_target,
                        rr_ratio=s.rr_ratio,
                        total_score=s.total_score,
                        reason=s.signal_reason,
                        as_of=s.as_of,
                    ))
            except Exception as exc:
                storage.log_ticker(scan_id, s.ticker, None, f"Tracking record failed: {exc}")

    # Sort by score descending (RS is already folded into total_score)
    snapshots.sort(key=lambda s: s.total_score, reverse=True)
    storage.save_snapshots(scan_id, snapshots)

    if quotes:
        storage.save_quotes(quotes)

    storage.finish_scan(scan_id, summary)
    return summary
