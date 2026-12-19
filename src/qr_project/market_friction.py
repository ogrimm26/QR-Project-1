"""Market-friction hypotheses: liquidity, capacity, and terminal-event sensitivity.

The module deliberately separates observable liquidity inputs from proxies.
ADV is built from daily unadjusted close times volume and sampled as of each
formation date. Capacity constraints are applied to formation weights using
only that date's trailing ADV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qr_project.backtest import backtest_long_short, long_short_weights
from qr_project.hypotheses import SIGNAL_SPECS, _bh_adjust, _hac_mean_irregular
from qr_project.metrics import performance_summary
from qr_project.research import information_coefficients


def build_monthly_adv(
    daily_dollar_volume: pd.DataFrame,
    formation_dates: pd.DatetimeIndex,
    assets: pd.Index,
    *,
    window: int = 63,
    min_observations: int = 20,
) -> pd.DataFrame:
    """Build trailing average daily dollar volume known at each formation date."""
    if daily_dollar_volume.empty:
        raise ValueError("daily dollar-volume panel cannot be empty")
    if window < 1 or not 1 <= min_observations <= window:
        raise ValueError("invalid ADV window configuration")
    if not isinstance(daily_dollar_volume.index, pd.DatetimeIndex):
        raise ValueError("daily dollar-volume index must be a DatetimeIndex")
    if not daily_dollar_volume.index.is_monotonic_increasing:
        daily_dollar_volume = daily_dollar_volume.sort_index()
    if daily_dollar_volume.index.has_duplicates:
        raise ValueError("daily dollar-volume dates must be unique")
    panel = daily_dollar_volume.reindex(columns=assets).apply(pd.to_numeric, errors="coerce")
    panel = panel.where(np.isfinite(panel) & panel.ge(0.0))
    output = pd.DataFrame(np.nan, index=formation_dates, columns=assets)
    for date in formation_dates:
        history = panel.loc[panel.index <= date].tail(window)
        counts = history.notna().sum(axis=0)
        means = history.mean(axis=0)
        output.loc[date] = means.where(counts >= min_observations)
    return output


def cap_dollar_neutral_weights(
    weights: pd.DataFrame,
    adv: pd.DataFrame,
    *,
    capital: float = 10_000_000.0,
    participation_rate: float = 0.05,
    trading_days: int = 21,
) -> pd.DataFrame:
    """Cap each position at participation_rate × ADV × trading_days.

    Long and short sleeves are scaled to the smaller surviving gross exposure,
    preserving dollar neutrality without levering a constrained sleeve back up.
    Missing ADV means the asset is not investable in this capacity experiment.
    """
    if capital <= 0 or trading_days < 1 or not 0 < participation_rate <= 1:
        raise ValueError("invalid capital or participation configuration")
    if not weights.index.equals(adv.index) or not weights.columns.equals(adv.columns):
        raise ValueError("weights and ADV must have identical axes")
    clean_adv = adv.replace([np.inf, -np.inf], np.nan).where(adv >= 0.0)
    max_weight = clean_adv * (participation_rate * trading_days) / capital
    capped = weights.where(adv.notna(), 0.0).clip(
        lower=-np.inf, upper=np.inf
    )
    capped = np.sign(capped) * np.minimum(capped.abs(), max_weight.fillna(0.0))
    for date in weights.index:
        row = capped.loc[date]
        long_gross = float(row.clip(lower=0.0).sum())
        short_gross = float(-row.clip(upper=0.0).sum())
        matched = min(long_gross, short_gross)
        if long_gross > 0:
            row.loc[row > 0] *= matched / long_gross
        if short_gross > 0:
            row.loc[row < 0] *= matched / short_gross
        capped.loc[date] = row
    return capped


def _rank_ic_by_liquidity(
    signal: pd.DataFrame, target: pd.DataFrame, adv: pd.DataFrame,
    *, bucket_fraction: float = 1.0 / 3.0, min_assets: int = 5,
) -> tuple[pd.Series, pd.Series]:
    low_values, high_values = [], []
    for date in signal.index:
        sample = pd.concat({
            "signal": signal.loc[date],
            "target": target.loc[date],
            "adv": adv.loc[date],
        }, axis=1).replace([np.inf, -np.inf], np.nan).dropna()
        if len(sample) < 3 * min_assets or sample["adv"].nunique() < 3:
            low_values.append(np.nan)
            high_values.append(np.nan)
            continue
        liquidity_rank = sample["adv"].rank(method="first", pct=True)
        low = sample.loc[liquidity_rank <= bucket_fraction]
        high = sample.loc[liquidity_rank > 1.0 - bucket_fraction]
        def rank_ic(frame):
            if len(frame) < min_assets or frame["signal"].nunique() < 2 or frame["target"].nunique() < 2:
                return np.nan
            return float(spearmanr(frame["signal"], frame["target"]).statistic)
        low_values.append(rank_ic(low))
        high_values.append(rank_ic(high))
    return (
        pd.Series(low_values, index=signal.index, name="Low-ADV rank IC"),
        pd.Series(high_values, index=signal.index, name="High-ADV rank IC"),
    )


def _terminal_event_mask(actions: pd.DataFrame) -> pd.Series:
    if actions.empty or not {"action", "date"}.issubset(actions.columns):
        return pd.Series(dtype=bool)
    terminal = {
        "delisted", "regulatorydelisting", "voluntarydelisting",
        "bankruptcyliquidation", "acquisitionby", "acquisitioncash",
        "acquisitionstock", "acquisitionelectcash", "acquisitionelectstock",
        "mergerto",
    }
    return actions["action"].astype(str).str.lower().isin(terminal)


def run_market_friction_hypotheses(
    signals: dict[str, pd.DataFrame],
    raw_returns: pd.DataFrame,
    adjusted_returns: pd.DataFrame,
    forward_returns: pd.DataFrame,
    adv: pd.DataFrame | None,
    corporate_actions: pd.DataFrame | None = None,
    *,
    eligible: pd.DataFrame | None = None,
    min_months: int = 24,
    fdr_q: float = 0.10,
    capital: float = 10_000_000.0,
    participation_rate: float = 0.05,
    trading_days: int = 21,
    cost_bps: float = 10.0,
    quantile: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate H16-H18; unavailable required data is reported as insufficient."""
    if min_months < 5 or not 0 < fdr_q <= 1:
        raise ValueError("invalid inference configuration")
    for frame in (raw_returns, adjusted_returns, forward_returns):
        if not frame.index.equals(raw_returns.index) or not frame.columns.equals(raw_returns.columns):
            raise ValueError("return panels must have identical axes")
    if not 0 < quantile <= 0.5 or cost_bps < 0:
        raise ValueError("invalid portfolio configuration")
    if adv is not None and (
        not adv.index.equals(raw_returns.index) or not adv.columns.equals(raw_returns.columns)
    ):
        raise ValueError("ADV must have the same axes as returns")
    if eligible is not None and (
        not eligible.index.equals(raw_returns.index)
        or not eligible.columns.equals(raw_returns.columns)
    ):
        raise ValueError("eligible must have the same axes as returns")
    momentum_signal = signals.get("momentum_12_1")
    if momentum_signal is None:
        raise ValueError("momentum_12_1 is required for H16 and H18")
    if eligible is not None:
        momentum_signal = momentum_signal.where(eligible)

    rows = []
    p_values = []
    diagnostics: dict[str, pd.DataFrame] = {}

    # H16: compare predictive rank IC in the least- and most-liquid thirds.
    low_ic = high_ic = pd.Series(dtype=float)
    h16_test = pd.Series(dtype=float)
    if adv is not None:
        low_ic, high_ic = _rank_ic_by_liquidity(
            momentum_signal, forward_returns, adv
        )
        difference = (low_ic - high_ic).dropna()
        if len(difference) >= 5:
            h16_test = _hac_mean_irregular(difference)
    h16_effect = float(h16_test.get("mean", np.nan))
    h16_p = float(h16_test.get("p_value", np.nan))
    p_values.append(h16_p)
    diagnostics["H16"] = pd.DataFrame({
        "low_adv_rank_ic": low_ic,
        "high_adv_rank_ic": high_ic,
        "low_minus_high": low_ic - high_ic,
    })
    rows.append({
        "ID": "H16", "Hypothesis": "Momentum predictability is stronger in less-liquid stocks",
        "Effect": h16_effect, "HAC t-stat": float(h16_test.get("t_stat", np.nan)),
        "p-value": h16_p, "Months": int(h16_test.get("observations", 0)),
        "Test": "Low-ADV minus high-ADV momentum rank IC",
        "Status": "Pending", "Detail": "Positive effect is consistent with stronger predictability in the least-liquid tercile.",
    })

    # H17: compare factor rankings before and after an explicit ADV participation cap.
    gross_sharpes, capped_sharpes = {}, {}
    gross_month_counts, capped_month_counts = {}, {}
    if adv is not None:
        for code, _, key, expected, _ in SIGNAL_SPECS:
            if key not in signals:
                continue
            oriented = signals[key] * expected
            if eligible is not None:
                oriented = oriented.where(eligible)
            weights = long_short_weights(
                oriented, quantile=quantile, eligible=eligible, gross_exposure=2.0
            )
            capped_weights = cap_dollar_neutral_weights(
                weights, adv, capital=capital,
                participation_rate=participation_rate, trading_days=trading_days,
            )
            gross_bt = backtest_long_short(adjusted_returns, weights, cost_bps=cost_bps)
            capped_bt = backtest_long_short(adjusted_returns, capped_weights, cost_bps=cost_bps)
            gross_active = weights.shift(1).fillna(0.0).abs().sum(axis=1) > 0
            capped_active = capped_weights.shift(1).fillna(0.0).abs().sum(axis=1) > 0
            gross_series = gross_bt["net_return"].where(gross_active).dropna()
            capped_series = capped_bt["net_return"].where(capped_active).dropna()
            if len(gross_series) >= min_months and (gross_series > -1.0).all():
                gross_sharpe = float(performance_summary(gross_series)["Sharpe Ratio"])
                if np.isfinite(gross_sharpe):
                    gross_sharpes[code] = gross_sharpe
                    gross_month_counts[code] = len(gross_series)
            if len(capped_series) >= min_months and (capped_series > -1.0).all():
                capped_sharpe = float(performance_summary(capped_series)["Sharpe Ratio"])
                if np.isfinite(capped_sharpe):
                    capped_sharpes[code] = capped_sharpe
                    capped_month_counts[code] = len(capped_series)
        common_codes = sorted(set(gross_sharpes).intersection(capped_sharpes))
    else:
        common_codes = []
    if len(common_codes) >= 3:
        gross_rank = pd.Series(gross_sharpes).loc[common_codes].rank(ascending=False)
        capped_rank = pd.Series(capped_sharpes).loc[common_codes].rank(ascending=False)
        rank_corr = float(gross_rank.corr(capped_rank, method="spearman"))
        gross_top = str(gross_rank.idxmin())
        capped_top = str(capped_rank.idxmin())
        rank_changed = gross_top != capped_top
        h17_status = "Ranking changed" if rank_changed else "Ranking stable"
        h17_months = min(
            min(gross_month_counts[code], capped_month_counts[code])
            for code in common_codes
        )
    else:
        rank_corr, gross_top, capped_top = np.nan, "", ""
        h17_status, h17_months = "Insufficient evidence", 0
    rows.append({
        "ID": "H17", "Hypothesis": "Capacity constraints change factor-strategy rankings",
        "Effect": rank_corr, "HAC t-stat": np.nan, "p-value": np.nan,
        "Months": h17_months, "Test": "Spearman rank correlation of uncapped/ADV-capped net factor Sharpe",
        "Status": h17_status,
        "Detail": (
            f"Top uncapped: {gross_top or 'n/a'}; top ADV-capped: {capped_top or 'n/a'}. "
            f"Assumptions: USD {capital:,.0f} NAV, {participation_rate:.1%} of ADV, "
            f"{trading_days} trading days."
        ),
    })
    diagnostics["H17"] = pd.DataFrame({
        "Uncapped Sharpe": pd.Series(gross_sharpes),
        "ADV-capped Sharpe": pd.Series(capped_sharpes),
    })

    # H18: quantify how event-aware terminal returns alter the momentum IC series.
    actions = corporate_actions if corporate_actions is not None else pd.DataFrame()
    terminal = _terminal_event_mask(actions)
    raw_forward = raw_returns.shift(-1)
    adjusted_forward = adjusted_returns.shift(-1)
    raw_ic = information_coefficients(momentum_signal, raw_forward)["Rank IC"]
    adjusted_ic = information_coefficients(momentum_signal, adjusted_forward)["Rank IC"]
    changed = (adjusted_forward.notna() != raw_forward.notna()) | (
        (adjusted_forward - raw_forward).abs().gt(1e-12)
    )
    # A changed forward return is attributed to a terminal event only when
    # the affected asset has a documented terminal action in the following
    # return month. This avoids treating unrelated price revisions as delistings.
    event_affected = pd.DataFrame(
        False, index=changed.index, columns=changed.columns
    )
    if terminal.any():
        event_rows = actions.loc[terminal].copy()
        event_rows["date"] = pd.to_datetime(event_rows["date"], errors="coerce")
        identity_column = "asset_id" if "asset_id" in event_rows.columns else "ticker"
        event_rows[identity_column] = (
            event_rows[identity_column].astype(str).str.upper()
        )
        for event in event_rows.dropna(subset=["date", identity_column]).itertuples(index=False):
            asset = getattr(event, identity_column)
            if asset not in event_affected.columns:
                continue
            event_month = pd.Timestamp(event.date).to_period("M").to_timestamp("M")
            formation_month = event_month - pd.offsets.MonthEnd(1)
            if formation_month in event_affected.index:
                event_affected.at[formation_month, asset] = True
    event_changed = changed & event_affected
    affected_months = int(event_changed.any(axis=1).sum())
    # Rank IC remains cross-sectional across all securities in each affected
    # month; only the set of months is conditioned on a changed terminal-event
    # observation. Restricting to the event issuer alone would make IC undefined.
    event_raw_ic = raw_ic
    event_adjusted_ic = adjusted_ic
    h18_difference = (
        event_adjusted_ic - event_raw_ic
    ).where(event_changed.any(axis=1)).dropna()
    h18_test = pd.Series(dtype=float)
    if affected_months and len(h18_difference) >= 5:
        h18_test = _hac_mean_irregular(h18_difference)
    h18_effect = float(h18_test.get("mean", np.nan))
    h18_p = float(h18_test.get("p_value", np.nan))
    p_values.append(h18_p)
    diagnostics["H18"] = pd.DataFrame({
        "Raw momentum rank IC": event_raw_ic,
        "Event-adjusted momentum rank IC": event_adjusted_ic,
        "Adjusted minus raw": event_adjusted_ic - event_raw_ic,
        "Affected formation month": event_changed.any(axis=1),
    })
    rows.append({
        "ID": "H18", "Hypothesis": "Terminal-event treatment changes momentum inference",
        "Effect": h18_effect, "HAC t-stat": float(h18_test.get("t_stat", np.nan)),
        "p-value": h18_p, "Months": int(h18_test.get("observations", 0)),
        "Test": "Event-adjusted minus raw momentum rank IC in affected months",
        "Status": "Pending", "Detail": f"{affected_months} formation months have changed forward returns.",
    })

    q_values = _bh_adjust(p_values)
    for row, q_value in zip((rows[0], rows[2]), q_values):
        row["q-value"] = q_value
        effect = row["Effect"]
        enough = row["Months"] >= min_months and np.isfinite(effect) and np.isfinite(q_value)
        if not enough:
            row["Status"] = "Insufficient evidence"
        elif row["ID"] == "H16":
            row["Status"] = "Supported" if effect > 0 and q_value < fdr_q else "Not supported"
        else:
            row["Status"] = "Supported" if q_value < fdr_q else "Not supported"
    rows[1]["q-value"] = np.nan
    summary = pd.DataFrame(rows).set_index("ID")
    return summary, pd.concat(diagnostics, axis=1), diagnostics
