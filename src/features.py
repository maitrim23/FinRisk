"""Feature engineering for FinRisk.

This file is the single source of truth for turning raw financial statement
values into model features. Notebook 02 uses it to build the training data,
and later the backend uses the exact same functions to score new companies,
so training and prediction can never drift apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# The Kaggle file calls the raw values X1..X18. These are their meanings.
RAW_COLUMNS: dict[str, str] = {
    "X1": "current_assets",
    "X2": "cost_of_goods_sold",
    "X3": "depreciation_amortization",
    "X4": "ebitda",
    "X5": "inventory",
    "X6": "net_income",
    "X7": "total_receivables",
    "X8": "market_value",
    "X9": "net_sales",
    "X10": "total_assets",
    "X11": "total_long_term_debt",
    "X12": "ebit",
    "X13": "gross_profit",
    "X14": "total_current_liabilities",
    "X15": "retained_earnings",
    "X16": "total_revenue",
    "X17": "total_liabilities",
    "X18": "total_operating_expenses",
}
RAW_FIELDS = list(RAW_COLUMNS.values())

PRETTY_NAMES: dict[str, str] = {f: f.replace("_", " ").title().replace("Ebitda", "EBITDA").replace("Ebit", "EBIT")
                                for f in RAW_FIELDS}


def rename_raw(df: pd.DataFrame) -> pd.DataFrame:
    """X1..X18 -> readable snake_case names (no-op for columns already renamed)."""
    return df.rename(columns=RAW_COLUMNS)


def _div(a: pd.Series, b: pd.Series) -> pd.Series:
    """Safe division: a zero denominator gives NaN instead of infinity."""
    b = b.where(b != 0)
    return a / b


def _slog(x: pd.Series) -> pd.Series:
    """Signed log: keeps the sign, squashes huge values (handles negatives and 0)."""
    return np.sign(x) * np.log1p(np.abs(x))


def ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Single-year ratios computed from one row of raw values."""
    d = df
    ta, tl, ca, cl = d.total_assets, d.total_liabilities, d.current_assets, d.total_current_liabilities
    sales = d.net_sales
    equity = ta - tl
    f = pd.DataFrame(index=d.index)

    # Liquidity: can the company pay bills due within a year?
    f["current_ratio"] = _div(ca, cl)
    f["quick_ratio"] = _div(ca - d.inventory, cl)
    f["wc_to_assets"] = _div(ca - cl, ta)
    f["current_assets_to_assets"] = _div(ca, ta)
    f["current_liab_to_liab"] = _div(cl, tl)

    # Leverage: how much is funded by debt?
    f["liabilities_to_assets"] = _div(tl, ta)
    f["lt_debt_to_assets"] = _div(d.total_long_term_debt, ta)
    f["equity_to_assets"] = _div(equity, ta)
    f["market_value_to_liabilities"] = _div(d.market_value, tl)
    f["negative_equity"] = (tl > ta).astype(int)

    # Profitability
    f["roa"] = _div(d.net_income, ta)
    f["ebit_to_assets"] = _div(d.ebit, ta)
    f["ebitda_to_assets"] = _div(d.ebitda, ta)
    f["retained_earnings_to_assets"] = _div(d.retained_earnings, ta)
    f["net_margin"] = _div(d.net_income, sales)
    f["gross_margin"] = _div(d.gross_profit, sales)
    f["ebit_margin"] = _div(d.ebit, sales)
    f["opex_to_revenue"] = _div(d.total_operating_expenses, d.total_revenue)
    f["net_loss"] = (d.net_income < 0).astype(int)

    # Efficiency
    f["asset_turnover"] = _div(sales, ta)
    f["inventory_to_sales"] = _div(d.inventory, sales)
    f["receivables_to_sales"] = _div(d.total_receivables, sales)
    f["dep_amort_to_assets"] = _div(d.depreciation_amortization, ta)

    # Market and size
    f["market_to_book"] = _div(d.market_value, equity.where(equity > 0))
    f["market_value_to_assets"] = _div(d.market_value, ta)
    f["log_total_assets"] = _slog(ta)
    f["log_net_sales"] = _slog(sales)
    f["log_market_value"] = _slog(d.market_value)

    # Altman Z-score (1968): a classic weighted bankruptcy formula, as one feature
    f["altman_z"] = (1.2 * f.wc_to_assets + 1.4 * f.retained_earnings_to_assets
                     + 3.3 * f.ebit_to_assets + 0.6 * f.market_value_to_liabilities
                     + 1.0 * f.asset_turnover)
    return f


TREND_BASE = ["roa", "liabilities_to_assets", "current_ratio", "ebit_to_assets"]

# Readable label and display format for every feature, used by the web app.
# Formats: "x" = times (1.5x), "pct" = percent, "pp" = change in percentage points,
# "flag" = yes/no, "money" = signed-log value shown back in $ millions, "num" = plain number.
FEATURE_INFO: dict[str, tuple[str, str]] = {
    "current_ratio": ("Current ratio", "x"),
    "quick_ratio": ("Quick ratio", "x"),
    "wc_to_assets": ("Working capital / assets", "pct"),
    "current_assets_to_assets": ("Current assets / assets", "pct"),
    "current_liab_to_liab": ("Short-term share of liabilities", "pct"),
    "liabilities_to_assets": ("Liabilities / assets", "pct"),
    "lt_debt_to_assets": ("Long-term debt / assets", "pct"),
    "equity_to_assets": ("Equity / assets", "pct"),
    "market_value_to_liabilities": ("Market value / liabilities", "x"),
    "negative_equity": ("Negative equity", "flag"),
    "roa": ("Return on assets", "pct"),
    "ebit_to_assets": ("EBIT / assets", "pct"),
    "ebitda_to_assets": ("EBITDA / assets", "pct"),
    "retained_earnings_to_assets": ("Retained earnings / assets", "pct"),
    "net_margin": ("Net margin", "pct"),
    "gross_margin": ("Gross margin", "pct"),
    "ebit_margin": ("EBIT margin", "pct"),
    "opex_to_revenue": ("Operating expenses / revenue", "pct"),
    "net_loss": ("Made a net loss", "flag"),
    "asset_turnover": ("Asset turnover", "x"),
    "inventory_to_sales": ("Inventory / sales", "pct"),
    "receivables_to_sales": ("Receivables / sales", "pct"),
    "dep_amort_to_assets": ("Depreciation / assets", "pct"),
    "market_to_book": ("Market-to-book", "x"),
    "market_value_to_assets": ("Market value / assets", "x"),
    "log_total_assets": ("Size: total assets", "money"),
    "log_net_sales": ("Size: net sales", "money"),
    "log_market_value": ("Size: market value", "money"),
    "altman_z": ("Altman Z-score", "num"),
    "has_history": ("Previous year given", "flag"),
    "sales_growth": ("Sales growth", "pct"),
    "asset_growth": ("Asset growth", "pct"),
    "delta_roa": ("Change in return on assets", "pp"),
    "delta_liabilities_to_assets": ("Change in liabilities / assets", "pp"),
    "delta_current_ratio": ("Change in current ratio", "num"),
    "delta_ebit_to_assets": ("Change in EBIT / assets", "pp"),
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw rows (renamed) -> full feature table.

    If `company_name` and `year` are present, year-over-year trend features are
    computed within each company. A company's first year has no previous year,
    so its trend features are 0 and `has_history` is 0.
    """
    df = rename_raw(df)
    feats = ratio_features(df)

    if {"company_name", "year"}.issubset(df.columns):
        order = df.sort_values(["company_name", "year"]).index
        g = df.loc[order].groupby("company_name", sort=False)
        prev_raw = g[RAW_FIELDS].shift(1)
        prev_feats = feats.loc[order].groupby(df.loc[order, "company_name"], sort=False)[TREND_BASE].shift(1)
        has_prev = prev_raw["total_assets"].notna()
        feats.loc[order, "has_history"] = has_prev.astype(int).values
        feats.loc[order, "sales_growth"] = _div(df.loc[order, "net_sales"] - prev_raw.net_sales,
                                                prev_raw.net_sales.abs()).values
        feats.loc[order, "asset_growth"] = _div(df.loc[order, "total_assets"] - prev_raw.total_assets,
                                                prev_raw.total_assets.abs()).values
        for c in TREND_BASE:
            feats.loc[order, f"delta_{c}"] = (feats.loc[order, c] - prev_feats[c]).values
    else:
        feats["has_history"] = 0
        for c in ["sales_growth", "asset_growth"] + [f"delta_{c}" for c in TREND_BASE]:
            feats[c] = 0.0

    # Undefined ratios (zero denominators, no history) become 0. They are rare,
    # and the flags above (negative_equity, has_history) tell the model when.
    return feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clips each column to percentiles learned from the TRAINING data only.

    Financial ratios have extreme outliers (e.g. current ratio of 5,000 for a
    shell company). Clipping stops a handful of rows from dominating the model.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.low_ = X.quantile(self.lower)
        self.high_ = X.quantile(self.upper)
        self.feature_names_in_ = np.array(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        return X.clip(self.low_, self.high_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_
