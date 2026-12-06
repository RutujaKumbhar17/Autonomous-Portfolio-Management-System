"""Tradable universe.

All instruments are synthetic. `Instrument` is the public description every
agent may read. `SimParams` is the data-generating process: only the market
simulator reads it, so no agent can learn the true drifts.
"""
from __future__ import annotations

from dataclasses import dataclass

EQUITY, BOND, GOLD, CASHLIKE = "EQUITY", "BOND", "GOLD", "CASHLIKE"


@dataclass(frozen=True)
class Instrument:
    ticker: str
    asset_class: str
    sector: str
    risk_level: int            # 1 (low) .. 5 (very high), riskometer style
    complex: bool              # only for experienced investors
    esg_flags: frozenset
    sovereign: bool
    cost_bps: float            # one-way cost incl. half spread
    adv: float                 # average daily traded value, INR
    cma: float                 # public long-run capital-market assumption (annual)


@dataclass(frozen=True)
class SimParams:
    drift: float               # true annual drift (hidden from agents)
    beta_eq: float
    beta_rate: float
    beta_gold: float
    idio_vol: float            # annual
    jump_prob: float = 0.0     # daily credit-jump probability in the stress regime


_F = frozenset
INSTRUMENTS: tuple[Instrument, ...] = (
    Instrument("EQ_BANK_A", EQUITY, "FINANCIALS", 4, False, _F(), False, 12, 8e8, 0.12),
    Instrument("EQ_BANK_B", EQUITY, "FINANCIALS", 4, False, _F(), False, 12, 5e8, 0.12),
    Instrument("EQ_IT_A", EQUITY, "TECH", 4, False, _F(), False, 12, 7e8, 0.12),
    Instrument("EQ_IT_B", EQUITY, "TECH", 4, False, _F(), False, 12, 4e8, 0.12),
    Instrument("EQ_ENERGY_A", EQUITY, "ENERGY", 4, False, _F({"fossil"}), False, 12, 6e8, 0.12),
    Instrument("EQ_FMCG_A", EQUITY, "CONSUMER", 4, False, _F(), False, 12, 5e8, 0.12),
    Instrument("EQ_TOBACCO_A", EQUITY, "CONSUMER", 4, False, _F({"tobacco"}), False, 12, 3e8, 0.12),
    Instrument("EQ_PHARMA_A", EQUITY, "HEALTH", 4, False, _F(), False, 12, 4e8, 0.12),
    Instrument("EQ_SMALLCAP_F", EQUITY, "SMALLCAP", 5, False, _F(), False, 25, 4e7, 0.14),
    Instrument("GSEC_3Y", BOND, "SOVEREIGN", 1, False, _F(), True, 3, 5e9, 0.068),
    Instrument("GSEC_10Y", BOND, "SOVEREIGN", 2, False, _F(), True, 3, 5e9, 0.072),
    Instrument("CORP_AAA", BOND, "CORPORATE", 2, False, _F(), False, 6, 4e8, 0.078),
    Instrument("CORP_CREDIT", BOND, "CORPORATE", 4, True, _F(), False, 20, 3e7, 0.095),
    Instrument("GOLD_ETF", GOLD, "GOLD", 3, False, _F(), False, 8, 6e8, 0.07),
    Instrument("LIQUID_FUND", CASHLIKE, "LIQUID", 1, False, _F(), True, 0, 1e10, 0.065),
)

SIM_PARAMS: dict[str, SimParams] = {
    "EQ_BANK_A": SimParams(0.13, 1.15, 0.10, 0.0, 0.22),
    "EQ_BANK_B": SimParams(0.11, 1.25, 0.10, 0.0, 0.26),
    "EQ_IT_A": SimParams(0.12, 0.90, 0.0, 0.0, 0.20),
    "EQ_IT_B": SimParams(0.14, 1.00, 0.0, 0.0, 0.27),
    "EQ_ENERGY_A": SimParams(0.10, 1.05, 0.0, 0.10, 0.24),
    "EQ_FMCG_A": SimParams(0.11, 0.60, 0.0, 0.0, 0.16),
    "EQ_TOBACCO_A": SimParams(0.10, 0.55, 0.0, 0.0, 0.18),
    "EQ_PHARMA_A": SimParams(0.12, 0.70, 0.0, 0.0, 0.21),
    "EQ_SMALLCAP_F": SimParams(0.15, 1.35, 0.0, 0.0, 0.18),
    "GSEC_3Y": SimParams(0.068, 0.0, 0.35, 0.0, 0.004),
    "GSEC_10Y": SimParams(0.072, 0.0, 1.00, 0.0, 0.006),
    "CORP_AAA": SimParams(0.078, 0.04, 0.55, 0.0, 0.010),
    "CORP_CREDIT": SimParams(0.095, 0.18, 0.40, 0.0, 0.030, jump_prob=0.002),
    "GOLD_ETF": SimParams(0.075, -0.10, 0.0, 1.0, 0.04),
    "LIQUID_FUND": SimParams(0.065, 0.0, 0.0, 0.0, 0.002),
}

TICKERS: tuple[str, ...] = tuple(i.ticker for i in INSTRUMENTS)
INDEX: dict[str, int] = {t: k for k, t in enumerate(TICKERS)}
N_ASSETS = len(INSTRUMENTS)
CASH_IDX = N_ASSETS            # weight vectors have N_ASSETS + 1 entries; the last is ledger cash
CASH_RATE = 0.04               # annual interest on ledger cash
RISK_FREE = 0.06               # annual risk-free rate used for Sharpe ratios
TRADING_DAYS = 252
