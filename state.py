"""Shared graph state and structured-output schemas for the investment advisory pipeline.

The pipeline is a linear LangGraph that threads a single ``State`` object through
five specialised agents:

    Investment Consultant -> Strategy Consultant -> Market Research
        -> Depth Research -> Investment Specialist
"""

from __future__ import annotations

import operator
from typing import Annotated, List, Optional

from typing_extensions import TypedDict
from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Structured outputs produced by individual agents
# --------------------------------------------------------------------------- #
class InvestorProfile(BaseModel):
    """Objective requirement profile gathered by the Investment Consultant."""

    capital: float = Field(description="Total investable capital, numeric, in the user's currency")
    currency: str = Field(default="USD", description="Currency code for the capital, e.g. USD, INR, EUR")
    risk_tolerance: str = Field(description="One of: Conservative, Moderate, Aggressive")
    age: int = Field(description="Investor's age in years")
    occupation: str = Field(description="Investor's occupation")
    marital_status: str = Field(description="Investor's marital status, e.g. Single, Married")
    dependants: int = Field(description="Number of financial dependants")
    personal_goal: str = Field(description="The investor's primary personal/financial goal")

    investment_horizon: str = Field(
        description="Derived time horizon: Short (<3y), Medium (3-7y) or Long (>7y)"
    )
    risk_capacity: str = Field(
        description="Derived ability to absorb losses given age, dependants and income stability"
    )
    consultant_summary: str = Field(
        description="A short narrative summarising the investor and how the profile shapes strategy"
    )


class StockPick(BaseModel):
    """A single candidate stock surfaced by the Market Research agent."""

    company_name: str = Field(description="Full company name")
    ticker: str = Field(description="Exchange ticker symbol")
    value_chain_segment: str = Field(description="Position in the value chain (upstream/mid/downstream)")
    contribution: str = Field(description="Exact product/service contribution to the theme")
    growth_potential: str = Field(description="High / Medium / Low")
    rationale: str = Field(description="Why this fits the investor's segment and profile")


class StockList(BaseModel):
    """The shortlist of stocks returned by the Market Research agent."""

    picks: List[StockPick] = Field(description="Shortlist of candidate stocks")


class StockReport(BaseModel):
    """An individual deep-dive report produced by the Depth Research agent."""

    ticker: str
    company_name: str
    report: str
    signal: str = Field(description="Buy / Hold / Sell summary signal")


# --------------------------------------------------------------------------- #
# Graph state
# --------------------------------------------------------------------------- #
class State(TypedDict, total=False):
    # Raw inputs collected from the UI / user
    capital: str
    risk: str
    age: str
    occupation: str
    marital_status: str
    dependants: str
    personal_goal: str
    segment: str
    market: str          # "US" | "India"

    # Agent outputs
    profile: Optional[InvestorProfile]
    research_prompt: str
    stock_picks: List[StockPick]
    stock_reports: List[StockReport]
    final_strategy: str

    # Human-readable progress log (streamed to the UI)
    log: Annotated[List[str], operator.add]
