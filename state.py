"""Shared graph state and structured-output schemas for the investment advisory pipeline.

The pipeline is a linear LangGraph that threads a single ``State`` object through
five specialised agents:

    Investment Consultant -> Strategy Consultant -> Market Research
        -> Depth Research -> Investment Specialist
"""

from __future__ import annotations

import operator
from typing import Annotated, List, Literal, Optional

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


class StrategyEvaluation(BaseModel):
    """Head-of-Investments verdict on the proposed final strategy."""

    approved: bool = Field(
        description="True only if the strategy is fit to present to the client as-is"
    )
    score: int = Field(description="Quality / fit score from 1 (poor) to 10 (excellent)")
    target_agent: Literal[
        "strategy_consultant", "market_research", "investment_specialist"
    ] = Field(
        default="investment_specialist",
        description=(
            "The EARLIEST upstream agent that must act to fix the strategy when rejected: "
            "'strategy_consultant' to re-frame the theme/value chain, 'market_research' to "
            "re-select stocks, or 'investment_specialist' to only re-size positions."
        ),
    )
    feedback: str = Field(
        description="Specific, actionable critique ADDRESSED TO the target_agent by name: "
        "risk-profile misalignment, concentration, hidden risks, arithmetic that fails to "
        "reconcile to capital, etc."
    )
    suggested_sectors: List[str] = Field(
        default_factory=list,
        description=(
            "0-2 sectors OUTSIDE the client's chosen segment to add for diversification. "
            "Populate ONLY when the fix genuinely requires expanding beyond the theme — this "
            "triggers an explicit client-consent step. Leave empty for in-theme fixes."
        ),
    )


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

    # Head-of-Investments evaluation loop
    evaluation: Optional[StrategyEvaluation]
    revision_count: int

    # Human-in-the-loop sector consent
    approved_sectors: List[str]      # sectors the client agreed to add (may be empty)
    sector_consent_done: bool        # latches True once consent has been asked

    # Human-readable progress log (streamed to the UI)
    log: Annotated[List[str], operator.add]
