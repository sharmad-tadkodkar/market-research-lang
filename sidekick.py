"""Investment advisory pipeline built on LangGraph.

Five specialised agents are wired into a linear graph:

    1. Investment Consultant  - objective requirement gathering -> InvestorProfile
    2. Strategy Consultant     - turns a segment into an engineered research prompt
    3. Market Research         - shortlists listed stocks for the theme + profile
    4. Depth Research          - one deep-dive report per shortlisted stock
    5. Investment Specialist   - final strategy + asset allocation across the capital

The graph threads a single ``State`` (see state.py) through the agents and
appends human-readable progress to ``state["log"]`` at each step.
"""

from __future__ import annotations

import os
import re
import uuid
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

import prompts
from state import (
    InvestorProfile,
    State,
    StockList,
    StockPick,
    StockReport,
)
from sidekick_tools import gather_market_context

load_dotenv(override=True)

MODEL = os.getenv("MODEL", "gpt-4o-mini")
MAX_DEPTH_STOCKS = int(os.getenv("MAX_DEPTH_STOCKS", "5"))

# --------------------------------------------------------------------------- #
# Market configuration — US vs India
# --------------------------------------------------------------------------- #
MARKET_CONFIG: dict[str, dict] = {
    "US": {
        "label": "US",
        "exchanges": "NYSE and NASDAQ",
        "ticker_note": "standard US tickers, e.g. AAPL, MSFT, NVDA",
        "default_currency": "USD",
        "context_hint": "Focus exclusively on companies listed on NYSE or NASDAQ.",
    },
    "India": {
        "label": "Indian",
        "exchanges": "NSE (National Stock Exchange) and BSE (Bombay Stock Exchange)",
        "ticker_note": "NSE symbols, e.g. RELIANCE, TCS, INFY — append .NS for Yahoo Finance format",
        "default_currency": "INR",
        "context_hint": (
            "Focus exclusively on companies listed on NSE or BSE. "
            "Prefer NSE tickers. Indian mid-cap and large-cap equities only."
        ),
    },
}


def _market_cfg(market: str) -> dict:
    """Return the config dict for *market*, defaulting to US."""
    return MARKET_CONFIG.get(market, MARKET_CONFIG["US"])


def _extract_code_block(text: str) -> str:
    """Pull the contents of the first fenced code block, or return text as-is."""
    match = re.search(r"```(?:[a-zA-Z]*)\n(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


class InvestmentAdvisor:
    """Builds and runs the multi-agent investment advisory graph."""

    def __init__(self):
        self.llm = None
        self.graph = None
        self.advisor_id = str(uuid.uuid4())
        self.memory = MemorySaver()

    async def setup(self):
        self.llm = ChatOpenAI(model=MODEL, temperature=0.2)
        await self.build_graph()

    # ------------------------------------------------------------------ #
    # Agent 1: Investment Consultant
    # ------------------------------------------------------------------ #
    def investment_consultant(self, state: State) -> Dict[str, Any]:
        raw = f"""Client raw inputs:
- Investable capital: {state.get('capital', 'not provided')}
- Risk-taking ability: {state.get('risk', 'not provided')}
- Age: {state.get('age', 'not provided')}
- Occupation: {state.get('occupation', 'not provided')}
- Marital status: {state.get('marital_status', 'not provided')}
- Dependants: {state.get('dependants', 'not provided')}
- Personal goal: {state.get('personal_goal', 'not provided')}
"""
        structured = self.llm.with_structured_output(InvestorProfile)
        profile: InvestorProfile = structured.invoke(
            [
                SystemMessage(content=prompts.INVESTMENT_CONSULTANT_PROMPT),
                HumanMessage(content=raw),
            ]
        )
        log = (
            "### 1. Investment Consultant — Investor Profile\n"
            f"- **Capital:** {profile.capital:,.0f} {profile.currency}\n"
            f"- **Risk tolerance:** {profile.risk_tolerance} | **Risk capacity:** {profile.risk_capacity}\n"
            f"- **Age:** {profile.age} | **Occupation:** {profile.occupation}\n"
            f"- **Marital status:** {profile.marital_status} | **Dependants:** {profile.dependants}\n"
            f"- **Goal:** {profile.personal_goal}\n"
            f"- **Horizon:** {profile.investment_horizon}\n\n"
            f"{profile.consultant_summary}\n"
        )
        return {"profile": profile, "log": [log]}

    # ------------------------------------------------------------------ #
    # Agent 2: Strategy Consultant (prompt architect)
    # ------------------------------------------------------------------ #
    def strategy_consultant(self, state: State) -> Dict[str, Any]:
        segment = state.get("segment", "").strip() or "broad market equities"
        cfg = _market_cfg(state.get("market", "US"))
        prompt = prompts.STRATEGY_CONSULTANT_PROMPT.format(
            segment=segment,
            exchanges=cfg["exchanges"],
            ticker_note=cfg["ticker_note"],
        )
        self.llm = ChatOpenAI(model="gpt-5.5")
        response = self.llm.invoke([SystemMessage(content=prompt)])
        research_prompt = _extract_code_block(response.content)
        log = (
            "### 2. Strategy Consultant — Engineered Research Prompt\n"
            f"_Segment: **{segment}** | Market: **{cfg['label']} ({cfg['exchanges']})**_\n\n"
            "```markdown\n" + research_prompt + "\n```\n"
        )
        return {"research_prompt": research_prompt, "log": [log]}

    # ------------------------------------------------------------------ #
    # Agent 3: Market Research
    # ------------------------------------------------------------------ #
    def market_research(self, state: State) -> Dict[str, Any]:
        segment = state.get("segment", "")
        profile: InvestorProfile = state["profile"]
        cfg = _market_cfg(state.get("market", "US"))
        context = gather_market_context(f"{cfg['label']} {segment}")

        system_prompt = prompts.MARKET_RESEARCH_PROMPT.format(
            market_label=cfg["label"],
            exchanges=cfg["exchanges"],
            ticker_note=cfg["ticker_note"],
        )
        user = f"""ENGINEERED RESEARCH PROMPT:
{state['research_prompt']}

MARKET CONSTRAINT: {cfg['context_hint']}

INVESTOR PROFILE (for fit/risk-tilt):
- Risk tolerance: {profile.risk_tolerance}
- Horizon: {profile.investment_horizon}
- Goal: {profile.personal_goal}
- Currency: {cfg['default_currency']}
"""
        if context:
            user += f"\nWEB SEARCH CONTEXT:\n{context}\n"
        self.llm = ChatOpenAI(model="gpt-5.5")
        structured = self.llm.with_structured_output(StockList)
        result: StockList = structured.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user),
            ]
        )
        picks: List[StockPick] = result.picks
        rows = "\n".join(
            f"| {p.company_name} | {p.ticker} | {p.value_chain_segment} | "
            f"{p.growth_potential} | {p.contribution} |"
            for p in picks
        )
        log = (
            "### 3. Market Research — Stock Shortlist\n"
            f"_Exchange scope: **{cfg['exchanges']}**_\n\n"
            "| Company | Ticker | Segment | Growth | Contribution |\n"
            "|---|---|---|---|---|\n"
            f"{rows}\n"
        )
        return {"stock_picks": picks, "log": [log]}

    # ------------------------------------------------------------------ #
    # Agent 4: Depth Research (per-stock reports)
    # ------------------------------------------------------------------ #
    def depth_research(self, state: State) -> Dict[str, Any]:
        picks: List[StockPick] = state.get("stock_picks", [])[:MAX_DEPTH_STOCKS]
        reports: List[StockReport] = []
        sections: List[str] = []
        self.llm = ChatOpenAI(model="gpt-5.5", reasoning_effort="high")
        for pick in picks:
            user = prompts.DEPTH_RESEARCH_USER.format(
                ticker=pick.ticker,
                company_name=pick.company_name,
                contribution=pick.contribution,
                value_chain_segment=pick.value_chain_segment,
            )
            response = self.llm.invoke(
                [
                    SystemMessage(content=prompts.DEPTH_RESEARCH_SYSTEM),
                    HumanMessage(content=user),
                ]
            )
            text = response.content
            signal_match = re.search(r"SIGNAL:\s*(Buy|Hold|Sell)", text, re.IGNORECASE)
            signal = signal_match.group(1).title() if signal_match else "Hold"
            reports.append(
                StockReport(
                    ticker=pick.ticker,
                    company_name=pick.company_name,
                    report=text,
                    signal=signal,
                )
            )
            sections.append(f"#### {pick.company_name} ({pick.ticker}) — {signal}\n{text}\n")

        log = "### 4. Depth Research — Individual Reports\n" + "\n".join(sections)
        return {"stock_reports": reports, "log": [log]}

    # ------------------------------------------------------------------ #
    # Agent 5: Investment Specialist (final allocation)
    # ------------------------------------------------------------------ #
    def investment_specialist(self, state: State) -> Dict[str, Any]:
        profile: InvestorProfile = state["profile"]
        reports: List[StockReport] = state.get("stock_reports", [])

        reports_blob = "\n\n".join(
            f"## {r.company_name} ({r.ticker}) — SIGNAL: {r.signal}\n{r.report}"
            for r in reports
        )
        profile_blob = (
            f"- Capital: {profile.capital:,.0f} {profile.currency}\n"
            f"- Risk tolerance: {profile.risk_tolerance}\n"
            f"- Risk capacity: {profile.risk_capacity}\n"
            f"- Age: {profile.age}\n"
            f"- Occupation: {profile.occupation}\n"
            f"- Marital status: {profile.marital_status}\n"
            f"- Dependants: {profile.dependants}\n"
            f"- Personal goal: {profile.personal_goal}\n"
            f"- Investment horizon: {profile.investment_horizon}\n"
        )

        self.llm = ChatOpenAI(model="o3-mini")
        system = prompts.INVESTMENT_SPECIALIST_PROMPT.format(currency=profile.currency)
        user = f"""INVESTOR PROFILE:
{profile_blob}

DEPTH RESEARCH REPORTS:
{reports_blob}

Total capital to allocate: {profile.capital:,.0f} {profile.currency}.
"""
        response = self.llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        )
        log = "### 5. Investment Specialist — Final Strategy\n" + response.content
        return {"final_strategy": response.content, "log": [log]}

    # ------------------------------------------------------------------ #
    # Graph wiring
    # ------------------------------------------------------------------ #
    async def build_graph(self):
        builder = StateGraph(State)

        builder.add_node("investment_consultant", self.investment_consultant)
        builder.add_node("strategy_consultant", self.strategy_consultant)
        builder.add_node("market_research", self.market_research)
        builder.add_node("depth_research", self.depth_research)
        builder.add_node("investment_specialist", self.investment_specialist)

        builder.add_edge(START, "investment_consultant")
        builder.add_edge("investment_consultant", "strategy_consultant")
        builder.add_edge("strategy_consultant", "market_research")
        builder.add_edge("market_research", "depth_research")
        builder.add_edge("depth_research", "investment_specialist")
        builder.add_edge("investment_specialist", END)

        self.graph = builder.compile(checkpointer=self.memory)

    async def run(self, inputs: Dict[str, str]):
        """Run the full pipeline once and return the final state."""
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        state: State = {
            "capital": inputs.get("capital", ""),
            "risk": inputs.get("risk", ""),
            "age": inputs.get("age", ""),
            "occupation": inputs.get("occupation", ""),
            "marital_status": inputs.get("marital_status", ""),
            "dependants": inputs.get("dependants", ""),
            "personal_goal": inputs.get("personal_goal", ""),
            "segment": inputs.get("segment", ""),
            "market": inputs.get("market", "US"),
            "log": [],
        }
        return await self.graph.ainvoke(state, config=config)

    async def stream(self, inputs: Dict[str, str]):
        """Yield each node's output as it completes, for live UI updates."""
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        state: State = {
            "capital": inputs.get("capital", ""),
            "risk": inputs.get("risk", ""),
            "age": inputs.get("age", ""),
            "occupation": inputs.get("occupation", ""),
            "marital_status": inputs.get("marital_status", ""),
            "dependants": inputs.get("dependants", ""),
            "personal_goal": inputs.get("personal_goal", ""),
            "segment": inputs.get("segment", ""),
            "market": inputs.get("market", "US"),
            "log": [],
        }
        async for update in self.graph.astream(state, config=config):
            for node_name, node_output in update.items():
                for line in node_output.get("log", []):
                    yield node_name, line
