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
from langgraph.types import Command, interrupt

import prompts
from state import (
    InvestorProfile,
    State,
    StockList,
    StockPick,
    StockReport,
    StrategyEvaluation,
)
from agent_tools import (
    format_metrics_block,
    gather_market_context,
    get_stock_metrics,
    validate_ticker,
)

load_dotenv(override=True)

MODEL = os.getenv("MODEL", "gpt-4o-mini")
MAX_DEPTH_STOCKS = int(os.getenv("MAX_DEPTH_STOCKS", "5"))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "3"))


def _feedback_block(state: State) -> str:
    """Render the Head-of-Investments feedback + any consented sectors for re-runs.

    Returns an empty string on the first pass (no evaluation yet) so agents behave
    exactly as before until the evaluator has rejected a strategy.
    """
    evaluation: StrategyEvaluation | None = state.get("evaluation")
    if evaluation is None or evaluation.approved:
        return ""
    block = (
        "\n\nHEAD OF INVESTMENTS FEEDBACK (address this in full):\n"
        f"{evaluation.feedback}\n"
    )
    sectors = state.get("approved_sectors") or []
    if sectors:
        block += (
            "\nThe client has CONSENTED to broaden the mandate to also include these "
            f"sectors: {', '.join(sectors)}. Incorporate them alongside the original theme.\n"
        )
    return block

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
        self.config: Dict[str, Any] | None = None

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
        feedback = _feedback_block(state)
        if feedback:
            prompt += (
                "\n\nADDITIONAL MANDATE (Head of Investments) — your previous research prompt "
                "led to a strategy that was rejected. Re-engineer the prompt to address this, "
                "broadening the value chain / sector coverage as instructed:" + feedback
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
        feedback = _feedback_block(state)
        if feedback:
            user += (
                "\nADDITIONAL MANDATE (Head of Investments) — your previous shortlist led to a "
                "strategy that was rejected. Revise the selection to address this:" + feedback
            )
        self.llm = ChatOpenAI(model="gpt-5.5")
        structured = self.llm.with_structured_output(StockList)
        result: StockList = structured.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user),
            ]
        )
        market = state.get("market", "US")
        picks: List[StockPick] = []
        dropped: List[str] = []
        for p in result.picks:
            if validate_ticker(p.ticker, market):
                picks.append(p)
            else:
                dropped.append(f"{p.company_name} ({p.ticker})")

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
        if dropped:
            log += (
                "\n_Dropped (ticker not found on the expected exchange): "
                + ", ".join(dropped)
                + "._\n"
            )
        return {"stock_picks": picks, "log": [log]}

    # ------------------------------------------------------------------ #
    # Agent 4: Depth Research (per-stock reports)
    # ------------------------------------------------------------------ #
    def depth_research(self, state: State) -> Dict[str, Any]:
        picks: List[StockPick] = state.get("stock_picks", [])[:MAX_DEPTH_STOCKS]
        market = state.get("market", "US")
        reports: List[StockReport] = []
        sections: List[str] = []
        self.llm = ChatOpenAI(model="gpt-5.5", reasoning_effort="high")
        for pick in picks:
            metrics = get_stock_metrics(pick.ticker, market)
            user = prompts.DEPTH_RESEARCH_USER.format(
                ticker=pick.ticker,
                company_name=pick.company_name,
                contribution=pick.contribution,
                value_chain_segment=pick.value_chain_segment,
                market_data=format_metrics_block(metrics),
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
        evaluation: StrategyEvaluation | None = state.get("evaluation")
        revision = state.get("revision_count", 0)
        if evaluation is not None and not evaluation.approved:
            user += (
                "\nREVISION — the Head of Investments rejected your previous strategy "
                f"(score {evaluation.score}/10). Address this feedback in full and produce "
                "a corrected strategy:\n"
                f"{evaluation.feedback}\n"
            )

        response = self.llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        )
        heading = (
            f"### 5. Investment Specialist — Final Strategy (revision {revision})"
            if revision
            else "### 5. Investment Specialist — Final Strategy"
        )
        log = f"{heading}\n" + response.content
        return {"final_strategy": response.content, "log": [log]}

    # ------------------------------------------------------------------ #
    # Agent 6: Investment Evaluator (Head of Investments — loop-back critic)
    # ------------------------------------------------------------------ #
    def investment_evaluator(self, state: State) -> Dict[str, Any]:
        profile: InvestorProfile = state["profile"]
        strategy = state.get("final_strategy", "")
        profile_blob = (
            f"- Capital: {profile.capital:,.0f} {profile.currency}\n"
            f"- Risk tolerance: {profile.risk_tolerance}\n"
            f"- Risk capacity: {profile.risk_capacity}\n"
            f"- Age: {profile.age}\n"
            f"- Marital status: {profile.marital_status} | Dependants: {profile.dependants}\n"
            f"- Personal goal: {profile.personal_goal}\n"
            f"- Investment horizon: {profile.investment_horizon}\n"
        )
        user = f"""INVESTOR PROFILE:
{profile_blob}

PROPOSED STRATEGY:
{strategy}

Total capital that the allocation must reconcile to: {profile.capital:,.0f} {profile.currency}.
"""
        self.llm = ChatOpenAI(model="o3-mini")
        structured = self.llm.with_structured_output(StrategyEvaluation)
        evaluation: StrategyEvaluation = structured.invoke(
            [
                SystemMessage(content=prompts.INVESTMENT_EVALUATOR_PROMPT),
                HumanMessage(content=user),
            ]
        )
        revision_count = state.get("revision_count", 0) + 1
        verdict = "✅ APPROVED" if evaluation.approved else "❌ REVISE"
        wants_consent = (
            not evaluation.approved
            and bool(evaluation.suggested_sectors)
            and not state.get("sector_consent_done", False)
        )
        if evaluation.approved:
            outcome = "Approved for the client."
        elif revision_count >= MAX_REVISIONS:
            outcome = f"Revision limit ({MAX_REVISIONS}) reached — finalising with caveats."
        elif wants_consent:
            outcome = (
                "Recommends broadening beyond the chosen theme into: "
                f"**{', '.join(evaluation.suggested_sectors)}** — awaiting client consent."
            )
        else:
            outcome = f"Sending back to the **{evaluation.target_agent}** for revision."

        log = (
            "### 6. Head of Investments — Evaluation\n"
            f"**Verdict:** {verdict} | **Score:** {evaluation.score}/10 | "
            f"**Routed to:** {evaluation.target_agent}\n\n"
            f"{evaluation.feedback}\n\n"
            f"_{outcome}_\n"
        )
        return {"evaluation": evaluation, "revision_count": revision_count, "log": [log]}

    # ------------------------------------------------------------------ #
    # Human-in-the-loop: client consent for out-of-theme sector expansion
    # ------------------------------------------------------------------ #
    def sector_consent(self, state: State) -> Dict[str, Any]:
        evaluation: StrategyEvaluation = state["evaluation"]
        suggested = evaluation.suggested_sectors
        # Pause the graph; the UI surfaces these sectors and resumes with a decision.
        decision = interrupt(
            {
                "type": "sector_consent",
                "suggested_sectors": suggested,
                "reason": evaluation.feedback,
                "question": (
                    "The Head of Investments recommends diversifying beyond your chosen "
                    f"theme into: {', '.join(suggested)}. Approve adding these sectors?"
                ),
            }
        )
        decision = decision or {}
        approved = bool(decision.get("approved"))
        chosen = list(decision.get("sectors") or (suggested if approved else []))
        if not approved:
            chosen = []

        if chosen:
            outcome = (
                f"Client APPROVED broadening into: **{', '.join(chosen)}**. "
                "Re-running from the Strategy Consultant."
            )
        else:
            outcome = (
                "Client DECLINED cross-sector expansion. Finalising within the original theme."
            )
        log = "### 6a. Client Consent — Sector Expansion\n" + outcome + "\n"
        return {
            "approved_sectors": chosen,
            "sector_consent_done": True,
            "log": [log],
        }

    def _route_after_evaluation(self, state: State) -> str:
        """Route the rejection to the agent the evaluator chose, or to consent / END."""
        evaluation: StrategyEvaluation | None = state.get("evaluation")
        revision_count = state.get("revision_count", 0)
        if evaluation is None or evaluation.approved or revision_count >= MAX_REVISIONS:
            return END
        if evaluation.suggested_sectors and not state.get("sector_consent_done", False):
            return "sector_consent"
        return evaluation.target_agent

    def _route_after_consent(self, state: State) -> str:
        """After consent: re-frame from the Strategy Consultant if sectors were approved."""
        if state.get("approved_sectors"):
            return "strategy_consultant"
        evaluation: StrategyEvaluation | None = state.get("evaluation")
        return evaluation.target_agent if evaluation is not None else "investment_specialist"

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
        builder.add_node("investment_evaluator", self.investment_evaluator)
        builder.add_node("sector_consent", self.sector_consent)

        builder.add_edge(START, "investment_consultant")
        builder.add_edge("investment_consultant", "strategy_consultant")
        builder.add_edge("strategy_consultant", "market_research")
        builder.add_edge("market_research", "depth_research")
        builder.add_edge("depth_research", "investment_specialist")
        builder.add_edge("investment_specialist", "investment_evaluator")

        # On rejection the evaluator routes to the agent it named (re-run from there),
        # to the consent gate for out-of-theme sectors, or to END.
        builder.add_conditional_edges(
            "investment_evaluator",
            self._route_after_evaluation,
            {
                "strategy_consultant": "strategy_consultant",
                "market_research": "market_research",
                "investment_specialist": "investment_specialist",
                "sector_consent": "sector_consent",
                END: END,
            },
        )
        # After the client decides: re-frame from the Strategy Consultant if sectors were
        # approved, otherwise continue with the evaluator's original target agent.
        builder.add_conditional_edges(
            "sector_consent",
            self._route_after_consent,
            {
                "strategy_consultant": "strategy_consultant",
                "market_research": "market_research",
                "investment_specialist": "investment_specialist",
            },
        )

        self.graph = builder.compile(checkpointer=self.memory)

    @staticmethod
    def _initial_state(inputs: Dict[str, str]) -> State:
        return {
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

    async def run(self, inputs: Dict[str, str]):
        """Run the full pipeline once and return the final state."""
        self.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        return await self.graph.ainvoke(self._initial_state(inputs), config=self.config)

    @staticmethod
    def _events(update: dict):
        """Translate one astream update into (node_name, payload) events.

        A graph interrupt surfaces as a ``("__interrupt__", value)`` event so the UI can
        pause for client consent; every other node yields its log lines as before.
        """
        for node_name, node_output in update.items():
            if node_name == "__interrupt__":
                interrupts = node_output
                value = interrupts[0].value if interrupts else {}
                yield "__interrupt__", value
            else:
                for line in (node_output or {}).get("log", []):
                    yield node_name, line

    async def stream(self, inputs: Dict[str, str]):
        """Yield each node's output as it completes, for live UI updates.

        Stops early (after emitting a ``__interrupt__`` event) when the graph pauses for
        client consent; call :meth:`resume` to continue on the same thread.
        """
        self.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        async for update in self.graph.astream(self._initial_state(inputs), config=self.config):
            for event in self._events(update):
                yield event

    async def resume(self, decision: Dict[str, Any]):
        """Resume a paused run with the client's consent decision."""
        async for update in self.graph.astream(Command(resume=decision), config=self.config):
            for event in self._events(update):
                yield event
