# AI Investment Advisor — LangGraph multi-agent app

A multi-agent investment advisory pipeline built on **LangGraph**. The user supplies
their financial profile and a market segment; five specialised agents collaborate to
produce a final investment strategy with concrete asset allocation.

## The agents

| # | Agent | Role |
|---|-------|------|
| 1 | **Investment Consultant** | Objective requirement gathering — turns raw inputs (capital, risk, age, occupation, marital status, dependants, goal) into a structured `InvestorProfile`, and derives investment horizon & risk capacity. |
| 2 | **Strategy Consultant** | A "Prompt Architect" — takes a segment and engineers a detailed, structured research prompt mapping the sector's value chain. |
| 3 | **Market Research** | Runs the engineered prompt (optionally grounded with web search) to shortlist **listed** stocks that fit the theme and the investor's risk tilt. |
| 4 | **Depth Research** | Generates an individual report per stock, comparing a technical indicator vs. a fundamental metric (congruent/divergent) and issuing a Buy/Hold/Sell signal. |
| 5 | **Investment Specialist** | Combines the profile + all depth reports into a final strategy: asset allocation across buckets and equity selection, with amounts that reconcile to the total capital. |

## Graph

```
START → Investment Consultant → Strategy Consultant → Market Research
      → Depth Research → Investment Specialist → END
```

State flows through `state.py`; each node appends markdown to `state["log"]`, which
the Gradio UI streams live.

## Files

- `state.py` — graph `State` and Pydantic schemas (`InvestorProfile`, `StockList`, `StockReport`).
- `prompts.py` — system prompts for each agent (includes the verbatim Strategy Consultant spec).
- `sidekick_tools.py` — best-effort web-search helpers (Serper).
- `sidekick.py` — `InvestmentAdvisor`: the five agent nodes + LangGraph wiring.
- `app.py` — Gradio front-end.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then add your OPENAI_API_KEY
python app.py
```

The UI opens in your browser. Fill in the profile + a segment (e.g. "Electric Vehicles")
and click **Generate Investment Strategy**.

> Web search is optional. Set `SERPER_API_KEY` to ground the Market Research agent in
> current data; otherwise it falls back to the model's own knowledge.
