"""Gradio front-end for the multi-agent investment advisory pipeline.

The user provides their profile (gathered by the Investment Consultant) and a
market segment (consumed by the Strategy Consultant). The pipeline then runs the
five agents and streams each agent's output into the report panel.
"""

import gradio as gr

from sidekick import InvestmentAdvisor, MARKET_CONFIG


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def suggest_currency(market: str) -> str:
    """Auto-suggest the currency that matches the chosen market."""
    return MARKET_CONFIG.get(market, MARKET_CONFIG["US"])["default_currency"]


# --------------------------------------------------------------------------- #
# Main pipeline runner (async generator → live streaming into the report pane)
# --------------------------------------------------------------------------- #
async def run_pipeline(
    market, capital, currency, risk, age,
    occupation, marital_status, dependants, personal_goal, segment,
):
    advisor = InvestmentAdvisor()
    await advisor.setup()

    inputs = {
        "market": market,
        "capital": f"{capital} {currency}".strip(),
        "risk": risk,
        "age": str(age),
        "occupation": occupation,
        "marital_status": marital_status,
        "dependants": str(dependants),
        "personal_goal": personal_goal,
        "segment": segment,
    }

    cfg = MARKET_CONFIG.get(market, MARKET_CONFIG["US"])
    market_badge = f"🇺🇸 US (NYSE / NASDAQ)" if market == "US" else "🇮🇳 India (NSE / BSE)"

    report = f"# 📈 Investment Advisory Report\n**Market:** {market_badge}\n\n"
    yield report + "_Running the agent pipeline…_"

    stage_labels = {
        "investment_consultant": "🧾 Investment Consultant gathering requirements…",
        "strategy_consultant": "🧠 Strategy Consultant engineering the research prompt…",
        "market_research": "🔎 Market Research shortlisting stocks…",
        "depth_research": "📑 Depth Research writing per-stock reports…",
        "investment_specialist": "💼 Investment Specialist building the final strategy…",
    }

    async for node_name, log in advisor.stream(inputs):
        report += log + "\n\n---\n\n"
        next_hint = stage_labels.get(node_name, "")
        yield report + (f"_{next_hint}_" if next_hint else "")


# --------------------------------------------------------------------------- #
# UI layout
# --------------------------------------------------------------------------- #
with gr.Blocks(
    title="AI Investment Advisor", theme=gr.themes.Default(primary_hue="emerald")
) as ui:
    gr.Markdown(
        "## 💹 AI Investment Advisor\n"
        "A five-agent LangGraph pipeline: **Investment Consultant → Strategy Consultant "
        "→ Market Research → Depth Research → Investment Specialist**."
    )

    with gr.Row():
        # ------------------------------------------------------------------ #
        # Left column — inputs
        # ------------------------------------------------------------------ #
        with gr.Column(scale=1):

            # ── Market selection ─────────────────────────────────────────── #
            gr.Markdown("### 🌍 Market")
            market = gr.Radio(
                choices=["US", "India"],
                value="US",
                label="Stock exchange universe",
                info="US → NYSE / NASDAQ    |    India → NSE / BSE",
            )

            # ── Investor profile ─────────────────────────────────────────── #
            gr.Markdown("### 🧾 Your profile")
            with gr.Row():
                capital = gr.Number(label="Investable capital", value=100_000, min_width=160)
                currency = gr.Dropdown(
                    choices=["USD", "INR", "EUR", "GBP", "JPY"],
                    value="USD",
                    label="Currency",
                    min_width=100,
                )
            risk = gr.Radio(
                choices=["Conservative", "Moderate", "Aggressive"],
                value="Moderate",
                label="Risk-taking ability",
            )
            with gr.Row():
                age = gr.Number(label="Age", value=35, min_width=120)
                dependants = gr.Number(label="Dependants", value=0, min_width=120)
            occupation = gr.Textbox(label="Occupation", placeholder="e.g. Software Engineer")
            marital_status = gr.Dropdown(
                choices=["Single", "Married", "Divorced", "Widowed"],
                value="Single",
                label="Marital status",
            )
            personal_goal = gr.Textbox(
                label="Personal goal",
                placeholder="e.g. Build a retirement corpus in 20 years",
            )

            # ── Market focus ─────────────────────────────────────────────── #
            gr.Markdown("### 📊 Market focus")
            segment = gr.Textbox(
                label="Segment / industry to research",
                placeholder="e.g. Electric Vehicles, Semiconductors, Renewable Energy",
            )

            run_button = gr.Button("🚀 Generate Investment Strategy", variant="primary")

        # ------------------------------------------------------------------ #
        # Right column — streaming report
        # ------------------------------------------------------------------ #
        with gr.Column(scale=2):
            report = gr.Markdown(
                "_Fill in your profile and a market segment on the left, "
                "then click **Generate Investment Strategy**._",
                label="Advisory report",
            )

    # ---------------------------------------------------------------------- #
    # Wiring
    # ---------------------------------------------------------------------- #

    # Auto-suggest currency when market changes
    market.change(
        fn=suggest_currency,
        inputs=[market],
        outputs=[currency],
    )

    # Run the pipeline
    run_button.click(
        fn=run_pipeline,
        inputs=[
            market,
            capital,
            currency,
            risk,
            age,
            occupation,
            marital_status,
            dependants,
            personal_goal,
            segment,
        ],
        outputs=[report],
    )


if __name__ == "__main__":
    ui.launch(inbrowser=True)
