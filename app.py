"""Gradio front-end for the multi-agent investment advisory pipeline.

The user provides their profile (gathered by the Investment Consultant) and a
market segment (consumed by the Strategy Consultant). The pipeline then runs the
five agents and streams each agent's output into the report panel.
"""

import gradio as gr

from agents import InvestmentAdvisor, MARKET_CONFIG


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def suggest_currency(market: str) -> str:
    """Auto-suggest the currency that matches the chosen market."""
    return MARKET_CONFIG.get(market, MARKET_CONFIG["US"])["default_currency"]


# --------------------------------------------------------------------------- #
# Main pipeline runner (async generator → live streaming into the report pane)
# --------------------------------------------------------------------------- #
STAGE_LABELS = {
    "investment_consultant": "🧾 Investment Consultant gathering requirements…",
    "strategy_consultant": "🧠 Strategy Consultant engineering the research prompt…",
    "market_research": "🔎 Market Research shortlisting stocks…",
    "depth_research": "📑 Depth Research writing per-stock reports…",
    "investment_specialist": "💼 Investment Specialist building the final strategy…",
    "investment_evaluator": "🧑‍⚖️ Head of Investments reviewing the strategy…",
    "sector_consent": "⏸️ Awaiting your decision on sector expansion…",
}


def _hidden_consent():
    """Return the no-op updates that keep the consent panel hidden."""
    return gr.update(visible=False), gr.update(), gr.update()


def _show_consent(payload):
    """Build the updates that reveal the consent panel for a sector decision."""
    sectors = payload.get("suggested_sectors", [])
    question = payload.get("question", "")
    reason = payload.get("reason", "")
    text = (
        "### 🧑‍⚖️ Client consent required\n"
        f"{question}\n\n"
        f"_Rationale from the Head of Investments:_ {reason}"
    )
    return (
        gr.update(visible=True),
        gr.update(value=text),
        gr.update(choices=sectors, value=sectors),
    )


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

    market_badge = f"🇺🇸 US (NYSE / NASDAQ)" if market == "US" else "🇮🇳 India (NSE / BSE)"
    report = f"# 📈 Investment Advisory Report\n**Market:** {market_badge}\n\n"
    # outputs: report, advisor_state, consent_panel, consent_md, sector_choices
    yield report + "_Running the agent pipeline…_", advisor, *_hidden_consent()

    async for node_name, payload in advisor.stream(inputs):
        if node_name == "__interrupt__":
            # Pause for client consent — reveal the panel and stop until a button fires.
            yield report, advisor, *_show_consent(payload)
            return
        report += payload + "\n\n---\n\n"
        next_hint = STAGE_LABELS.get(node_name, "")
        yield report + (f"_{next_hint}_" if next_hint else ""), advisor, *_hidden_consent()


async def resume_pipeline(advisor, approved, chosen_sectors, report):
    """Resume a paused run after the client approves or declines sector expansion."""
    if advisor is None:
        yield report, *_hidden_consent()
        return

    decision = {"approved": bool(approved), "sectors": list(chosen_sectors or [])}
    decided = (
        f"_You approved: {', '.join(chosen_sectors) or '(none)'}_"
        if approved
        else "_You declined cross-sector expansion._"
    )
    report = f"{report}\n\n{decided}\n\n---\n\n"
    yield report, *_hidden_consent()

    async for node_name, payload in advisor.resume(decision):
        if node_name == "__interrupt__":  # guarded: only one consent per run
            yield report, *_show_consent(payload)
            return
        report += payload + "\n\n---\n\n"
        next_hint = STAGE_LABELS.get(node_name, "")
        yield report + (f"_{next_hint}_" if next_hint else ""), *_hidden_consent()


async def approve_sectors(advisor, chosen_sectors, report):
    async for out in resume_pipeline(advisor, True, chosen_sectors, report):
        yield out


async def decline_sectors(advisor, report):
    async for out in resume_pipeline(advisor, False, [], report):
        yield out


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
        # Right column — streaming report + consent gate
        # ------------------------------------------------------------------ #
        with gr.Column(scale=2):
            # Holds the live advisor so the consent buttons resume the same run.
            advisor_state = gr.State(None)

            # Human-in-the-loop consent panel (hidden until the Head of Investments
            # recommends expanding beyond the chosen theme).
            with gr.Group(visible=False) as consent_panel:
                consent_md = gr.Markdown()
                sector_choices = gr.CheckboxGroup(
                    choices=[], label="Sectors to add", interactive=True
                )
                with gr.Row():
                    approve_button = gr.Button("✅ Approve & broaden", variant="primary")
                    decline_button = gr.Button("✋ Decline, keep my theme")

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

    consent_outputs = [report, advisor_state, consent_panel, consent_md, sector_choices]

    # Run the pipeline (streams until completion or a consent pause)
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
        outputs=consent_outputs,
    )

    # Consent decisions resume the same paused run
    approve_button.click(
        fn=approve_sectors,
        inputs=[advisor_state, sector_choices, report],
        outputs=[report, consent_panel, consent_md, sector_choices],
    )
    decline_button.click(
        fn=decline_sectors,
        inputs=[advisor_state, report],
        outputs=[report, consent_panel, consent_md, sector_choices],
    )


if __name__ == "__main__":
    ui.launch(inbrowser=True)
