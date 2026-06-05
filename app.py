"""Gradio front-end for the multi-agent investment advisory pipeline.

The user provides their profile (gathered by the Investment Consultant) and a
market segment (consumed by the Strategy Consultant). The pipeline then runs the
five agents and streams each agent's output into the report panel.
"""

import gradio as gr

from sidekick import InvestmentAdvisor


async def run_pipeline(
    capital, currency, risk, age, occupation, marital_status, dependants, personal_goal, segment
):
    advisor = InvestmentAdvisor()
    await advisor.setup()

    inputs = {
        "capital": f"{capital} {currency}".strip(),
        "risk": risk,
        "age": str(age),
        "occupation": occupation,
        "marital_status": marital_status,
        "dependants": str(dependants),
        "personal_goal": personal_goal,
        "segment": segment,
    }

    report = "# 📈 Investment Advisory Report\n\n"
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


with gr.Blocks(
    title="AI Investment Advisor", theme=gr.themes.Default(primary_hue="emerald")
) as ui:
    gr.Markdown(
        "## 💹 AI Investment Advisor\n"
        "A five-agent LangGraph pipeline: **Investment Consultant → Strategy Consultant "
        "→ Market Research → Depth Research → Investment Specialist**."
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Your profile")
            with gr.Row():
                capital = gr.Number(label="Investable capital", value=100000)
                currency = gr.Dropdown(
                    ["USD", "INR", "EUR", "GBP", "JPY"], value="USD", label="Currency"
                )
            risk = gr.Radio(
                ["Conservative", "Moderate", "Aggressive"],
                value="Moderate",
                label="Risk-taking ability",
            )
            with gr.Row():
                age = gr.Number(label="Age", value=35)
                dependants = gr.Number(label="Dependants", value=0)
            occupation = gr.Textbox(label="Occupation", placeholder="e.g. Software Engineer")
            marital_status = gr.Dropdown(
                ["Single", "Married", "Divorced", "Widowed"],
                value="Single",
                label="Marital status",
            )
            personal_goal = gr.Textbox(
                label="Personal goal",
                placeholder="e.g. Build a retirement corpus in 20 years",
            )
            gr.Markdown("### Market focus")
            segment = gr.Textbox(
                label="Segment / industry to research",
                placeholder="e.g. Electric Vehicles, Semiconductors, Renewable Energy",
            )
            run_button = gr.Button("Generate Investment Strategy", variant="primary")

        with gr.Column(scale=2):
            report = gr.Markdown(
                "_Fill in your profile and a market segment, then click "
                "**Generate Investment Strategy**._",
                label="Advisory report",
            )

    run_button.click(
        run_pipeline,
        inputs=[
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
