# CMPE 255 — Part 2: Agentic EDA with the EDA Tools Agent

## Objective

Do exploratory data analysis (EDA) with an **existing AI agent** instead of writing the EDA code by hand.
The agent is the **`EDAToolsAgent`** from Business Science's open-source
[`ai-data-science-team`](https://github.com/business-science/ai-data-science-team) library.
We follow its official tutorial,
[`examples/ds_agents/eda_tools_agent.ipynb`](https://github.com/business-science/ai-data-science-team/blob/master/examples/ds_agents/eda_tools_agent.ipynb),
but run it on a different dataset.

The agent is a LangGraph ReAct tool-calling agent. We send it a plain-English instruction and the DataFrame.
The LLM decides which EDA tool to call and with which arguments. The tool runs locally on the data
and returns a text summary plus an *artifact* (tables or base64-encoded plots). The agent then writes
its answer in natural language. Our notebook only sends prompts and displays what the agent returns.

## Dataset

**IBM Telco Customer Churn**: about 7,043 customers (rows) and 21 columns. The target is **`Churn`** (`Yes` / `No`).

- Source: <https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv>
- Local path: `part2/data/raw/Telco-Customer-Churn.csv` (git-ignored; download it yourself)

## Workflow (one notebook)

| # | Step | How it's done |
|---|------|---------------|
| 1 | Initialize the agent | `EDAToolsAgent(llm, invoke_react_agent_kwargs={"recursion_limit": 10})`, then `.show(xray=1)` to draw the agent graph |
| 2 | Ask what tools it has | `invoke_agent("What tools do you have access to? Return a table.")` |
| 3 | Describe the dataset / statistical summaries | prompt the agent to use `explain_data` and `describe_dataset` |
| 4 | Missing-data analysis | prompt the agent to use `visualize_missing` (missingno matrix, bar and heatmap plots) |
| 5 | Relationships with Churn | prompt the agent to use `generate_correlation_funnel` with `target="Churn"`, `target_bin_index="Yes"` |
| 6 | Display and explain the results | show each answer with `get_ai_message(markdown=True)` and each plot with `matplotlib_from_base64` / `plotly_from_dict`, then add a short written interpretation |

The agent's figures are saved to `part2/outputs/figures/`.

### Out of scope (on purpose)

- No SweetViz or other HTML EDA report. The agent has a `generate_sweetviz_report` tool, but we don't call it.
- No D-Tale. The agent's `generate_dtale_report` tool is also not called.
- No Streamlit app. `streamlit` gets installed only because the library requires it.
- No custom or multi-agent architecture. We use the single, existing `EDAToolsAgent` as-is.
- No machine-learning model training.
- No manual EDA that replaces the agent's work. Manual code only loads the CSV, calls the agent and displays its outputs.

## Agent API (checked against the official source)

Checked against `ai-data-science-team==0.0.0.9017`, the latest PyPI release (Dec 2025). Its
`ds_agents/eda_tools_agent.py` and `tools/eda.py` are byte-identical to the current `master` branch.

```python
from ai_data_science_team.ds_agents import EDAToolsAgent
from ai_data_science_team.utils.matplotlib import matplotlib_from_base64
from ai_data_science_team.utils.plotly import plotly_from_dict
```

| Tool | Purpose | Artifact keys |
|------|---------|---------------|
| `explain_data` | text summary of the data (types, sample rows, stats) | none (text only) |
| `describe_dataset` | `df.describe()`-style statistics | `describe_df`, `describe_df_flat` |
| `visualize_missing` | missingno plots | `matrix_plot`, `bar_plot`, `heatmap_plot` |
| `generate_correlation_funnel` | binarizes features (pytimetk), correlates them with one target level | `correlation_data`, `plot_image`, `plotly_figure` |
| `generate_sweetviz_report` | *(not used)* | none |
| `generate_dtale_report` | *(not used)* | none |

Agent methods we use: `invoke_agent(user_instructions, data_raw)`, `get_ai_message(markdown=True)`,
`get_artifacts()`, `get_tool_calls()`, `show(xray=1)`.

### Things to watch for

- **The tutorial's artifact indexing doesn't match the released code.** `get_artifacts()` unwraps the result
  when only one tool was called, so `get_artifacts()['visualize_missing']` from the tutorial can raise a
  `KeyError`. Read `agent.response['eda_artifacts']['<tool_name>']` instead, and check `get_tool_calls()`
  to see which tools the LLM actually called.
- **LLM output is not deterministic.** The agent may choose different tools or wording on each run, so the
  notebook prints the tool calls to show what it did.
- **`TotalCharges` is stored as text** in this CSV, and a few blank values are spaces rather than NaN.
  `visualize_missing` therefore might show zero missing values. We'll report what the agent actually finds
  and not hide it with manual cleaning.
- **The agent pipes all columns into the correlation funnel**, including `customerID`. pytimetk lumps rare
  categories into `-OTHER`, so the ID column should end up with no visible effect. We'll verify this when we run it.
- **LangGraph deprecation warnings** about `create_react_agent` are expected; they're harmless.
- **What the LLM sees:** only the tools' text results (summaries, statistics, the funnel table). The full
  DataFrame stays local in the agent's state.

## Setup

Requirements: **Python 3.12**. LangChain 1.x needs 3.11 or newer. Use a separate virtual environment for
Part 2 so the Part 1 `.venv` stays untouched. You also need an OpenAI API key.

```powershell
cd part2
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name cmpe255-part2 --display-name "CMPE255 Part 2 (agentic EDA)"
```

Create `part2/.env`. It is git-ignored, so never commit it:

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4.1-mini
```

Download the dataset:

```powershell
curl.exe -L -o data/raw/Telco-Customer-Churn.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

## Folder layout

```
part2/
├── README.md            ← this file
├── requirements.txt     ← Part 2 dependencies (separate from Part 1)
├── .env                 ← your API key (git-ignored, you create it)
├── .venv/               ← Part 2 virtual environment (git-ignored)
├── data/raw/            ← Telco CSV (git-ignored)
├── notebooks/           ← the agentic EDA notebook (next step)
└── outputs/figures/     ← plots produced by the agent
```
