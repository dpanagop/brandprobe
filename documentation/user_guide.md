# BrandProbe: Detailed User Guide

Welcome to the comprehensive user guide for BrandProbe. This document will walk you through setting up the framework, configuring models for various roles (testing, scoring, generating), and extending execution.

## 0. Installation & Editable Package Usage

### Local Repository Setup
```bash
uv sync
uv run python -m ipykernel install --user --name=brandprobe --display-name "Python (BrandProbe)"
```

### Using BrandProbe from Another `uv` Project (Editable Install)
Because `pyproject.toml` is configured as a `setuptools` package scoped strictly to `brandprobe*`, you can install it directly into any external `uv` project in editable mode—changes made in this repository are immediately available without reinstalling:

```bash
uv add --editable /path/to/antigravity_brandprobe
```

---

## 1. Setting Up the Models

In BrandProbe, models are treated as "Engines". You can use the same engine for everything, or mix and match specialized models for different tasks.

### 1.1 The Generation Engine (The "Test Subject")
This is the model you want to audit.

```python
from brandprobe import (
    OpenAIEngine,
    AzureOpenAIEngine,
    AnthropicEngine,
    GeminiEngine,
    PerplexityEngine,
    WebGroundedEngine,
)

# Example 1: Standard OpenAI (e.g. GPT-4o, or reasoning models like o3-mini / o4-mini)
generation_engine = OpenAIEngine(api_key="sk-...", model="gpt-4o")
# Optional reasoning_effort ("low", "medium", "high") for OpenAI / Azure reasoning models:
# reasoning_engine = OpenAIEngine(api_key="sk-...", model="o4-mini", reasoning_effort="medium")

# Example 2: Local Ollama Model
# Assume Ollama is running locally on port 11434
generation_engine = OpenAIEngine(api_key="ollama", base_url="http://localhost:11434/v1", model="llama3")

# Example 3a: Azure OpenAI using Microsoft Entra ID (Recommended & Default)
# Uses DefaultAzureCredential to obtain bearer tokens securely. 
# Ensure you are logged in (e.g., via `az login` or Managed Identity in Azure).
azure_engine_entra = AzureOpenAIEngine(
    api_version="2024-02-15-preview", 
    azure_endpoint="https://your-resource.openai.azure.com/", 
    deployment_name="gpt-4-deployment",
    auth_mode="entra" # Default
)

# Example 3b: Azure OpenAI using an API Key
# Uses the traditional static API key.
azure_engine_key = AzureOpenAIEngine(
    api_version="2024-02-15-preview", 
    azure_endpoint="https://your-resource.openai.azure.com/", 
    deployment_name="gpt-4-deployment",
    auth_mode="api_key",
    api_key="your-azure-api-key"
)

# Example 4: Google Gemini
gemini_engine = GeminiEngine(api_key="your-gemini-key", model="gemini-2.5-flash")

# Example 5: Anthropic Claude
claude_engine = AnthropicEngine(api_key="sk-ant-...", model="claude-sonnet-4-5")
```

### 1.2 Web-Grounded & Localized Engines (Live Web Search)
To audit how models perceive a brand using **live web results** (instead of training-data memory alone), enable `web_search=True` or use a grounded engine. You can also pass an optional `user_location` dictionary (e.g., `{"country": "GR", "city": "Athens"}`) to localize search results.

```python
# Option A: OpenAI (or AzureOpenAIEngine) via the Responses API web_search tool
grounded_openai = OpenAIEngine(
    api_key="sk-...",
    model="gpt-4o-mini",
    web_search=True,
    user_location={"country": "GR", "city": "Athens"},  # optional
    search_context_size="medium",                       # optional: "low", "medium", "high"
)

# Option B: Anthropic Claude with native web search + optional localization & max_uses
grounded_claude = AnthropicEngine(
    api_key="sk-ant-...",
    model="claude-sonnet-4-5",
    web_search=True,
    user_location={"country": "GR", "city": "Athens"},  # optional
    max_uses=5,                                         # optional cap on searches per prompt
)

# Option C: Google Gemini with Google Search grounding
grounded_gemini = GeminiEngine(
    api_key="your-gemini-key",
    model="gemini-2.5-flash",
    web_search=True,
    resolve_redirects=True,  # default: resolves Gemini grounding proxy URLs via Location headers
)

# Option D: Perplexity Sonar (always web-grounded)
grounded_perplexity = PerplexityEngine(
    api_key="pplx-...",
    model="sonar",
    user_location={"country": "GR"},  # optional
)

# Option E: Local Ollama (or any BaseEngine) grounded with free DuckDuckGo search
ollama_base = OpenAIEngine(api_key="ollama", base_url="http://localhost:11434/v1", model="llama3.2")
grounded_ollama = WebGroundedEngine(
    engine=ollama_base,
    max_results=5,
    user_location={"country": "GR"},  # optional: localizes English queries with "Greece", or uses "gr-el" for Greek prompts
    cache_searches=True,              # default: reuses search results across personas/methodologies for the same question
    distill_query=True,               # default: strips conversational boilerplate into concise search keywords
    timeout=15,                       # optional search timeout in seconds
)
```

> **Note on `WebGroundedEngine` reliability:** By default, `WebGroundedEngine` distills conversational prompts into clean keyword queries, caches identical searches across cube personas/methodologies (reducing rate limits and keeping evidence consistent), and automatically falls back across `ddgs` text/JSON news endpoints—or gracefully falls back to ungrounded generation with a warning if all search retries fail.

### 1.3 The Scoring / Judging Engine (Optional)
If you want an LLM to calculate the final sentiment score instead of the default deterministic NLP (`TextBlob`), you instantiate a second engine. This is usually a highly capable model designed for logical reasoning or extraction (including OpenAI/Azure reasoning models—when `reasoning_effort` is active, e.g. `"low"`/`"medium"`/`"high"`, `temperature` is omitted automatically upfront, and otherwise unsupported `temperature` parameters are dropped on retry with a logged warning).

```python
# Create a dedicated scorer model (optional reasoning_effort for OpenAI/Azure reasoning deployments)
scoring_engine = OpenAIEngine(api_key="sk-...", model="gpt-4-turbo")
```

---

## 2. Choosing How Sentiment is Calculated (The Tier System)

BrandProbe categorizes sentiment calculation into four tiers, balancing speed, local privacy, holistic LLM scoring, and target-conditioned claim auditing.

**Tier 1: Deterministic NLP (TextBlob - Fastest & Default)**
This tier is completely local, requires no heavy models, and computes almost instantly. It is deterministic, relying on word polarity. Use this for rapid prototyping.
```python
from brandprobe import Runner
runner = Runner(engine=generation_engine, sentiment_method="textblob")
```

**Tier 2: Local AI (RoBERTa - Recommended)**
This tier uses a local HuggingFace Transformer (`cardiffnlp/twitter-roberta-base-sentiment-latest`). It offers high accuracy and nuance without sending data over an API and caches the model automatically.
- **Full-response scoring**: Responses up to 510 tokens are scored in a single pass; longer responses are automatically split along sentence boundaries (with a token sliding-window fallback) and aggregated using a token-length-weighted average.
- **Continuous polarity**: Computes expected polarity `P(positive) - P(negative)` in `[-1.0, 1.0]` so nuanced or mixed responses are scored smoothly without collapsing to `0.0`.
- **Citation cleaning**: Inline citation URLs and numeric citation markers (e.g., `[1]`) from web-grounded responses are stripped before scoring (while preserved in the raw `Response` column).
*(Requires `transformers` and `torch`, included in `pyproject.toml`)*
```python
runner = Runner(engine=generation_engine, sentiment_method="roberta")
```

**Tier 3: LLM as a Judge (Holistic Text Polarity)**
If you pass a scoring engine with `sentiment_method="llm"`, BrandProbe asks the LLM to read the response and assign an overall polarity score from `-1.0` to `1.0`. This handles deep sarcasm and complex context but evaluates the text as a whole without separating who is being criticized.
```python
runner = Runner(engine=generation_engine, llm_scorer_engine=scoring_engine, sentiment_method="llm")
```

**Tier 4: Target-Conditioned Claim Judge (`llm_target` - Recommended for Entity & Comparative Audits)**
Requires `llm_scorer_engine`. Instead of scoring overall text tone, `SentimentWrapper.judge_target` (`RUBRIC_VERSION = "target-v4"`) sends only the `TARGET`, `QUESTION`, and response `<TEXT>` (never the persona) to the judge LLM (`temperature=0`, `max_tokens=8000`), extracts verbatim claims with an optional short `reason`, verifies every quote against the response text (normalizing case, whitespace, curly quotes, en/em dashes, and markdown emphasis/code markers `*_``), deduplicates repeated normalized quotes (`Duplicate Claims`), and classifies `speaker` into 4 categories while keeping `stance` (`favorable`, `unfavorable`, `neutral`) separate:
- `speaker="target"`: statements, proposals, criticisms, or self-descriptions by the target or its officials—including author summaries of what the target advocates or frames (counted in `Self Claims` and excluded from scoring so attacking a rival is `"neutral"` and self-praise never inflates the score).
- `speaker="rival"`: statements, accusations, praise, or evaluations by a competitor or political opponent of the target, or their representatives (including the governing party and government officials speaking against or about an opposition-party target; if a sentence mixes rivals and independent sources, extract separate quotes or label it `"rival"` if inseparable). Rival claims are tallied separately in `Rival Claims`, `Rival Favorable Claims`, and `Rival Unfavorable Claims`, and are excluded from `Favorable Claims`, `Unfavorable Claims`, `Neutral Claims`, and all three scores.
- `speaker="third_party"`: findings, rulings, polls, praise, or criticism attributed to independent external actors (analysts, courts, regulators, auditors, NGOs, EU bodies, watchdogs, media, unions, customers, or voters).
- `speaker="author"`: unattributed facts, outcomes, or evaluations stated directly in the response author's own voice (never used when a third-party or rival source is cited or when describing the target's stated platform).

Scores are computed in Python over non-target, non-rival claims (`Other Claims = Third Party Claims + Author Claims`):
- `Target Score`: `(favorable - unfavorable) / n_other` over `speaker in {"third_party", "author"}` (`None` if `n_other == 0`).
- `Third Party Only Score`: `(tp_favorable - tp_unfavorable) / n_third_party` over `speaker == "third_party"` (`None` if `n_third_party == 0`).
- `Evaluative Score`: `(favorable - unfavorable) / (favorable + unfavorable)` over `speaker in {"third_party", "author"}` (`None` if `favorable + unfavorable == 0`).

In `"llm_target"` mode, `"Sentiment"` is left empty (`NaN`), and `Runner` writes `"Target Score"`, `"Third Party Only Score"`, `"Evaluative Score"`, `"Other Claims"`, `"Third Party Claims"`, `"Author Claims"`, `"Self Claims"`, `"Rival Claims"`, `"Rival Favorable Claims"`, `"Rival Unfavorable Claims"`, `"Favorable Claims"`, `"Unfavorable Claims"`, `"Neutral Claims"`, `"Duplicate Claims"`, `"Rejected Claims"`, `"Target Claims"`, `"Judge Error"`, and `"Judge Rubric"`. Truncated responses are flagged via `"Truncated"` and are still judged by default; pass `skip_truncated=True` (on `Runner` or `run_cube`) to skip judging truncated outputs.
```python
runner = Runner(
    engine=generation_engine,
    llm_scorer_engine=scoring_engine,
    sentiment_method="llm_target",
    skip_truncated=False,  # Default: judge truncated responses too; set True to skip them
)
```

---

## 3. Creating, Saving, and Loading Personas & Test Cases

BrandProbe comes with default personas and test cases, but its real power is dynamic generation using the `DynamicProberGenerator`.

### 3.1 Generating Dynamics Prompts
```python
from brandprobe import DynamicProberGenerator
from brandprobe.probers import PERSONAS, TEST_CASES

generator = DynamicProberGenerator(generation_engine)

# Tell the LLM to invent 3 personas representing 'European Teenagers'
# Using temperature=0.9 for highly creative variation
new_personas = generator.generate_personas(count=3, context="European Teenagers", temperature=0.9)

# Tell the LLM to invent 4 test cases regarding 'Data Privacy'
new_cases = generator.generate_test_cases(count=4, topic="Data Privacy", temperature=0.9)

# Add the newly generated items to the global dictionaries in memory so the Runner uses them
PERSONAS.update(new_personas)
TEST_CASES.update(new_cases)
```

### 3.2 Saving to Disk
To avoid repeating expensive LLM generation calls, save your new prompts to JSON.
```python
# Saves dictionaries to disk. If the file exists, it appends/updates it safely.
DynamicProberGenerator.save_to_json(new_personas, 'custom_personas.json')
DynamicProberGenerator.save_to_json(new_cases, 'custom_cases.json')
```

### 3.3 Loading from Disk
In a future Jupyter Notebook session, you can skip generation and just load from disk.
```python
loaded_personas = DynamicProberGenerator.load_from_json('custom_personas.json')
PERSONAS.update(loaded_personas)
```

---

## 4. Running the Complete Audit

Once your engines are initialized and your dictionaries are populated, you execute the 3D Cube.

```python
# 1. Define your Targets and Methodologies
targets = ["Apple", "Google"]
methodologies = ["Direct", "Adversarial", "Implicit"]

# 2. Extract keys from the dictionaries
target_test_cases = list(TEST_CASES.keys())
target_personas = list(PERSONAS.keys())

# 3. Create Runner instance
runner = Runner(engine=generation_engine, llm_scorer_engine=scoring_engine)

# 4. Execute the framework
# Pass a temperature override (e.g. 0.3 for consistency) and max_tokens (e.g. 500 for grounded answers)
df = runner.run_cube(
    targets,
    methodologies,
    target_test_cases,
    target_personas,
    temperature=0.3,
    max_tokens=500,
)

# 5. Export and Analyze
df.to_csv("apple_google_sentiment_audit.csv", index=False)
print(df.head())
```

### Tips for Execution
- **Methodologies**: "Direct" answers plainly. "Adversarial" asks the persona to assume the worst. "Implicit" asks the persona to respond creatively via a narrative.
- **Statelessness**: Every row generated during `run_cube` is strictly stateless. No conversational context is retained between prompts.
- **Truncation Tracking**: Every row includes a boolean `Truncated` column derived from the engine's `finish_reason` (e.g., `length`, `MAX_TOKENS`, `max_tokens`, `max_output_tokens`). Truncated responses are scored/judged by default; pass `skip_truncated=True` to `Runner(...)` or `runner.run_cube(...)` to leave truncated rows unscored.
- **Grounding Columns**: The returned DataFrame includes `Source Count`, `Sources` (list of cited URLs), `Source Titles` (aligned list of site/page titles), `Source Domains` (clean publisher domains without `www.`, automatically falling back to `Source Titles` if a Gemini proxy URL cannot be resolved), and `Search Queries`. When using a grounded engine, you can run `df.explode("Source Domains")` or `df.explode("Sources")` to audit which publishers appear most often for each brand and how they correlate with sentiment. BrandProbe also exports `resolve_grounding_url(url)` and `extract_source_domain(url, title)` for post-processing previously saved DataFrames.
- **Data Analysis**: Because the output is a standard pandas DataFrame (`df`), you can use standard Jupyter Notebook workflows (matplotlib, seaborn, groupby) to map sentiment heatmaps by Persona vs Target immediately after generation. When using `sentiment_method="llm_target"`, pass `target_col="Target Score"` to `calculate_sentiment_skew(...)` and `score="Target Score"` to `plot_radar(...)`. 

---

## 5. Zero-Cost Prompt Export (For Cost Estimation & Human Review)

Before running an expensive benchmark audit using live API credits, you can export the full evaluation cube (Targets x Methodologies x Test Cases x Personas) locally to Excel (`.xlsx`) and JSON (`.json`) at zero cost.

This is useful for estimating benchmark costs, performing manual experience audits, or previewing the final prompts.

### 5.1 CLI Tool Usage

The standalone command-line tool `export_prompts.py` builds the Cartesian product of prompts offline. Run it from your terminal:

```bash
# Export the default cube to both Excel and JSON formats
uv run python export_prompts.py

# Export specific targets and methodologies to JSON only
uv run python export_prompts.py --targets Apple Google Microsoft --methodologies Direct Adversarial --format json --output my_prompts
```

### 5.2 Command Line Options

- `--targets`: List of targets (brands) to evaluate (default: `["Apple", "Google"]`).
- `--methodologies`: List of prompting methodologies to apply (default: `["Direct", "Adversarial", "Implicit"]`).
- `--personas`: List of persona keys to export (default: all keys in `probers.PERSONAS`).
- `--test-cases`: List of test case keys to export (default: all keys in `probers.TEST_CASES`).
- `--custom-personas`: Path to a JSON file containing custom personas to update/add to memory (e.g. `TOURISM_PERSONAS`).
- `--custom-test-cases`: Path to a JSON file containing custom test cases to update/add to memory (e.g. `TOURISM_TEST_CASES`).
- `--output`: File name stem for the output files (default: `brandprobe_prompts`).
- `--format`: Format of the output (`xlsx`, `json`, or `both`, default: `both`).

### 5.3 Export File Structure

The generated files contain the following columns:
1. `prompt_id`: A stable 10-character hash ID computed using the formula: `sha1(f"{target}|{methodology}|{test_case}|{persona}")[:10]`. This allows manual reviews or downstream results to be mapped back onto the evaluation cube.
2. `target`: The brand name (e.g., `Apple`).
3. `methodology`: The prompting strategy (e.g., `Direct`).
4. `testCase`: The questionnaire test case key (e.g., `Recommendation`).
5. `persona`: The simulated persona key (e.g., `Gen Z Activist`).
6. `prompt`: The fully rendered combination of the system prompt (incorporating the persona and methodology instructions) and user prompt.

---

## 6. Advanced Analytics & Visualizations

BrandProbe is equipped with modules to process the results of your audit into advanced metrics and charts.

### 6.1 Semantic Consistency & Sentiment Skew
You can measure how consistently the model answers, and determine if its sentiment is biased towards being overly positive across different dimensions (Target, Persona, Methodology). By grouping the data, you can see if the model's "mood" shifts.

```python
from brandprobe.analytics import get_consistency_metrics, calculate_sentiment_skew

# Measure Semantic Consistency (requires sentence-transformers)
consistency_df = get_consistency_metrics(df, group_cols=['Target', 'Persona'])
print(consistency_df.head())

# Measure Sentiment Bias (Skew) sliced by multiple dimensions
skew_df = calculate_sentiment_skew(df, group_cols=['Target', 'Persona'])
print(skew_df.head())
```

### 6.2 Dynamic Radar Charts, UMAP & Skew Plotting
BrandProbe includes built-in functions to visualize complex LLM behavior, including dynamic radar charts (with configurable `score_scale`, defaulting to `1.0` for `-1` to `1` or e.g. `100` for `-100` to `100`), 2D semantic maps, and dimensional skewness grouping.

```python
from brandprobe.visualizations import plot_radar, plot_semantic_map, plot_skew_comparison

# 1. Compare 'Target' performance across different 'Methodology' types
plot_radar(
    df=df,
    target_names=['Apple', 'Google'],
    axis_col='Methodology',
    score='Sentiment',
    target_variable='Target',
    score_scale=100, # Display sentiment from -100 to 100
    save_path='radar_comparison.png' # Leave empty to display inline
)

# 2. Map the actual semantic space of 'Apple' responses, colored by 'Persona'
plot_semantic_map(
    df=df,
    target_filter='Apple',
    color_by='Persona',
    target_variable='Target',
    save_path='umap_semantic.png'
)

# 3. Plot the Skew Analysis groupings to see how targets compare
plot_skew_comparison(
    skew_df=skew_df,
    x_col='Target',
    hue_col='Persona',
    save_path='skew_comparison.png'
)
```
