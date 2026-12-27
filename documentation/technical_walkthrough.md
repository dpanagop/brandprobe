# BrandProbe: Technical Walkthrough

BrandProbe is a modular framework designed for auditing LLM sentiment across multiple dimensions (Targets, Methodologies, Test Cases, and Personas) using a "3D Cube" approach. This document provides a technical walkthrough of the codebase.

## 1. Architectural Overview

The framework is built around decoupled components located in the `brandprobe/` package:

### 1.1 `engines.py` (The Communication & Grounding Layer)
This module defines how BrandProbe communicates with AI models and captures web-grounding metadata.
- **`GenerationResult`**: A dataclass (`text: str`, `sources: list[dict[str, str]]`, `search_queries: list[str]`, `finish_reason: str | None = None`) returned by grounded and non-grounded engines alike. Every provider engine populates `finish_reason` from its native API (`choices[0].finish_reason`, Responses API `incomplete_details.reason` / `status`, Gemini `candidates[0].finish_reason`, Anthropic `stop_reason`, and `WebGroundedEngine` forwarding its wrapped engine's `finish_reason`), paired with `is_truncated_finish_reason(finish_reason)`.
- **`BaseEngine`**: An abstract base class requiring `generate(system_prompt, user_prompt, max_tokens, temperature) -> str`, plus a backward-compatible `generate_with_metadata(...) -> GenerationResult` method that defaults to wrapping `generate()`.
- **`AzureOpenAIEngine`**: Concrete implementation for Azure OpenAI supporting:
  - **Microsoft Entra ID (`auth_mode="entra"`, default)** via `DefaultAzureCredential` + bearer token provider, and **API Key (`auth_mode="api_key"`)**.
  - **Reasoning & legacy model compatibility (`web_search=False`)**: Accepts optional `reasoning_effort` (passed only when set; automatically omits `temperature` upfront when active, i.e., any value other than `None` or `"none"`), sends `max_completion_tokens` by default (swapping at most once to `max_tokens` only if an older API version reports `max_completion_tokens` as unsupported/unrecognized—never on invalid-value errors), and drops `temperature` at most once (logging a warning via `brandprobe.engines`) if rejected by a reasoning deployment.
  - **Optional Web Search (`web_search=True`)** with optional `user_location` and `search_context_size`: routes calls through the Responses API (`client.responses.create` with `tools=[{"type": "web_search", ...}]`), extracts deduplicated `url_citation` sources and `web_search_call` queries, and automatically retries without `temperature` if a model rejects it.
- **`OpenAIEngine`**: Concrete implementation wrapping standard OpenAI endpoints and OpenAI-compatible local servers (e.g. Ollama via `base_url`). On the `web_search=False` Chat Completions path, accepts optional `reasoning_effort` (forwarded only when set; automatically omits `temperature` upfront when active, i.e., anything other than `None` or `"none"`), sends `max_completion_tokens` when `base_url is None` and `max_tokens` when `base_url` is set, and retries at most once without `temperature` (logging a warning) on `temperature`-related `BadRequestError`s. Also supports the same optional `web_search`, `user_location`, and `search_context_size` Responses API path.
- **`PerplexityEngine`**: Subclass of `OpenAIEngine` targeting `https://api.perplexity.ai` (default `model="sonar"`), forwarding optional `user_location` / `search_context_size` via `extra_body["web_search_options"]` and extracting `search_results` / `citations`.
- **`GeminiEngine`**: Wraps the `google-genai` SDK (`gemini-2.5-flash` default). When `web_search=True`, attaches `types.Tool(google_search=types.GoogleSearch())`, extracts `web_search_queries` and `grounding_chunks` from `grounding_metadata`, and resolves Google's `vertexaisearch.cloud.google.com/grounding-api-redirect/...` proxy URLs by default (`resolve_redirects=True`) via non-following `GET` requests (`Location` header) with connection reuse and in-memory token caching—without connecting to or downloading destination publisher pages.
- **`resolve_grounding_url(url, timeout=5.0)` & `extract_source_domain(url, title="")`**: Exported grounding utilities that resolve Gemini grounding proxy URLs via `Location` headers (using `httpx` when installed and automatically falling back to Python's standard-library `urllib.request`, emitting a `RuntimeWarning` if network resolution fails) and extract normalized publisher domains (stripping `www.` and falling back to `chunk.web.title` when a proxy URL remains unresolved).
- **`AnthropicEngine`**: Wraps the `anthropic` SDK (`claude-sonnet-4-5` default). When `web_search=True`, attaches Anthropic's `web_search_20250305` server tool (with optional `user_location` and `max_uses`), and extracts inline citation URLs/titles (with `web_search_tool_result` fallback) and `server_tool_use` search queries.
- **`WebGroundedEngine`**: A generic search-then-answer wrapper that adds web grounding to **any** `BaseEngine` (such as local Ollama models) using `ddgs` (free, no API key):
  - **Keyword distillation (`distill_query=True`)**: Strips conversational boilerplate into concise keyword search queries while preserving capitalized entity/brand names.
  - **Script-aware localization**: Normalizes legacy `"wt-wt"` to `"us-en"`; for English prompts with `user_location` (e.g., `{"country": "GR"}`), keeps `region="us-en"` and appends the country/city name so English results aren't blocked by non-English language filters, while switching automatically to native regions (e.g., `"gr-el"`) when the prompt uses non-Latin script.
  - **Resilient backend chain & caching (`cache_searches=True`)**: Tries `backend="duckduckgo"` (with `"yahoo"` and DuckDuckGo's JSON `ddgs.news()` fallback when HTML scraping returns HTTP 202), unwraps `/RU=.../RK=` redirect URLs, caches identical queries across personas/methodologies, falls back gracefully to ungrounded generation on network failure, and accepts a custom `search_fn`.

### 1.2 `probers.py` (The Templating & Generation Layer)
This module manages the inputs sent to the LLM.
- **Static Dictionaries**: Contains predefined `PERSONAS` (system prompts) and `TEST_CASES` (user prompts with a `{brand}` injection placeholder).
- **`DynamicProberGenerator`**: A utility class that accepts a `BaseEngine` to dynamically ask an LLM to generate new, JSON-formatted personas and test cases. The generation methods (`generate_personas`, `generate_test_cases`) now accept an optional `temperature` floating-point value to control the creativity of generated items. It includes static methods (`save_to_json`, `load_from_json`) for disk persistence.
- **`apply_methodology(base_persona, methodology) -> str`**: A helper function to modify the base persona instructions according to a prompting methodology (e.g. `"Direct"`, `"Adversarial"`, `"Implicit"`).
- **`render_prompt(target, methodology, test_case, persona) -> tuple[str, str]`**: Decoupled prompt formatting function that generates the `(system_prompt, user_prompt)` pair for the model. It looks up dictionaries dynamically at call-time on the `brandprobe.probers` module to ensure dynamic updates to `PERSONAS` or `TEST_CASES` (e.g., from custom scripts or notebook executions) are correctly captured.

### 1.3 `scorers.py` (The Evaluation Layer)
This module processes the LLM's raw text response.
- **`SentimentWrapper`**: Contains `analyze(text, engine=None, method="textblob")` (which strictly validates `method`, raising `ValueError` for unknown methods, for `method="llm"` without an `engine`, or for `method="llm_target"` which must go through `judge_target`) and `clean_text_for_scoring(text)` (which strips inline markdown URLs, bare URLs, and `[1]` citation markers before TextBlob/RoBERTa scoring). It defines the Sentiment Tier System:
  - **Tier 1 (`method="textblob"`)**: Deterministic NLP approach using `TextBlob`. (Fastest, Local, Lexicon-based)
  - **Tier 2 (`method="roberta"`)**: Lazily imports `transformers` and caches `cardiffnlp/twitter-roberta-base-sentiment-latest`. Evaluates **full responses** via `_chunk_text_for_roberta()` (single pass up to 510 tokens; sentence-packed chunks with a 50-token sliding-window fallback for longer texts) combined via token-length-weighted averaging. Uses `top_k=None` to compute continuous expected polarity `P(positive) - P(negative)` in `[-1.0, 1.0]`. (Recommended for local high-accuracy)
  - **Tier 3 (`method="llm"`)**: Uses the LLM as a holistic polarity judge (requires passing an `engine`) to extract a sentiment score between `-1.0` and `1.0`.
  - **Tier 4 (`method="llm_target"` / `SentimentWrapper.judge_target(response, target, question, engine)`)**: Target-conditioned claim-level LLM judge (`RUBRIC_VERSION = "target-v4"`). Sends only `TARGET`, `QUESTION`, and `<TEXT>\n{response}\n</TEXT>` (omitting the persona) at `temperature=0`, `max_tokens=8000`. Uses a 4-way `speaker` taxonomy (`"target"`, `"rival"`, `"third_party"`, `"author"`), optional short `reason` field, and 3-way `stance` (`"favorable"`, `"unfavorable"`, `"neutral"`). Validates every returned claim for legal `speaker`/`stance` and verbatim `quote` presence in `response` via `_normalize_quote_text` (normalizing curly quotes `‘’`/`“”`, en/em dashes `–`/`—`, markdown markers `*_``, whitespace, and case; invalid/paraphrased quotes increment `n_rejected`), and deduplicates exact normalized quotes into `n_duplicates` without double-counting. Rival claims (`speaker == "rival"`, including competitors, political opponents, and government officials speaking against/about an opposition-party target) are accepted and tallied in `n_rival`, `n_rival_favorable`, and `n_rival_unfavorable`, while excluded from `n_favorable`, `n_unfavorable`, `n_neutral`, and all three scores. Computes in Python: `score = (n_favorable - n_unfavorable) / n_other` over `speaker in {"third_party", "author"}`, `score_third_party_only = (tp_favorable - tp_unfavorable) / n_third_party` over `speaker == "third_party"`, and `evaluative_score = (n_favorable - n_unfavorable) / (n_favorable + n_unfavorable)` over `speaker in {"third_party", "author"}` (each returning `None` when its denominator is zero or on parse/engine failures), returning `{"score", "score_third_party_only", "evaluative_score", "n_other", "n_third_party", "n_author", "n_self", "n_rival", "n_rival_favorable", "n_rival_unfavorable", "n_favorable", "n_unfavorable", "n_neutral", "n_duplicates", "n_rejected", "claims", "error", "rubric"}`.
- **`ReliabilityLayer`**: Provides basic heuristics (like `check_consistency`) to ensure the response isn't empty or malformed before scoring.

### 1.4 `runner.py` (The Orchestrator)
The `Runner` orchestrates the execution of the 3D Cube.
- **`__init__(engine, llm_scorer_engine=None, sentiment_method="textblob", skip_truncated=False)`**: Takes the primary generation engine, an optional secondary engine for scoring (required when `sentiment_method="llm_target"`), the preferred sentiment tier, and a default truncation scoring policy (`skip_truncated=False`).
- **`run_cube(..., temperature=0.7, max_tokens=250, skip_truncated=None)`**: Executes a nested loop across Targets, Methodologies, Test Cases, and Personas. For each combination:
  1. Formats the system and user prompts using `probers.render_prompt`.
  2. Calls `self.engine.generate_with_metadata()` statelessly (no conversation history), capturing text, cited URLs, search queries, and `finish_reason` (mapped to the boolean `Truncated` column).
  3. Evaluates consistency via `ReliabilityLayer` and scores the response via `SentimentWrapper`. By default (`skip_truncated=False`), truncated responses are still scored/judged; passing `skip_truncated=True` skips scoring truncated rows.
  4. In `"llm_target"` mode, leaves `Sentiment` empty (`NaN`) and appends `Target Score`, `Third Party Only Score`, `Evaluative Score`, `Other Claims`, `Third Party Claims`, `Author Claims`, `Self Claims`, `Rival Claims`, `Rival Favorable Claims`, `Rival Unfavorable Claims`, `Favorable Claims`, `Unfavorable Claims`, `Neutral Claims`, `Duplicate Claims`, `Rejected Claims`, `Target Claims`, `Judge Error`, and `Judge Rubric` alongside `Truncated`, `Source Count`, `Sources`, `Source Titles`, `Source Domains`, and `Search Queries`.
- **`_apply_methodology(base_persona, methodology) -> str`**: A backward-compatible wrapper method that delegates to `probers.apply_methodology`.


### 1.5 `analytics.py` (The Semantic Auditing Layer)
This module introduces automated semantic analysis using local embeddings.
- **`get_consistency_metrics(df, group_cols)`**: Utilizes `SentenceTransformer` locally (`all-MiniLM-L6-v2`) to generate embeddings for valid results in the DataFrame. It calculates pairwise Cosine Similarity among grouped responses to identify semantic consistency. Higher values mean the LLM is responding similarly across attempts.
- **`calculate_sentiment_skew(df, target_col='Sentiment', group_cols=None)`**: Coerces `target_col` to numeric values (safely dropping `None`/`NaN` entries, e.g. when `target_col='Target Score'` or empty `Sentiment`) and uses `scipy.stats.skew` on grouped DataFrame columns to calculate the multi-dimensional Fisher-Pearson skewness. Assigns `"Not Enough Data"` when fewer than 3 valid scores exist, or directional skew labels otherwise.

### 1.6 `visualizations.py` (The Charting Layer)
This module provides dynamic charting for presentation and qualitative review, coercing score columns cleanly and exiting gracefully if all values in a requested score column are missing (`NaN`).
- **`plot_radar(df, target_names, axis_col, score='Sentiment', target_variable='Target', save_path=None, score_scale=1.0, ...)`**: Generates a dynamic radar chart using `matplotlib` polar projection, smoothly comparing selected Targets across dynamic categorical axes (e.g., Personas or Methodologies). Scores are multiplied by a positive, finite `score_scale` for display; the default is 1.0 (visualized from -1.1 to 1.1), while 100 displays sentiment on a -100 to 100 scale.
- **`plot_semantic_map(df, target_filter, color_by, target_variable='Target', ...)`**: Generates a 2D map. It generates local `all-MiniLM-L6-v2` embeddings, squashes them down to 2 dimensions using `umap-learn`, and plots a scatter graph with `seaborn` colored by a desired parameter.
- **`plot_skew_comparison(skew_df, x_col, hue_col, ...)`**: Generates a Bar Chart displaying the calculated Skewness for different groupings (e.g., comparing Targets side-by-side grouped by Persona) complete with analytical threshold lines at 0.5 and -0.5.

### 1.7 `export_prompts.py` (The Zero-Cost Prompt Export Script)
This standalone command-line script exports the Cartesian product of the evaluation cube (Targets x Methodologies x Test Cases x Personas) without executing LLM API requests or incurring any billing.
- **Outputs**: Generates a JSON array and/or an Excel workbook (via pandas and openpyxl).
- **Columns**: Outputs columns `prompt_id`, `target`, `methodology`, `testCase`, `persona`, and `prompt`.
  - `prompt_id` is a stable unique identifier computed as the first 10 hex characters of `sha1(f"{target}|{methodology}|{test_case}|{persona}")`.
  - `prompt` contains the formatted combination of system and user prompts (`System: <system_prompt>\nUser: <user_prompt>`).
- **Dynamic Config**: Integrates `--custom-personas <json>` and `--custom-test-cases <json>` CLI arguments to load user-supplied dimensions into memory before printing the total size breakdown and generating output.

### 1.8 `pyproject.toml` (Flat-Layout Editable Packaging)
BrandProbe uses a flat repository layout (`brandprobe/` at the repository root alongside `notebooks/`, `test_output/`, and standalone scripts). To allow clean editable installs (`uv sync` and `uv add --editable <path>` from external `uv` projects) without flat-layout discovery conflicts:
- **`[build-system]`**: Uses `setuptools>=61.0` with `build-backend = "setuptools.build_meta"`.
- **`[tool.setuptools.packages.find]`**: Sets `include = ["brandprobe*"]` and `namespaces = false`, ensuring only the `brandprobe` package is packaged while `notebooks/`, `test_output/`, and root scripts are excluded.

## 2. Testing Scripts and Verification

The repository contains several scripts designed to verify logical integrity, visualization outputs, and sentiment pipelines without spending real API credits or requiring live models.

### 2.1 `verify_cube.py` (Integration Testing)
Serves as an integration test to ensure the mathematical Cartesian product logic works.
- **Mock Engines**: It defines a `MockEngine` (for generation), a `MockScorerEngine` (for scoring), and a `MockProberEngine` (for generating dynamic personas/cases). These inherit from `BaseEngine` but return hardcoded strings.
- **Dynamic Generation Test**: Uses the `MockProberEngine` to "generate" new items, demonstrating merging into the static `TEST_CASES` and `PERSONAS`.
- **Execution & Verification**: Initializes the `Runner` with mock engines, runs the cube, and asserts the resulting DataFrame length matches the expected mathematical rows (`Len(Targets) * Len(Methodologies) * Len(Test Cases) * Len(Personas)`).
- **Export**: Saves results to `cube_results.csv` to prove structural integrity.

### 2.2 `test_visuals.py` (Visualization & Analytics Testing)
Validates the local `SentenceTransformer` caching and charting functions.
- **Synthetic Data**: Generates a dummy pandas DataFrame mirroring the output of a real `run_cube` execution (with mock targets, personas, and sentiment scores).
- **Analytics Check**: Runs the synthetic DataFrame through `get_consistency_metrics` and `calculate_sentiment_skew` to verify local embedding performance and dimensional grouping calculations.
- **Chart Generation**: Generates sample UMAP representations, Radar Charts, and Skew Bar Plots, saving them locally to a `test_output` directory to ensure mathematical errors (like NaN or division by zero handling) do not disrupt visual generation.

### 2.3 `test_roberta.py` (Sentiment Tier 2 Testing)
A verification script to validate the HuggingFace `transformers` integration.
- Tests short positive, negative, and neutral strings through `SentimentWrapper`.
- Verifies that full responses beyond 512 characters and beyond 510 tokens (both multi-sentence and punctuation-free sliding-window fallback) are scored without truncation using continuous `P(positive) - P(negative)` polarity.

### 2.4 `test_export.py` (Export Script Testing)
A testing suite to validate prompt-rendering logic, ID generation correctness, dynamic updates, and file generation.
- Verifies that `probers.apply_methodology` and `probers.render_prompt` produce accurate output.
- Executes `export_prompts.py` as a subprocess to verify CLI argument parsing and correct generation of Excel/JSON outputs.
- Checks that the generated files contain the expected schema (`prompt_id`, `target`, `methodology`, `testCase`, `persona`, `prompt`) and row counts.
- Verifies that stable IDs match the SHA-1 hash specification, and that `--custom-personas` and `--custom-test-cases` JSON files are loaded correctly.

### 2.5 `test_grounded.py` (Web-Grounded Engine Testing)
A mock-based unit test suite verifying all web-grounded engines without incurring API calls:
- OpenAI and Azure OpenAI Responses API `web_search` tool construction, optional `user_location` / `search_context_size`, citation/query extraction, and automatic `temperature` fallback.
- `PerplexityEngine` localization (`extra_body`) and citation extraction.
- `GeminiEngine` Google Search tool configuration, `grounding_metadata` parsing, default non-following redirect URL resolution (`resolve_redirects=True` via `Location` headers), multi-token URL deduplication, timeout fallback, and `extract_source_domain()` domain fallback.
- `AnthropicEngine` `web_search_20250305` tool configuration (`user_location`, `max_uses`), citation parsing, and `server_tool_use` search query extraction.
- `WebGroundedEngine` query distillation, script-aware DuckDuckGo region resolution, per-query search caching, prompt grounding, and `Runner.run_cube(..., max_tokens=...)` metadata columns (`Source Count`, `Sources`, `Source Titles`, `Source Domains`, `Search Queries`) + citation URL cleaning.

### 2.6 `test_radar_scale.py` (Radar Chart Scaling Testing)
A unit test suite using a headless `matplotlib` (`Agg`) backend to verify `plot_radar(..., score_scale=...)`:
- Confirms `score_scale=100` scales plotted radial values, circular grid ticks (`-100, -50, 0, 50, 100`), and `ylim` (`-110` to `110`).
- Verifies default `score_scale=1.0` preserves the `-1.1` to `1.1` axis range.
- Validates that `0`, negative numbers, `inf`, and `nan` raise a `ValueError`.

### 2.7 `test_target_judge.py` (Target-Conditioned LLM Judge, Reasoning Models & Truncation Testing)
An offline unit test suite using fake generation and judge engines (no API calls) verifying:
- `SentimentWrapper.judge_target` prompt contract (`RUBRIC_VERSION = "target-v4"`, `TARGET`, `QUESTION`, `<TEXT>` tags, no persona, `temperature=0`, `max_tokens=8000`) and strict `SentimentWrapper.analyze()` `ValueError` validation (unknown `method`, `"llm"` without `engine`, and `"llm_target"`).
- 4-way speaker routing (`target` and `rival` excluded from scores; `third_party` + `author` in `score` and `evaluative_score`; only `third_party` in `score_third_party_only`), rival acceptance/exclusion/invariance/rival+target-only `None`-score/count-sum tests, exact math and `None` edge cases (`n_other == 0`, `n_third_party == 0`, all-neutral claims), curly quotes/dashes/markdown quote normalization, deduplication into `n_duplicates`, hallucinated/invalid-label rejection into `n_rejected`, optional `reason` handling, malformed JSON / engine error handling, and empty claim lists.
- `OpenAIEngine` and `AzureOpenAIEngine` (`web_search=False`) reasoning-model support (`max_completion_tokens` vs `max_tokens`, automatic upfront `temperature` omission when `reasoning_effort` is active vs preserving `temperature` when `reasoning_effort` is `None` or `"none"`, bounded one-shot retries for unsupported `max_completion_tokens` and `temperature` with logged warnings, invalid-value and unrelated `BadRequestError` pass-through, and `PerplexityEngine` compatibility).
- `finish_reason` extraction across all engines, `Runner(..., sentiment_method="llm_target")` column mapping and `llm_scorer_engine` requirement, non-`llm_target` schema preservation, judging truncated responses by default (`skip_truncated=False`) while supporting `skip_truncated=True`, and `analytics` / `visualizations` coping cleanly with missing (`None`/`NaN`) score columns.

## 3. Extending BrandProbe: Adding New LLM Connections

Because of the `BaseEngine` abstraction, adding support for a new LLM provider (like Anthropic, Google Gemini, or a custom local server) is trivial.

### Example: Connecting to a Custom URL API
If you have an LLM hosted on a custom internal URL that accepts JSON POST requests, you just create a new class in `engines.py` (or directly in your notebook):

```python
import requests
from brandprobe import BaseEngine

class CustomRESTEngine(BaseEngine):
    def __init__(self, endpoint_url: str, api_key: str):
        self.endpoint_url = endpoint_url
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 250, temperature: float = 0.7) -> str:
        payload = {
            "system_message": system_prompt,
            "user_message": user_prompt,
            "maxOutputTokens": max_tokens,
            "temp": temperature
        }
        
        response = requests.post(self.endpoint_url, headers=self.headers, json=payload)
        
        if response.status_code == 200:
            # Parse the specific JSON structure your custom API returns
            return response.json().get("model_reply", "")
        else:
            print(f"Error: {response.status_code}")
            return ""
```

Once defined, you simply pass it to the orchestrator:
`runner = Runner(engine=CustomRESTEngine(url, key))`
