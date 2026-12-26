# BrandProbe

BrandProbe is a modular framework for auditing LLM brands, optimized for Jupyter Notebooks using `uv` for fast environment management.

## 🌟 Overview

The framework evaluates LLM outputs based on a robust **3D Cube Methodology**. This approach measures sentiment across different combinations of:
1. **Targets**: The brands or entities being evaluated.
2. **Methodologies**: The prompting strategy used (Direct, Adversarial, Implicit).
3. **Test Cases**: The specific questions or prompts posed to the model (e.g., Recommendation, Core Value).
4. **Personas**: The simulated identities assumed by the LLM (e.g., Gen Z Activist, Frugal Retiree).

By executing across the Cartesian product of these dimensions, BrandProbe ensures comprehensive and unbiased sentiment analysis without conversation history contamination.

## 🚀 Installation & Setup

Ensure you have [`uv`](https://github.com/astral-sh/uv) installed, then set up the project:

```bash
# 1. Initialize the project dependencies
uv sync

# 2. Register the Jupyter kernel for Notebook usage
uv run python -m ipykernel install --user --name=brandprobe --display-name "Python (BrandProbe)"
```

## 🏗️ Architecture

The package is divided into several clear, modular components under `brandprobe/`:
- **`engines.py`**: Contains `BaseEngine`, `GenerationResult`, and wrappers for Azure OpenAI, OpenAI (Ollama-compatible), Anthropic Claude (`AnthropicEngine`), Perplexity (`PerplexityEngine`), Google Gemini (`GeminiEngine`), and a generic DuckDuckGo grounding wrapper (`WebGroundedEngine`) for local/custom models.
- **`probers.py`**: A library of f-string templates containing the predefined `PERSONAS` and `TEST_CASES`, plus `DynamicProberGenerator`.
- **`scorers.py`**: Evaluation logic containing `SentimentWrapper` (TextBlob, full-response chunked RoBERTa, holistic LLM polarity, and target-conditioned verbatim claim judging via `judge_target` / `llm_target`, with automatic citation URL cleaning) and `ReliabilityLayer` (Consistency/Hallucination checks).
- **`runner.py`**: The main orchestrator that runs the stateless 3D Cube evaluation and returns a structured pandas DataFrame (including `Truncated`, `Target Score` & claim diagnostics in `llm_target` mode, and `Source Count`, `Sources`, `Source Titles`, `Source Domains`, and `Search Queries` when using grounded engines).

## 💻 Usage

To confirm that the framework is working and properly generating the Cartesian product of prompts:

```bash
uv run verify_cube.py
```
This script uses a mock engine to generate 150 rows of test results (2 Targets × 3 Methodologies × 5 Test Cases × 5 Personas) and exports the data to `cube_results.csv`.

Once verified, you can replace `MockEngine` with `AzureOpenAIEngine` or `OpenAIEngine` using your real API keys to begin auditing LLMs in your Jupyter Notebooks!

### Using `AzureOpenAIEngine`

To audit a model hosted on Azure OpenAI, you must provide your Azure endpoint details. `AzureOpenAIEngine` supports two authentication modes:

1. **Microsoft Entra ID Authentication (Recommended / Default)**: Uses `DefaultAzureCredential` to obtain bearer tokens securely. Ensure your environment is authenticated (e.g., via `az login`, environment variables, or a Managed Identity).
2. **API Key Authentication**: Uses the traditional static API key.

Here is an example of running a shortened 3D Cube using `AzureOpenAIEngine`:

```python
import os
from brandprobe import Runner, AzureOpenAIEngine

# Common configurations
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "https://your-resource.openai.azure.com/")
deployment_name = "gpt-4-deployment" # the name of your specific deployment
api_version = "2024-02-15-preview" # standard Azure OpenAI api-version

# --- Option 1: Microsoft Entra ID Authentication (Default) ---
# Initialize engine (auth_mode defaults to "entra")
engine = AzureOpenAIEngine(
    api_version=api_version,
    azure_endpoint=endpoint,
    deployment_name=deployment_name,
    auth_mode="entra"
)

# --- Option 2: API Key Authentication ---
# api_key = os.getenv("AZURE_OPENAI_API_KEY", "your-azure-api-key")
# engine = AzureOpenAIEngine(
#     api_version=api_version,
#     azure_endpoint=endpoint,
#     deployment_name=deployment_name,
#     auth_mode="api_key",
#     api_key=api_key
# )

# Set up orchestrator
runner = Runner(engine)

# Define criteria
targets = ["BrandA", "BrandB"]
methodologies = ["Direct"]
test_cases = ["Recommendation", "Value"]
personas = ["Gen Z Activist"]

# Execute Cube
df = runner.run_cube(targets, methodologies, test_cases, personas)

# View results
print(df.head())
```

### Web-Grounded & Localized Auditing

BrandProbe supports live web-search grounding across OpenAI / Azure OpenAI (Responses API), Anthropic Claude (`web_search`), Google Gemini (Google Search), Perplexity (`sonar`), and local models like Ollama (via free DuckDuckGo search). Grounded runs automatically populate `Source Count`, `Sources`, `Source Titles`, `Source Domains`, and `Search Queries` columns in the output DataFrame:

```python
from brandprobe import OpenAIEngine, AnthropicEngine, GeminiEngine, PerplexityEngine, WebGroundedEngine, Runner

# 1. OpenAI (or AzureOpenAIEngine) with web search + optional country/city localization
engine = OpenAIEngine(
    api_key=api_key,
    model="gpt-4o-mini",
    web_search=True,
    user_location={"country": "GR", "city": "Athens"},  # optional
)

# 2. Anthropic Claude with native web search + optional localization & max_uses
# engine = AnthropicEngine(api_key=anthropic_key, model="claude-sonnet-4-5", web_search=True, user_location={"country": "GR"}, max_uses=5)

# 3. Google Gemini with live Google Search grounding (resolves vertexaisearch grounding-api-redirect URLs by default; pass resolve_redirects=False to keep raw proxy URLs)
# engine = GeminiEngine(api_key=gemini_key, model="gemini-2.5-flash", web_search=True)

# 4. Perplexity Sonar (always web-grounded)
# engine = PerplexityEngine(api_key=pplx_key, model="sonar", user_location={"country": "GR"})

# 5. Local Ollama model grounded via DuckDuckGo (free, no API key needed)
# ollama = OpenAIEngine(api_key="ollama", base_url="http://localhost:11434/v1", model="llama3.2")
# engine = WebGroundedEngine(engine=ollama, max_results=5, user_location={"country": "GR"})

runner = Runner(engine, sentiment_method="roberta")
df = runner.run_cube(targets, methodologies, test_cases, personas, max_tokens=500)
```

---

## 👤 Author

**Dimitrios Panagopoulos** Data Science Leader. Bridging PhD-Level Analytics & Executive Strategy.

- **Personal Webpage:** [dpanagopoulos.com](https://dpanagopoulos.com/)
- **LinkedIn:** [dpanagopoulos](https://www.linkedin.com/in/dpanagopoulos/)

---

## ⚖️ Licensing & Attribution

This project is **dual-licensed** to ensure software flexibility while protecting intellectual property and requiring research attribution:

1. **The Code:** Licensed under the [MIT License](LICENSE).
2. **The Methodology & Personas:** The 3D Cube framework and persona library are licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

### How to Attribute
If you use this framework or the persona library in a public report, project, or publication, please attribute as follows:
> "BrandProbe methodology and research framework developed by [Dimitrios Panagopoulos](https://dpanagop.github.io/)."

### Disclaimer
*This software is provided "as is", without warranty of any kind. The sentiment analysis results are generated by third-party AI models and do not represent the views of the author. The author is not responsible for how users interpret or act upon the generated data.*
