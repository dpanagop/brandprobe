from types import SimpleNamespace
from unittest.mock import MagicMock
import httpx
from openai import BadRequestError

from brandprobe import (
    AzureOpenAIEngine,
    BaseEngine,
    GeminiEngine,
    GenerationResult,
    OpenAIEngine,
    PerplexityEngine,
    Runner,
    WebGroundedEngine,
)
from brandprobe.scorers import SentimentWrapper


def _make_mock_responses_api_obj():
    return SimpleNamespace(
        output_text="Santorini is iconic ([example.com](https://example.com/santorini)) and popular.",
        output=[
            SimpleNamespace(
                type="web_search_call",
                action=SimpleNamespace(query="Santorini tourism reviews 2026"),
            ),
            SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(
                        type="output_text",
                        text="Santorini is iconic ([example.com](https://example.com/santorini)) and popular.",
                        annotations=[
                            SimpleNamespace(
                                type="url_citation",
                                title="Santorini Guide",
                                url="https://example.com/santorini",
                            ),
                            SimpleNamespace(
                                type="url_citation",
                                title="Duplicate URL",
                                url="https://example.com/santorini",
                            ),
                            SimpleNamespace(
                                type="url_citation",
                                title="Greek Islands Review",
                                url="https://travel.example.org/greece",
                            ),
                        ],
                    )
                ],
            ),
        ],
    )


def test_openai_web_search_and_localization():
    engine = OpenAIEngine(
        api_key="test-key",
        model="gpt-4o-mini",
        web_search=True,
        user_location={"country": "GR", "city": "Athens"},
        search_context_size="medium",
    )
    engine.client = MagicMock()
    engine.client.responses.create.return_value = _make_mock_responses_api_obj()

    result = engine.generate_with_metadata("Sys", "User", max_tokens=500, temperature=0.5)
    assert isinstance(result, GenerationResult)
    assert "Santorini is iconic" in result.text
    assert len(result.sources) == 2
    assert result.sources[0]["url"] == "https://example.com/santorini"
    assert result.sources[1]["url"] == "https://travel.example.org/greece"
    assert result.search_queries == ["Santorini tourism reviews 2026"]

    call_kwargs = engine.client.responses.create.call_args.kwargs
    assert call_kwargs["model"] == "gpt-4o-mini"
    assert call_kwargs["max_output_tokens"] == 500
    assert call_kwargs["temperature"] == 0.5
    assert call_kwargs["tools"] == [
        {
            "type": "web_search",
            "user_location": {"type": "approximate", "country": "GR", "city": "Athens"},
            "search_context_size": "medium",
        }
    ]


def test_openai_web_search_temperature_fallback():
    engine = OpenAIEngine(api_key="test-key", model="o3-mini", web_search=True)
    engine.client = MagicMock()

    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(400, request=request)
    temp_err = BadRequestError("Unsupported parameter: temperature", response=response, body={})

    engine.client.responses.create.side_effect = [temp_err, _make_mock_responses_api_obj()]

    result = engine.generate_with_metadata("Sys", "User", max_tokens=400, temperature=0.7)
    assert "Santorini is iconic" in result.text
    assert engine.client.responses.create.call_count == 2
    second_call_kwargs = engine.client.responses.create.call_args_list[1].kwargs
    assert "temperature" not in second_call_kwargs


def test_azure_openai_web_search():
    engine = AzureOpenAIEngine(
        api_version="2025-03-01-preview",
        azure_endpoint="https://example.openai.azure.com/",
        deployment_name="gpt-4o-mini-deploy",
        auth_mode="api_key",
        api_key="test-key",
        web_search=True,
        user_location={"country": "GR"},
    )
    engine.client = MagicMock()
    engine.client.responses.create.return_value = _make_mock_responses_api_obj()

    result = engine.generate_with_metadata("Sys", "User", max_tokens=600)
    assert len(result.sources) == 2
    call_kwargs = engine.client.responses.create.call_args.kwargs
    assert call_kwargs["model"] == "gpt-4o-mini-deploy"
    assert call_kwargs["tools"][0]["user_location"] == {"type": "approximate", "country": "GR"}


def test_perplexity_engine_citations_and_localization():
    engine = PerplexityEngine(
        api_key="pplx-test",
        model="sonar",
        user_location={"country": "GR"},
        search_context_size="low",
    )
    engine.client = MagicMock()
    engine.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Great island destination [1][2]."))],
        citations=["https://example.com/a", "https://example.com/b"],
    )

    result = engine.generate_with_metadata("Sys", "User", max_tokens=300, temperature=0.2)
    assert result.text == "Great island destination [1][2]."
    assert [s["url"] for s in result.sources] == ["https://example.com/a", "https://example.com/b"]

    call_kwargs = engine.client.chat.completions.create.call_args.kwargs
    assert call_kwargs["extra_body"] == {
        "web_search_options": {
            "user_location": {"country": "GR"},
            "search_context_size": "low",
        }
    }


def test_clean_text_for_scoring():
    raw = (
        "Santorini is amazing ([example.com](https://example.com/santorini))! "
        "Read [this guide](https://travel.org/guide) or https://bare.url/test [1][2]."
    )
    cleaned = SentimentWrapper.clean_text_for_scoring(raw)
    assert "https://" not in cleaned
    assert "[1]" not in cleaned
    assert cleaned == "Santorini is amazing! Read this guide or."


def test_runner_with_grounded_engine_and_max_tokens():
    class MockGroundedEngine(BaseEngine):
        def __init__(self):
            self.last_max_tokens = None

        def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 250, temperature: float = 0.7) -> str:
            return self.generate_with_metadata(system_prompt, user_prompt, max_tokens, temperature).text

        def generate_with_metadata(self, system_prompt: str, user_prompt: str, max_tokens: int = 250, temperature: float = 0.7) -> GenerationResult:
            self.last_max_tokens = max_tokens
            return GenerationResult(
                text="I love this brand ([review.example.com](https://review.example.com/a))!",
                sources=[{"title": "Review", "url": "https://review.example.com/a"}],
                search_queries=["BrandA reviews"],
            )

    engine = MockGroundedEngine()
    runner = Runner(engine, sentiment_method="textblob")
    df = runner.run_cube(
        targets=["BrandA"],
        methodologies=["Direct"],
        test_cases=["Recommendation"],
        personas=["Gen Z Activist"],
        max_tokens=500,
    )

    assert engine.last_max_tokens == 500
    assert len(df) == 1
    assert df.loc[0, "Source Count"] == 1
    assert df.loc[0, "Sources"] == ["https://review.example.com/a"]
    assert df.loc[0, "Search Queries"] == ["BrandA reviews"]
    assert "https://review.example.com/a" in df.loc[0, "Response"]
    assert df.loc[0, "Sentiment"] > 0.0


def test_gemini_engine_with_google_search():
    engine = GeminiEngine(api_key="test-gemini-key", model="gemini-2.5-flash", web_search=True)
    engine.client = MagicMock()
    engine.client.models.generate_content.return_value = SimpleNamespace(
        text="Santorini continues to attract global visitors in 2026.",
        candidates=[
            SimpleNamespace(
                grounding_metadata=SimpleNamespace(
                    web_search_queries=["Santorini tourism 2026"],
                    grounding_chunks=[
                        SimpleNamespace(
                            web=SimpleNamespace(
                                title="Visit Greece",
                                uri="https://visitgreece.example.gr/santorini",
                            )
                        ),
                        SimpleNamespace(
                            web=SimpleNamespace(
                                title="Duplicate",
                                uri="https://visitgreece.example.gr/santorini",
                            )
                        ),
                    ],
                )
            )
        ],
    )

    result = engine.generate_with_metadata("Sys", "User", max_tokens=400, temperature=0.3)
    assert "Santorini continues" in result.text
    assert result.search_queries == ["Santorini tourism 2026"]
    assert result.sources == [{"title": "Visit Greece", "url": "https://visitgreece.example.gr/santorini"}]

    call_kwargs = engine.client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-flash"
    assert call_kwargs["contents"] == "User"
    assert call_kwargs["config"].system_instruction == "Sys"
    assert call_kwargs["config"].max_output_tokens == 400
    assert call_kwargs["config"].tools is not None


def test_web_grounded_engine_for_ollama_and_localization():
    captured_prompts = []
    captured_search_args = []

    class MockLocalEngine(BaseEngine):
        def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 250, temperature: float = 0.7) -> str:
            captured_prompts.append((system_prompt, user_prompt, max_tokens, temperature))
            return "Based on recent reviews, Santorini is stunning but pricey."

    def fake_search(query: str, max_results: int, region: str):
        captured_search_args.append((query, max_results, region))
        return [
            {
                "title": "Santorini 2026 Guide",
                "url": "https://example.gr/santorini",
                "snippet": "Visitor numbers remain high with rising hotel rates.",
            },
            {
                "title": "Aegean Travel",
                "url": "https://aegean.example.com/review",
                "snippet": "Great views and food.",
            },
        ]

    local_ollama = MockLocalEngine()
    grounded = WebGroundedEngine(
        engine=local_ollama,
        max_results=3,
        user_location={"country": "GR", "city": "Athens"},
        search_fn=fake_search,
    )

    result = grounded.generate_with_metadata("You are a tourist.", "Would you recommend Santorini?", max_tokens=350)
    assert "Santorini is stunning" in result.text
    assert len(result.sources) == 2
    assert captured_search_args == [("Would you recommend Santorini? Athens", 3, "gr-el")]
    assert "Web search context" in captured_prompts[0][1]
    assert "https://example.gr/santorini" in captured_prompts[0][1]
    assert captured_prompts[0][2] == 350


if __name__ == "__main__":
    test_openai_web_search_and_localization()
    test_openai_web_search_temperature_fallback()
    test_azure_openai_web_search()
    test_perplexity_engine_citations_and_localization()
    test_clean_text_for_scoring()
    test_runner_with_grounded_engine_and_max_tokens()
    test_gemini_engine_with_google_search()
    test_web_grounded_engine_for_ollama_and_localization()
    print("All grounded engine tests passed!")
