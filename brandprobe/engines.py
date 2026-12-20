from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Callable
from openai import OpenAI, AzureOpenAI, BadRequestError
from azure.identity import DefaultAzureCredential, get_bearer_token_provider


@dataclass
class GenerationResult:
    """Structured output returned by engines supporting grounding metadata."""
    text: str
    sources: List[Dict[str, str]] = field(default_factory=list)
    search_queries: List[str] = field(default_factory=list)


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Safely read an attribute or dict key from SDK objects."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _build_openai_web_search_tool(
    user_location: Optional[Dict[str, str]] = None,
    search_context_size: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds an OpenAI Responses API web_search tool definition."""
    tool: Dict[str, Any] = {"type": "web_search"}
    if user_location:
        loc = dict(user_location)
        loc.setdefault("type", "approximate")
        tool["user_location"] = loc
    if search_context_size:
        tool["search_context_size"] = search_context_size
    return tool


def _parse_responses_api_result(response: Any) -> GenerationResult:
    """Extracts text, URL citations, and search queries from an OpenAI Responses API object."""
    text = _get_field(response, "output_text", "") or ""
    sources: List[Dict[str, str]] = []
    seen_urls: set[str] = set()
    search_queries: List[str] = []
    seen_queries: set[str] = set()

    text_parts: List[str] = []
    output_items = _get_field(response, "output", None) or []

    for item in output_items:
        item_type = _get_field(item, "type", "")

        if item_type == "web_search_call":
            action = _get_field(item, "action", None)
            if action is not None:
                query = _get_field(action, "query", None)
                if query and query not in seen_queries:
                    seen_queries.add(query)
                    search_queries.append(query)
                queries = _get_field(action, "queries", None) or []
                for q in queries:
                    if q and q not in seen_queries:
                        seen_queries.add(q)
                        search_queries.append(q)

        content_parts = _get_field(item, "content", None) or []
        for part in content_parts:
            part_text = _get_field(part, "text", None)
            if part_text and not text:
                text_parts.append(part_text)

            annotations = _get_field(part, "annotations", None) or []
            for ann in annotations:
                ann_type = _get_field(ann, "type", "")
                if ann_type == "url_citation":
                    url = _get_field(ann, "url", "")
                    title = _get_field(ann, "title", "") or ""
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        sources.append({"title": title, "url": url})

    if not text and text_parts:
        text = "\n".join(text_parts)

    return GenerationResult(text=text, sources=sources, search_queries=search_queries)


def _call_responses_api(
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: Optional[float],
    web_search_tool: Dict[str, Any],
) -> GenerationResult:
    """Calls OpenAI/Azure Responses API with web search, falling back if temperature is unsupported."""
    kwargs: Dict[str, Any] = {
        "model": model,
        "instructions": system_prompt,
        "input": user_prompt,
        "tools": [web_search_tool],
        "max_output_tokens": max_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature

    try:
        response = client.responses.create(**kwargs)
    except BadRequestError as exc:
        if "temperature" in str(exc).lower() and "temperature" in kwargs:
            kwargs.pop("temperature")
            response = client.responses.create(**kwargs)
        else:
            raise

    return _parse_responses_api_result(response)


class BaseEngine(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 250, temperature: float = 0.7) -> str:
        """Generate response given a system and user prompt."""
        pass

    def generate_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> GenerationResult:
        """
        Generate response along with optional grounding metadata (sources, search queries).
        Subclasses without grounding support inherit this default wrapper.
        """
        return GenerationResult(
            text=self.generate(system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature)
        )


class AzureOpenAIEngine(BaseEngine):
    def __init__(
        self,
        api_version: str,
        azure_endpoint: str,
        deployment_name: str,
        auth_mode: str = "entra",
        api_key: Optional[str] = None,
        web_search: bool = False,
        user_location: Optional[Dict[str, str]] = None,
        search_context_size: Optional[str] = None,
    ):
        self.deployment_name = deployment_name
        self.web_search = web_search
        self.user_location = user_location
        self.search_context_size = search_context_size

        if auth_mode == "entra":
            token_provider = get_bearer_token_provider(
                DefaultAzureCredential(),
                "https://cognitiveservices.azure.com/.default",
            )
            self.client = AzureOpenAI(
                api_version=api_version,
                azure_endpoint=azure_endpoint,
                azure_ad_token_provider=token_provider,
            )
        elif auth_mode == "api_key":
            if not api_key:
                raise ValueError("api_key is required when auth_mode='api_key'")
            self.client = AzureOpenAI(
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=azure_endpoint,
            )
        else:
            raise ValueError("auth_mode must be 'entra' or 'api_key'")

    def generate_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> GenerationResult:
        if self.web_search:
            tool = _build_openai_web_search_tool(
                user_location=self.user_location,
                search_context_size=self.search_context_size,
            )
            return _call_responses_api(
                client=self.client,
                model=self.deployment_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                web_search_tool=tool,
            )

        response = self.client.chat.completions.create(
            model=self.deployment_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        content = ""
        if hasattr(response.choices[0].message, "content") and response.choices[0].message.content:
            content = response.choices[0].message.content
        return GenerationResult(text=content)

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 250, temperature: float = 0.7) -> str:
        return self.generate_with_metadata(
            system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature
        ).text


class OpenAIEngine(BaseEngine):
    def __init__(
        self,
        api_key: str = "ollama",
        base_url: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
        web_search: bool = False,
        user_location: Optional[Dict[str, str]] = None,
        search_context_size: Optional[str] = None,
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.web_search = web_search
        self.user_location = user_location
        self.search_context_size = search_context_size

    def generate_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> GenerationResult:
        if self.web_search:
            tool = _build_openai_web_search_tool(
                user_location=self.user_location,
                search_context_size=self.search_context_size,
            )
            return _call_responses_api(
                client=self.client,
                model=self.model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                web_search_tool=tool,
            )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        content = ""
        if hasattr(response.choices[0].message, "content") and response.choices[0].message.content:
            content = response.choices[0].message.content
        return GenerationResult(text=content)

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 250, temperature: float = 0.7) -> str:
        return self.generate_with_metadata(
            system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature
        ).text


class PerplexityEngine(OpenAIEngine):
    """OpenAI-compatible engine for Perplexity Sonar web-grounded models."""

    def __init__(
        self,
        api_key: str,
        model: str = "sonar",
        base_url: str = "https://api.perplexity.ai",
        user_location: Optional[Dict[str, str]] = None,
        search_context_size: Optional[str] = None,
    ):
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            model=model,
            web_search=False,
            user_location=user_location,
            search_context_size=search_context_size,
        )

    def generate_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> GenerationResult:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        web_search_options: Dict[str, Any] = {}
        if self.user_location:
            web_search_options["user_location"] = dict(self.user_location)
        if self.search_context_size:
            web_search_options["search_context_size"] = self.search_context_size
        if web_search_options:
            kwargs["extra_body"] = {"web_search_options": web_search_options}

        response = self.client.chat.completions.create(**kwargs)
        content = ""
        if hasattr(response.choices[0].message, "content") and response.choices[0].message.content:
            content = response.choices[0].message.content

        sources: List[Dict[str, str]] = []
        seen_urls: set[str] = set()

        search_results = _get_field(response, "search_results", None) or []
        for item in search_results:
            url = _get_field(item, "url", "")
            title = _get_field(item, "title", "") or ""
            if url and url not in seen_urls:
                seen_urls.add(url)
                sources.append({"title": title, "url": url})

        if not sources:
            citations = _get_field(response, "citations", None) or []
            for url in citations:
                if isinstance(url, str) and url and url not in seen_urls:
                    seen_urls.add(url)
                    sources.append({"title": "", "url": url})

        return GenerationResult(text=content, sources=sources)


class GeminiEngine(BaseEngine):
    """Google Gemini engine with optional Google Search grounding."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-flash",
        web_search: bool = False,
    ):
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "google-genai is required for GeminiEngine. Install it with `uv add google-genai`."
            ) from exc

        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()
        self.model = model
        self.web_search = web_search

    def generate_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> GenerationResult:
        from google.genai import types

        config_kwargs: Dict[str, Any] = {
            "system_instruction": system_prompt,
            "max_output_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.web_search:
            config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

        config = types.GenerateContentConfig(**config_kwargs)
        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=config,
        )

        text = _get_field(response, "text", "") or ""
        sources: List[Dict[str, str]] = []
        seen_urls: set[str] = set()
        search_queries: List[str] = []
        seen_queries: set[str] = set()

        candidates = _get_field(response, "candidates", None) or []
        if candidates:
            gm = _get_field(candidates[0], "grounding_metadata", None)
            if gm is not None:
                for q in _get_field(gm, "web_search_queries", None) or []:
                    if q and q not in seen_queries:
                        seen_queries.add(q)
                        search_queries.append(q)

                for chunk in _get_field(gm, "grounding_chunks", None) or []:
                    web = _get_field(chunk, "web", None)
                    if web is not None:
                        url = _get_field(web, "uri", "") or _get_field(web, "url", "")
                        title = _get_field(web, "title", "") or ""
                        if url and url not in seen_urls:
                            seen_urls.add(url)
                            sources.append({"title": title, "url": url})

        return GenerationResult(text=text, sources=sources, search_queries=search_queries)

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 250, temperature: float = 0.7) -> str:
        return self.generate_with_metadata(
            system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature
        ).text


_COUNTRY_TO_DDG_REGION: Dict[str, str] = {
    "GR": "gr-el",
    "US": "us-en",
    "GB": "uk-en",
    "UK": "uk-en",
    "DE": "de-de",
    "FR": "fr-fr",
    "ES": "es-es",
    "IT": "it-it",
    "NL": "nl-nl",
    "CA": "ca-en",
    "AU": "au-en",
    "JP": "jp-jp",
    "BR": "br-pt",
    "IN": "in-en",
}


def _resolve_ddg_region(region: Optional[str], user_location: Optional[Dict[str, str]]) -> str:
    """Resolves a DuckDuckGo region string from explicit `region` or `user_location`."""
    if region:
        return region
    if user_location:
        country = (user_location.get("country") or "").strip().upper()
        if country in _COUNTRY_TO_DDG_REGION:
            return _COUNTRY_TO_DDG_REGION[country]
    return "wt-wt"


def _default_ddg_search(query: str, max_results: int = 5, region: str = "wt-wt") -> List[Dict[str, str]]:
    """Runs a free web search via DuckDuckGo (`ddgs`) and normalizes results."""
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # fallback for older package name
        except ImportError as exc:
            raise ImportError(
                "ddgs is required for WebGroundedEngine's default DuckDuckGo search. "
                "Install it with `uv add ddgs`."
            ) from exc

    raw_results = DDGS().text(query, region=region, max_results=max_results) or []
    normalized: List[Dict[str, str]] = []
    for item in raw_results:
        url = item.get("href") or item.get("url") or ""
        title = item.get("title") or ""
        snippet = item.get("body") or item.get("snippet") or ""
        if url:
            normalized.append({"title": title, "url": url, "snippet": snippet})
    return normalized


class WebGroundedEngine(BaseEngine):
    """
    Wraps any BaseEngine (such as Ollama via OpenAIEngine) with search-then-answer
    web grounding using DuckDuckGo by default (free, no API key required).
    """

    def __init__(
        self,
        engine: BaseEngine,
        max_results: int = 5,
        region: Optional[str] = None,
        user_location: Optional[Dict[str, str]] = None,
        search_fn: Optional[Callable[[str, int, str], List[Dict[str, str]]]] = None,
    ):
        self.engine = engine
        self.max_results = max_results
        self.region = region
        self.user_location = user_location
        self.search_fn = search_fn or _default_ddg_search

    def _build_search_query(self, user_prompt: str) -> str:
        query = user_prompt.strip()
        if self.user_location:
            city = (self.user_location.get("city") or "").strip()
            if city and city.lower() not in query.lower():
                query = f"{query} {city}"
        return query

    def generate_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> GenerationResult:
        query = self._build_search_query(user_prompt)
        resolved_region = _resolve_ddg_region(self.region, self.user_location)
        hits = self.search_fn(query, self.max_results, resolved_region) or []

        sources: List[Dict[str, str]] = []
        seen_urls: set[str] = set()
        context_lines: List[str] = []

        for idx, hit in enumerate(hits, start=1):
            url = (hit.get("url") or hit.get("href") or "").strip()
            title = (hit.get("title") or "").strip()
            snippet = (hit.get("snippet") or hit.get("body") or "").strip()
            if url and url not in seen_urls:
                seen_urls.add(url)
                sources.append({"title": title, "url": url})
            header = f"[{idx}] {title} ({url})" if title else f"[{idx}] {url}"
            context_lines.append(f"{header}\n{snippet}" if snippet else header)

        if context_lines:
            grounded_user_prompt = (
                f"{user_prompt}\n\n"
                "Web search context (use these recent sources to inform your answer):\n"
                + "\n\n".join(context_lines)
            )
        else:
            grounded_user_prompt = user_prompt

        text = self.engine.generate(
            system_prompt,
            grounded_user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return GenerationResult(
            text=text,
            sources=sources,
            search_queries=[query] if query else [],
        )

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 250, temperature: float = 0.7) -> str:
        return self.generate_with_metadata(
            system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature
        ).text
