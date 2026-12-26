from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import logging
import time
import warnings
from typing import Optional, Dict, Any, List, Callable
from openai import OpenAI, AzureOpenAI, BadRequestError
from azure.identity import DefaultAzureCredential, get_bearer_token_provider


logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Structured output returned by engines supporting grounding metadata."""
    text: str
    sources: List[Dict[str, str]] = field(default_factory=list)
    search_queries: List[str] = field(default_factory=list)
    finish_reason: Optional[str] = None


_TRUNCATED_FINISH_REASONS: set[str] = {
    "length",
    "max_tokens",
    "max_output_tokens",
    "incomplete",
}


def _normalize_finish_reason(raw: Any) -> Optional[str]:
    """Normalizes SDK enum or string finish/stop reasons into a clean string."""
    if raw is None:
        return None
    if hasattr(raw, "value") and isinstance(getattr(raw, "value"), str):
        text = raw.value
    elif hasattr(raw, "name") and isinstance(getattr(raw, "name"), str):
        text = raw.name
    else:
        text = str(raw)
    text = text.strip()
    if text.startswith("FinishReason."):
        text = text.split(".", 1)[1]
    return text or None


def is_truncated_finish_reason(finish_reason: Optional[str]) -> bool:
    """Returns True when ``finish_reason`` indicates output hit the token limit."""
    norm = _normalize_finish_reason(finish_reason)
    if not norm:
        return False
    return norm.lower() in _TRUNCATED_FINISH_REASONS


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

    incomplete = _get_field(response, "incomplete_details", None)
    raw_reason = _get_field(incomplete, "reason", None) if incomplete is not None else None
    if not raw_reason:
        raw_reason = _get_field(response, "status", None)

    return GenerationResult(
        text=text,
        sources=sources,
        search_queries=search_queries,
        finish_reason=_normalize_finish_reason(raw_reason),
    )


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


_UNSUPPORTED_PARAM_MARKERS: tuple[str, ...] = (
    "unsupported parameter",
    "is not supported",
    "not supported",
    "unrecognized",
    "unknown parameter",
    "unknown field",
    "unexpected",
    "extra inputs are not permitted",
    "not permitted",
    "additional properties are not allowed",
)

_INVALID_VALUE_MARKERS: tuple[str, ...] = (
    "invalid value",
    "too large",
    "too small",
    "must be less",
    "must be greater",
    "at least",
    "at most",
    "exceeds",
    "less than or equal",
    "greater than or equal",
    "out of range",
)


def _is_unsupported_max_completion_tokens_error(msg_lower: str) -> bool:
    """
    Returns True only when a BadRequestError indicates ``max_completion_tokens``
    itself is unsupported or unrecognized—not when its value is invalid (e.g. too large).
    """
    if "max_completion_tokens" not in msg_lower:
        return False
    import re

    clauses = [c for c in re.split(r"[;\n]+", msg_lower) if "max_completion_tokens" in c]
    target_text = " ".join(clauses) if clauses else msg_lower
    if any(marker in target_text for marker in _INVALID_VALUE_MARKERS):
        return False
    return any(marker in target_text for marker in _UNSUPPORTED_PARAM_MARKERS)


def _is_reasoning_effort_active(reasoning_effort: Optional[str]) -> bool:
    """
    Returns True when ``reasoning_effort`` is set to an active reasoning level
    (anything other than ``None`` or ``"none"``). OpenAI reasoning models reject
    custom ``temperature`` values when reasoning is active, so ``temperature`` is
    omitted automatically in that case.
    """
    if reasoning_effort is None:
        return False
    return reasoning_effort.strip().lower() != "none"


def _create_chat_completion_with_retries(
    client: Any,
    kwargs: Dict[str, Any],
    engine_name: str,
    model_name: str,
    allow_max_tokens_fallback: bool = False,
) -> Any:
    """
    Calls ``client.chat.completions.create(**kwargs)`` with bounded one-shot
    parameter adjustments for reasoning and legacy deployments:
    - Optionally swaps ``max_completion_tokens`` -> ``max_tokens`` at most once
      when ``max_completion_tokens`` is reported as unsupported/unrecognized.
    - Drops ``temperature`` at most once (logging a warning) when rejected.
    Any other ``BadRequestError`` is re-raised unchanged.
    """
    call_kwargs = dict(kwargs)
    swapped_token_param = False
    dropped_temperature = False

    while True:
        try:
            return client.chat.completions.create(**call_kwargs)
        except BadRequestError as exc:
            msg_lower = str(exc).lower()
            adjusted = False

            if (
                allow_max_tokens_fallback
                and not swapped_token_param
                and "max_completion_tokens" in call_kwargs
                and _is_unsupported_max_completion_tokens_error(msg_lower)
            ):
                call_kwargs["max_tokens"] = call_kwargs.pop("max_completion_tokens")
                swapped_token_param = True
                adjusted = True

            if (
                not dropped_temperature
                and "temperature" in call_kwargs
                and "temperature" in msg_lower
            ):
                dropped_temp = call_kwargs.pop("temperature")
                dropped_temperature = True
                adjusted = True
                logger.warning(
                    "%s dropped unsupported temperature=%r for model %r after BadRequestError: %s",
                    engine_name,
                    dropped_temp,
                    model_name,
                    exc,
                )

            if not adjusted:
                raise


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
        reasoning_effort: Optional[str] = None,
    ):
        self.deployment_name = deployment_name
        self.web_search = web_search
        self.user_location = user_location
        self.search_context_size = search_context_size
        self.reasoning_effort = reasoning_effort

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

        kwargs: Dict[str, Any] = {
            "model": self.deployment_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_completion_tokens": max_tokens,
        }
        if not _is_reasoning_effort_active(self.reasoning_effort):
            kwargs["temperature"] = temperature
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort

        response = _create_chat_completion_with_retries(
            client=self.client,
            kwargs=kwargs,
            engine_name="AzureOpenAIEngine",
            model_name=self.deployment_name,
            allow_max_tokens_fallback=True,
        )
        content = ""
        choices = _get_field(response, "choices", None) or []
        finish_reason = None
        if choices:
            msg = _get_field(choices[0], "message", None)
            if msg is not None and getattr(msg, "content", None):
                content = msg.content
            finish_reason = _normalize_finish_reason(_get_field(choices[0], "finish_reason", None))
        return GenerationResult(text=content, finish_reason=finish_reason)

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
        reasoning_effort: Optional[str] = None,
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.base_url = base_url
        self.model = model
        self.web_search = web_search
        self.user_location = user_location
        self.search_context_size = search_context_size
        self.reasoning_effort = reasoning_effort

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

        token_key = "max_completion_tokens" if self.base_url is None else "max_tokens"
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            token_key: max_tokens,
        }
        if not _is_reasoning_effort_active(self.reasoning_effort):
            kwargs["temperature"] = temperature
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort

        response = _create_chat_completion_with_retries(
            client=self.client,
            kwargs=kwargs,
            engine_name="OpenAIEngine",
            model_name=self.model,
            allow_max_tokens_fallback=False,
        )
        content = ""
        choices = _get_field(response, "choices", None) or []
        finish_reason = None
        if choices:
            msg = _get_field(choices[0], "message", None)
            if msg is not None and getattr(msg, "content", None):
                content = msg.content
            finish_reason = _normalize_finish_reason(_get_field(choices[0], "finish_reason", None))
        return GenerationResult(text=content, finish_reason=finish_reason)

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
        choices = _get_field(response, "choices", None) or []
        finish_reason = None
        if choices:
            msg = _get_field(choices[0], "message", None)
            if msg is not None and getattr(msg, "content", None):
                content = msg.content
            finish_reason = _normalize_finish_reason(_get_field(choices[0], "finish_reason", None))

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

        return GenerationResult(text=content, sources=sources, finish_reason=finish_reason)


_REDIRECT_CACHE: Dict[str, str] = {}


def extract_source_domain(url: str, title: str = "") -> str:
    """
    Extracts a clean publisher domain (without leading ``www.``) from a source URL.
    When ``url`` is an unresolved Google grounding proxy link
    (``vertexaisearch.cloud.google.com/grounding-api-redirect/...``), falls back to
    ``title`` (which Gemini populates with the publisher domain, e.g. ``reuters.com``).
    """
    from urllib.parse import urlparse

    if url and "grounding-api-redirect" not in url:
        host = urlparse(url).netloc.strip().lower()
        if host.startswith("www."):
            host = host[4:]
        if host:
            return host

    cleaned_title = (title or "").strip()
    if cleaned_title:
        if "://" in cleaned_title:
            title_host = urlparse(cleaned_title).netloc.strip().lower()
        else:
            title_host = cleaned_title.split("/")[0].strip().lower()
        if title_host.startswith("www."):
            title_host = title_host[4:]
        if title_host:
            return title_host

    if url:
        host = urlparse(url).netloc.strip().lower()
        return host[4:] if host.startswith("www.") else host
    return ""


def _extract_html_redirect(body: str) -> Optional[str]:
    """Extracts a fallback redirect URL from a 302 HTML anchor or meta-refresh body."""
    import html
    import re

    if not body:
        return None
    anchor = re.search(r'<a\s+[^>]*href=["\']([^"\']+)["\']', body, flags=re.IGNORECASE)
    if anchor:
        return html.unescape(anchor.group(1).strip())
    meta = re.search(
        r'http-equiv=["\']refresh["\'][^>]*content=["\'][^"\']*url=([^"\';>\s]+)',
        body,
        flags=re.IGNORECASE,
    )
    if meta:
        return html.unescape(meta.group(1).strip())
    return None


def _resolve_grounding_url_urllib(url: str, timeout: float = 5.0) -> tuple[str, Optional[str]]:
    """
    Standard-library fallback using ``urllib.request`` without following redirects
    to destination publisher servers. Used automatically when ``httpx`` is not
    installed in an external environment or on transient ``httpx`` connection drops.
    """
    import urllib.error
    import urllib.request
    from urllib.parse import urljoin

    class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
        def http_error_301(self, req, fp, code, msg, headers):  # type: ignore[override]
            return fp

        http_error_302 = http_error_301
        http_error_303 = http_error_301
        http_error_307 = http_error_301
        http_error_308 = http_error_301

    opener = urllib.request.build_opener(_NoRedirectHandler)
    current = url
    last_error: Optional[str] = None

    for _ in range(3):
        if "grounding-api-redirect" not in current:
            break
        req = urllib.request.Request(
            current,
            headers={"User-Agent": "Mozilla/5.0 (compatible; BrandProbe/1.0)"},
            method="GET",
        )
        try:
            with opener.open(req, timeout=timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                location = resp.headers.get("Location") or resp.headers.get("location")
                if not location:
                    body_bytes = resp.read(2048)
                    location = _extract_html_redirect(body_bytes.decode("utf-8", errors="ignore"))
                if not location:
                    last_error = f"HTTP {status} without Location header"
                    break
                current = urljoin(current, location)
        except urllib.error.HTTPError as exc:
            location = exc.headers.get("Location") or exc.headers.get("location") if exc.headers else None
            if location:
                current = urljoin(current, location)
                continue
            last_error = f"HTTP {exc.code}"
            break
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            break

    return current, last_error


def resolve_grounding_url(
    url: str,
    timeout: float = 5.0,
    client: Optional[Any] = None,
) -> str:
    """
    Resolves Google Search grounding proxy URLs
    (``vertexaisearch.cloud.google.com/grounding-api-redirect/...``) by sending a
    non-following ``GET`` request (``follow_redirects=False``) and reading the
    ``Location`` header, without connecting to or downloading the destination page.
    Uses ``httpx`` when available and automatically falls back to Python's standard
    library ``urllib.request``. Emits a ``RuntimeWarning`` and returns the original
    URL if resolution fails.
    """
    if not url or "grounding-api-redirect" not in url:
        return url

    cached = _REDIRECT_CACHE.get(url)
    if cached is not None:
        return cached

    from urllib.parse import urljoin

    resolved = url
    last_error: Optional[str] = None
    need_urllib_fallback = False

    try:
        import httpx

        def _resolve_hops(http_client: Any) -> tuple[str, Optional[str]]:
            current = url
            err: Optional[str] = None
            for _ in range(3):
                if "grounding-api-redirect" not in current:
                    break
                resp = http_client.get(current)
                location = resp.headers.get("location")
                if not location:
                    location = _extract_html_redirect(getattr(resp, "text", "") or "")
                if not location:
                    err = f"HTTP {resp.status_code} without Location header"
                    break
                current = urljoin(current, location)
            return current, err

        if client is not None:
            resolved, last_error = _resolve_hops(client)
        else:
            with httpx.Client(follow_redirects=False, timeout=timeout) as http_client:
                resolved, last_error = _resolve_hops(http_client)
    except ImportError:
        need_urllib_fallback = True
    except Exception as exc:
        last_error = f"{type(exc).__name__}: {exc}"
        # Only try urllib fallback on real network runs (not when a mock client was injected)
        if client is None:
            need_urllib_fallback = True

    if need_urllib_fallback and "grounding-api-redirect" in resolved:
        resolved, urllib_err = _resolve_grounding_url_urllib(url, timeout=timeout)
        if urllib_err:
            last_error = urllib_err

    if resolved and "grounding-api-redirect" not in resolved:
        _REDIRECT_CACHE[url] = resolved
        return resolved

    if last_error:
        warnings.warn(
            f"Could not resolve Gemini grounding redirect URL ({last_error}): {url}",
            RuntimeWarning,
            stacklevel=2,
        )
    return url


def _resolve_redirect_url(
    url: str,
    timeout: float = 5.0,
    client: Optional[Any] = None,
) -> str:
    """Internal alias for ``resolve_grounding_url``."""
    return resolve_grounding_url(url, timeout=timeout, client=client)


class GeminiEngine(BaseEngine):
    """Google Gemini engine with optional Google Search grounding."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-flash",
        web_search: bool = False,
        resolve_redirects: bool = True,
        redirect_timeout: float = 5.0,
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
        self.resolve_redirects = resolve_redirects
        self.redirect_timeout = redirect_timeout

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
        finish_reason: Optional[str] = None
        if candidates:
            finish_reason = _normalize_finish_reason(_get_field(candidates[0], "finish_reason", None))
            gm = _get_field(candidates[0], "grounding_metadata", None)
            if gm is not None:
                for q in _get_field(gm, "web_search_queries", None) or []:
                    if q and q not in seen_queries:
                        seen_queries.add(q)
                        search_queries.append(q)

                http_client: Any = None
                try:
                    for chunk in _get_field(gm, "grounding_chunks", None) or []:
                        web = _get_field(chunk, "web", None)
                        if web is not None:
                            url = _get_field(web, "uri", "") or _get_field(web, "url", "")
                            title = _get_field(web, "title", "") or ""
                            if url and self.resolve_redirects and "grounding-api-redirect" in url:
                                if http_client is None:
                                    try:
                                        import httpx

                                        http_client = httpx.Client(
                                            follow_redirects=False,
                                            timeout=self.redirect_timeout,
                                        )
                                    except ImportError:
                                        http_client = None
                                url = _resolve_redirect_url(
                                    url,
                                    timeout=self.redirect_timeout,
                                    client=http_client,
                                )
                            if url and url not in seen_urls:
                                seen_urls.add(url)
                                sources.append({"title": title, "url": url})
                finally:
                    if http_client is not None:
                        http_client.close()

        return GenerationResult(
            text=text,
            sources=sources,
            search_queries=search_queries,
            finish_reason=finish_reason,
        )

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 250, temperature: float = 0.7) -> str:
        return self.generate_with_metadata(
            system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature
        ).text


class AnthropicEngine(BaseEngine):
    """Anthropic Claude engine with optional native web search grounding."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-5",
        web_search: bool = False,
        user_location: Optional[Dict[str, str]] = None,
        max_uses: Optional[int] = None,
    ):
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic is required for AnthropicEngine. Install it with `uv add anthropic`."
            ) from exc

        self.client = Anthropic(api_key=api_key) if api_key else Anthropic()
        self.model = model
        self.web_search = web_search
        self.user_location = user_location
        self.max_uses = max_uses

    def _build_web_search_tool(self) -> Dict[str, Any]:
        tool: Dict[str, Any] = {
            "type": "web_search_20250305",
            "name": "web_search",
        }
        if self.max_uses is not None:
            tool["max_uses"] = self.max_uses
        if self.user_location:
            loc = dict(self.user_location)
            loc.setdefault("type", "approximate")
            tool["user_location"] = loc
        return tool

    def generate_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> GenerationResult:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if self.web_search:
            kwargs["tools"] = [self._build_web_search_tool()]

        response = self.client.messages.create(**kwargs)

        text_parts: List[str] = []
        sources: List[Dict[str, str]] = []
        seen_urls: set[str] = set()
        fallback_sources: List[Dict[str, str]] = []
        seen_fallback_urls: set[str] = set()
        search_queries: List[str] = []
        seen_queries: set[str] = set()

        for block in _get_field(response, "content", None) or []:
            block_type = _get_field(block, "type", "")

            if block_type == "text":
                block_text = _get_field(block, "text", "")
                if block_text:
                    text_parts.append(block_text)
                for citation in _get_field(block, "citations", None) or []:
                    url = _get_field(citation, "url", "")
                    title = _get_field(citation, "title", "") or ""
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        sources.append({"title": title, "url": url})

            elif block_type == "server_tool_use" and _get_field(block, "name", "") == "web_search":
                tool_input = _get_field(block, "input", None)
                if tool_input is not None:
                    query = _get_field(tool_input, "query", "")
                    if query and query not in seen_queries:
                        seen_queries.add(query)
                        search_queries.append(query)

            elif block_type == "web_search_tool_result":
                for result_item in _get_field(block, "content", None) or []:
                    url = _get_field(result_item, "url", "")
                    title = _get_field(result_item, "title", "") or ""
                    if url and url not in seen_fallback_urls:
                        seen_fallback_urls.add(url)
                        fallback_sources.append({"title": title, "url": url})

        final_sources = sources if sources else fallback_sources
        finish_reason = _normalize_finish_reason(_get_field(response, "stop_reason", None))
        return GenerationResult(
            text="".join(text_parts),
            sources=final_sources,
            search_queries=search_queries,
            finish_reason=finish_reason,
        )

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

_COUNTRY_NAMES: Dict[str, str] = {
    "GR": "Greece",
    "DE": "Germany",
    "FR": "France",
    "ES": "Spain",
    "IT": "Italy",
    "NL": "Netherlands",
    "JP": "Japan",
    "BR": "Brazil",
}

_CONVERSATIONAL_STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "briefly", "by", "colleagues",
    "come", "do", "does", "explain", "feel", "first", "for", "friends", "from",
    "have", "hear", "how", "i", "if", "in", "into", "involved", "is", "it",
    "its", "me", "mind", "my", "not", "of", "on", "or", "our", "please", "see",
    "short", "tell", "that", "the", "their", "them", "they", "think", "this",
    "three", "to", "us", "view", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your", "adjectives",
    "affect",
}


def _has_non_latin_script(text: str) -> bool:
    """Returns True if text contains non-ASCII alphabetic characters (e.g. Greek, Cyrillic, CJK)."""
    return any(ord(ch) > 127 and ch.isalpha() for ch in text)


def _distill_search_query(user_prompt: str) -> str:
    """
    Converts a conversational BrandProbe test-case question into a concise keyword
    search query suitable for web search engines.
    """
    import re

    # Split into sentences first so sentence-initial words like "Why" or "Explain"
    # are not mistaken for capitalized brand names.
    sentences = [s.strip() for s in re.split(r"[.!?]+", user_prompt) if s.strip()]
    kept: List[str] = []
    for sent in sentences:
        tokens = re.findall(r"[\w'-]+", sent, flags=re.UNICODE)
        for idx, tok in enumerate(tokens):
            low = tok.lower().strip("'-")
            if not low:
                continue
            is_mid_proper = idx > 0 and tok[0].isupper()
            if is_mid_proper or low not in _CONVERSATIONAL_STOPWORDS:
                kept.append(tok)

    if not kept:
        return user_prompt.strip()
    if len(kept) <= 2 and not _has_non_latin_script(user_prompt):
        kept.append("reviews")
    return " ".join(kept[:10])


def _unwrap_search_url(url: str) -> str:
    """Unwraps Yahoo redirect URLs (`/RU=<encoded_url>/RK=...`) when present."""
    if "/RU=" in url:
        from urllib.parse import unquote_plus

        tail = url.split("/RU=", 1)[1]
        return unquote_plus(tail.split("/RK=", 1)[0].split("/RS=", 1)[0])
    return url


def _resolve_ddg_region(
    region: Optional[str],
    user_location: Optional[Dict[str, str]],
    query: str = "",
) -> str:
    """
    Resolves a valid `ddgs` v9 `<country>-<lang>` region string.
    Avoids legacy `'wt-wt'` (invalid in `ddgs` v9) and avoids forcing non-English
    language filters when the search query itself is written in English.
    """
    if region:
        return "us-en" if region.lower() == "wt-wt" else region
    if user_location:
        country = (user_location.get("country") or "").strip().upper()
        mapped = _COUNTRY_TO_DDG_REGION.get(country)
        if mapped:
            _c, lang = mapped.split("-", 1)
            # Only apply non-English language filter when the query uses non-Latin script
            if lang == "en" or _has_non_latin_script(query):
                return mapped
    return "us-en"


def _default_ddg_search(
    query: str,
    max_results: int = 5,
    region: str = "us-en",
    timeout: int = 15,
    backend: str = "duckduckgo",
    max_retries: int = 2,
) -> List[Dict[str, str]]:
    """Runs a free web search via DuckDuckGo (`ddgs`) with retries and timeout fallback."""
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

    if region.lower() == "wt-wt":
        region = "us-en"

    backends_to_try = [backend, "yahoo"] if backend == "duckduckgo" else [backend, "duckduckgo"]
    last_err: Optional[Exception] = None
    raw_results: List[Dict[str, Any]] = []

    ddgs = DDGS(timeout=timeout)
    for current_backend in backends_to_try:
        try:
            try:
                raw_results = (
                    ddgs.text(query, region=region, max_results=max_results, backend=current_backend)
                    or []
                )
            except TypeError:
                raw_results = ddgs.text(query, region=region, max_results=max_results) or []
            if raw_results:
                last_err = None
                break
        except Exception as exc:
            last_err = exc

    # Fallback to DuckDuckGo's JSON news/articles endpoint when HTML text scrapers
    # are rate-limited (e.g. html.duckduckgo.com HTTP 202) or return empty results.
    if not raw_results and hasattr(ddgs, "news"):
        for attempt in range(max_retries):
            try:
                raw_results = ddgs.news(query, region=region, max_results=max_results) or []
                if raw_results:
                    last_err = None
                    break
            except Exception as exc:
                last_err = exc
                if attempt + 1 < max_retries:
                    time.sleep(1.0 * (attempt + 1))

    if last_err is not None and not raw_results:
        warnings.warn(
            f"WebGroundedEngine search failed for query {query!r}: {last_err}. "
            "Falling back to ungrounded generation for this prompt.",
            RuntimeWarning,
            stacklevel=2,
        )
        return []

    normalized: List[Dict[str, str]] = []
    for item in raw_results:
        url = _unwrap_search_url(item.get("href") or item.get("url") or "")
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
        timeout: int = 15,
        backend: str = "duckduckgo",
        cache_searches: bool = True,
        distill_query: bool = True,
    ):
        self.engine = engine
        self.max_results = max_results
        self.region = region
        self.user_location = user_location
        self.timeout = timeout
        self.backend = backend
        self.cache_searches = cache_searches
        self.distill_query = distill_query
        self._search_cache: Dict[tuple[str, int, str], List[Dict[str, str]]] = {}
        self.search_fn = search_fn or (
            lambda q, n, r: _default_ddg_search(
                q, max_results=n, region=r, timeout=self.timeout, backend=self.backend
            )
        )

    def _build_search_query(self, user_prompt: str) -> str:
        query = _distill_search_query(user_prompt) if self.distill_query else user_prompt.strip()
        if self.user_location:
            country_code = (self.user_location.get("country") or "").strip().upper()
            city = (self.user_location.get("city") or "").strip()
            if city and city.lower() not in query.lower():
                query = f"{query} {city}"
            elif (
                not self.region
                and country_code in _COUNTRY_NAMES
                and not _has_non_latin_script(query)
                and _COUNTRY_NAMES[country_code].lower() not in query.lower()
            ):
                query = f"{query} {_COUNTRY_NAMES[country_code]}"
        return query

    def generate_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 250,
        temperature: float = 0.7,
    ) -> GenerationResult:
        query = self._build_search_query(user_prompt)
        resolved_region = _resolve_ddg_region(self.region, self.user_location, query=query)
        cache_key = (query, self.max_results, resolved_region)

        if self.cache_searches and cache_key in self._search_cache:
            hits = self._search_cache[cache_key]
        else:
            hits = self.search_fn(query, self.max_results, resolved_region) or []
            if self.cache_searches and hits:
                self._search_cache[cache_key] = hits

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

        inner_result = self.engine.generate_with_metadata(
            system_prompt,
            grounded_user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return GenerationResult(
            text=inner_result.text,
            sources=sources,
            search_queries=[query] if query else [],
            finish_reason=inner_result.finish_reason,
        )

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 250, temperature: float = 0.7) -> str:
        return self.generate_with_metadata(
            system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature
        ).text
