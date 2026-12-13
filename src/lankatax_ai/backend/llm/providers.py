from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel

from lankatax_ai.backend.config import settings
from lankatax_ai.backend.types import LlmProvider

DEFAULT_MODELS: dict[LlmProvider, str] = {
    LlmProvider.gemini: "gemini-2.5-flash",
    LlmProvider.groq: "llama-3.3-70b-versatile",
    LlmProvider.deepseek: "deepseek-chat",
    LlmProvider.openai: "gpt-4o-mini",
}

DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# Values that ship in .env.example: a configuration still holding one of these was
# never completed, and every call would fail at request time instead of at boot.
PLACEHOLDER_KEYS = frozenset(
    {
        "your_openai_token_here",
        "your_google_token_here",
        "your_groq_token_here",
        "your_deepseek_token_here",
        "replace_me",
    }
)


class ProviderConfigurationError(RuntimeError):
    """A configured provider cannot be used: missing, empty or placeholder key."""


def _api_key(provider: LlmProvider) -> tuple[str | None, str]:
    """The configured key for a provider and the setting that holds it."""
    if provider is LlmProvider.openai:
        return settings.openai_api_key.get_secret_value(), "OPENAI_API_KEY"
    if provider is LlmProvider.gemini:
        return settings.google_api_key.get_secret_value(), "GOOGLE_API_KEY"
    if provider is LlmProvider.groq:
        return settings.groq_api_key.get_secret_value(), "GROQ_API_KEY"
    if provider is LlmProvider.deepseek:
        key = settings.deepseek_api_key
        return (key.get_secret_value() if key is not None else None), "DEEPSEEK_API_KEY"
    raise ProviderConfigurationError(f"Unsupported provider: {provider}")


def validate_provider(provider: LlmProvider) -> None:
    """Fail at startup when a provider's credentials cannot work.

    A dead or invalid key used to surface as a request-time error mid-answer (or,
    for the reranker, as a silent downgrade). Checking here turns
    misconfiguration into a boot failure.
    """
    key, setting = _api_key(provider)
    if key is None or not key.strip():
        raise ProviderConfigurationError(f"{setting} is empty; set it or choose another provider")
    if key.strip().lower() in PLACEHOLDER_KEYS:
        raise ProviderConfigurationError(f"{setting} still holds the example value; set a real key")


def validate_providers() -> None:
    """Validate the embedding provider and the configured answer provider."""
    validate_provider(LlmProvider.openai)  # embeddings are always OpenAI
    validate_provider(settings.ask_llm_provider)


def build_llm(
    provider: LlmProvider,
    *,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """Build a chat model for one provider.

    SDKs are imported lazily so a missing optional dependency only affects the
    provider that needs it. Raises ``ValueError`` for an unsupported provider.
    """
    if provider is LlmProvider.gemini:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model or DEFAULT_MODELS[LlmProvider.gemini],
            google_api_key=settings.google_api_key.get_secret_value(),
            max_output_tokens=max_tokens,
            temperature=temperature,
        )

    if provider is LlmProvider.groq:
        from langchain_groq import ChatGroq

        extra: dict[str, Any] = {} if temperature is None else {"temperature": temperature}
        return ChatGroq(
            model=model or DEFAULT_MODELS[LlmProvider.groq],
            api_key=settings.groq_api_key,
            max_tokens=max_tokens,
            **extra,
        )

    if provider is LlmProvider.deepseek:
        from langchain_openai import ChatOpenAI

        if settings.deepseek_api_key is None:
            raise ValueError("DEEPSEEK_API_KEY is not set")
        return ChatOpenAI(  # type: ignore[call-arg]  # max_tokens is a pydantic alias
            model=model or DEFAULT_MODELS[LlmProvider.deepseek],
            api_key=settings.deepseek_api_key,
            base_url=DEEPSEEK_BASE_URL,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    if provider is LlmProvider.openai:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(  # type: ignore[call-arg]  # max_tokens is a pydantic alias
            model=model or DEFAULT_MODELS[LlmProvider.openai],
            api_key=settings.openai_api_key,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {provider!r}")
