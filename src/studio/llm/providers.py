"""The provider registry. A provider is a row of data: adding one that speaks an existing
protocol means adding an entry here and nothing else. The registry holds endpoints and
capabilities, never model names: availability changes, so models are discovered per key.

Base URLs are fixed here (Ollama's comes from the operator's settings). A tenant never
supplies a URL, which closes off server-side request forgery through this feature.
"""

from dataclasses import dataclass

import httpx

from studio.llm.adapters.anthropic import AnthropicClient
from studio.llm.adapters.openai_compat import OpenAICompatClient
from studio.llm.base import Credential, LLMClient


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    adapter: str  # "anthropic" | "openai_compat"
    base_url: str
    needs_key: bool = True
    supports_json_schema: bool = True
    models_path: str = "/models"
    #: fixed headers some providers ask for; never secret
    headers: tuple[tuple[str, str], ...] = ()
    note: str = ""


PROVIDERS: dict[str, Provider] = {
    p.id: p
    for p in (
        Provider(
            "anthropic",
            "Anthropic Claude",
            "anthropic",
            "https://api.anthropic.com",
            note="Structured output through a forced tool call.",
        ),
        Provider(
            "gemini",
            "Google Gemini",
            "openai_compat",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            note="Uses Gemini's OpenAI-compatible endpoint. A free tier exists.",
        ),
        Provider("grok", "xAI Grok", "openai_compat", "https://api.x.ai/v1"),
        Provider(
            "openai",
            "OpenAI",
            "openai_compat",
            "https://api.openai.com/v1",
            note="Structured output through a JSON schema.",
        ),
        Provider(
            "mistral",
            "Mistral",
            "openai_compat",
            "https://api.mistral.ai/v1",
            note="Structured output through a JSON schema.",
        ),
        Provider(
            "groq",
            "Groq",
            "openai_compat",
            "https://api.groq.com/openai/v1",
            supports_json_schema=False,  # only some models; JSON mode + validation is safe on all
            note="Fast hosted open models. Replies are validated, whatever the model.",
        ),
        Provider(
            "deepseek",
            "DeepSeek",
            "openai_compat",
            "https://api.deepseek.com",
            supports_json_schema=False,  # JSON mode only; validation always runs
            note="Replies are validated, whatever the model.",
        ),
        Provider(
            "together",
            "Together AI",
            "openai_compat",
            "https://api.together.ai/v1",
            supports_json_schema=False,  # varies by model; JSON mode + validation is safe on all
            note="Many open models behind one key. Replies are validated, whatever the model.",
        ),
        Provider(
            "openrouter",
            "OpenRouter",
            "openai_compat",
            "https://openrouter.ai/api/v1",
            supports_json_schema=False,  # depends on the routed model; validation always runs
            note="Hundreds of models behind one key, so anything not listed here is likely "
            "available through it. Replies are validated, whatever the model.",
        ),
        Provider(
            "ollama",
            "Ollama (local)",
            "openai_compat",
            "http://localhost:11434/v1",  # replaced by Settings.ollama_url
            needs_key=False,
            supports_json_schema=False,
            note="Runs on your own machine; no data leaves it. Needs no key.",
        ),
    )
}


def get_provider(provider_id: str, *, ollama_url: str | None = None) -> Provider:
    try:
        p = PROVIDERS[provider_id]
    except KeyError:
        raise KeyError(f"unknown provider '{provider_id}'") from None
    if p.id == "ollama" and ollama_url:
        p = Provider(**{**p.__dict__, "base_url": ollama_url.rstrip("/")})
    return p


def build_client(
    provider: Provider, api_key: str, transport: httpx.BaseTransport | None = None
) -> LLMClient:
    credential = Credential(api_key)
    if provider.adapter == "anthropic":
        return AnthropicClient(
            base_url=provider.base_url, credential=credential, transport=transport
        )
    if provider.adapter == "openai_compat":
        return OpenAICompatClient(
            base_url=provider.base_url,
            credential=credential if provider.needs_key else None,
            supports_json_schema=provider.supports_json_schema,
            models_path=provider.models_path,
            extra_headers=dict(provider.headers),
            transport=transport,
        )
    raise ValueError(f"unknown adapter '{provider.adapter}'")
