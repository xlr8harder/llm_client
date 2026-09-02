"""
CompactifAI provider implementation for LLM client.
"""

from typing import Any, Dict

from ..base import LLMResponse
from .openai_style import OpenAIStyleProvider

COMPACTIF_API_BASE = "https://api.compactif.ai/v1"


class CompactifProvider(OpenAIStyleProvider):
    """Provider implementation for CompactifAI's OpenAI-compatible API."""

    api_base = COMPACTIF_API_BASE
    api_key_env_var = "COMPACTIFAI_API_KEY"
    provider_name = "compactif"
    default_timeout = 300

    def make_chat_completion_request(
        self, messages, model_id, context=None, **options
    ) -> LLMResponse:
        """Translate llm_client's reasoning contract to CompactifAI fields."""
        reasoning = options.pop("reasoning", None)
        if reasoning is not None:
            if isinstance(reasoning, bool):
                reasoning = {"enabled": reasoning}
            if not isinstance(reasoning, dict):
                return LLMResponse(
                    success=False,
                    error_info={
                        "type": "invalid_option",
                        "message": "CompactifAI reasoning must be a boolean or mapping.",
                    },
                    is_retryable=False,
                    context=context,
                )

            unsupported = set(reasoning) - {"enabled", "effort"}
            if unsupported:
                names = ", ".join(sorted(unsupported))
                return LLMResponse(
                    success=False,
                    error_info={
                        "type": "invalid_option",
                        "message": f"CompactifAI does not support reasoning option(s): {names}",
                    },
                    is_retryable=False,
                    context=context,
                )

            if "enabled" in reasoning:
                enabled = reasoning["enabled"]
                if not isinstance(enabled, bool):
                    return LLMResponse(
                        success=False,
                        error_info={
                            "type": "invalid_option",
                            "message": "CompactifAI reasoning.enabled must be a boolean.",
                        },
                        is_retryable=False,
                        context=context,
                    )
                chat_template_kwargs: Dict[str, Any] = dict(
                    options.pop("chat_template_kwargs", {}) or {}
                )
                existing = chat_template_kwargs.get("enable_thinking")
                if existing is not None and existing is not enabled:
                    return LLMResponse(
                        success=False,
                        error_info={
                            "type": "invalid_option",
                            "message": (
                                "Conflicting CompactifAI reasoning.enabled and "
                                "chat_template_kwargs.enable_thinking values."
                            ),
                        },
                        is_retryable=False,
                        context=context,
                    )
                chat_template_kwargs["enable_thinking"] = enabled
                options["chat_template_kwargs"] = chat_template_kwargs

            if reasoning.get("effort") is not None:
                options["reasoning_effort"] = reasoning["effort"]

        return super().make_chat_completion_request(
            messages, model_id, context=context, **options
        )
