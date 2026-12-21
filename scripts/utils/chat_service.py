"""One model at an OpenAI-compatible service, asked the same way every time (the judge and the paraphrase attack)."""

from __future__ import annotations

from typing import NamedTuple


class Answer(NamedTuple):
    text: str
    input_tokens: int
    output_tokens: int


class ChatService:
    """
    provider: OpenRouter only. The one host that answers every request, such as "siliconflow/fp8" (a host and
        the precision of its weights). If it does not answer, the request fails: no other host takes over.
        Without it OpenRouter picks a host per request, and hosts run the same model at different precisions.
    thinking: how much a model that can think does so before it answers: "low", "high" or "max", as far as the
        model knows them ("none" switches it off where that is possible). Without it the model's default counts.
    """

    def __init__(self, model: str, api_key: str, base_url: str | None = None,
                 provider: str | None = None, thinking: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, **({"base_url": base_url} if base_url else {}))
        self.model = model
        self.extra_body: dict = {}
        if provider:
            self.extra_body["provider"] = {"order": [provider], "allow_fallbacks": False}
        if thinking:
            self.extra_body["reasoning"] = {"effort": thinking}

    def ask(self, messages: list[dict], **options) -> Answer:
        """options go to the request as they are: temperature, max_tokens, timeout."""
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, extra_body=self.extra_body or None, **options)
        usage = response.usage
        return Answer(response.choices[0].message.content or "",
                      getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0)
