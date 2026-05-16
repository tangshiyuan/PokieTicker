from __future__ import annotations

"""Anthropic Claude provider."""

from collections.abc import Iterator

import anthropic

from backend.ai.base import AIProviderError, BatchRequest, BatchResult, BatchStatus
from backend.config import settings


class AnthropicProvider:
    name = "anthropic"

    def __init__(self) -> None:
        if not settings.anthropic_api_key:
            raise AIProviderError("ANTHROPIC_API_KEY is required when AI_PROVIDER=anthropic.")
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def generate_text(self, prompt: str, *, model: str, max_tokens: int) -> str:
        message = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text if message.content else ""

    def submit_batch(self, requests: list[BatchRequest], *, model: str) -> str:
        batch = self.client.messages.batches.create(
            requests=[
                {
                    "custom_id": req.custom_id,
                    "params": {
                        "model": model,
                        "max_tokens": req.max_tokens,
                        "messages": [{"role": "user", "content": req.prompt}],
                    },
                }
                for req in requests
            ]
        )
        return batch.id

    def get_batch_status(self, batch_id: str) -> BatchStatus:
        batch = self.client.messages.batches.retrieve(batch_id)
        counts = batch.request_counts
        return BatchStatus(
            batch_id=batch.id,
            status=batch.processing_status,
            request_counts={
                "processing": counts.processing,
                "succeeded": counts.succeeded,
                "errored": counts.errored,
                "canceled": counts.canceled,
                "expired": counts.expired,
            },
        )

    def iter_batch_results(self, batch_id: str) -> Iterator[BatchResult]:
        for result in self.client.messages.batches.results(batch_id):
            if result.result.type != "succeeded":
                yield BatchResult(custom_id=result.custom_id, error=result.result.type)
                continue
            message = result.result.message
            text = message.content[0].text if message.content else ""
            yield BatchResult(custom_id=result.custom_id, text=text)
