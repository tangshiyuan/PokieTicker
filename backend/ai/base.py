from __future__ import annotations

"""Shared interfaces for model providers."""

from dataclasses import dataclass, field
from typing import Iterator, Protocol


class AIProviderError(RuntimeError):
    """Raised when a configured AI provider cannot complete a request."""


@dataclass(frozen=True)
class BatchRequest:
    custom_id: str
    prompt: str
    max_tokens: int


@dataclass(frozen=True)
class BatchResult:
    custom_id: str
    text: str = ""
    error: str | None = None


@dataclass(frozen=True)
class BatchStatus:
    batch_id: str
    status: str
    request_counts: dict[str, int] = field(default_factory=dict)


class AIProvider(Protocol):
    name: str

    def generate_text(self, prompt: str, *, model: str, max_tokens: int) -> str:
        """Generate a text response for one prompt."""

    def submit_batch(self, requests: list[BatchRequest], *, model: str) -> str:
        """Submit an asynchronous batch and return its provider batch id."""

    def get_batch_status(self, batch_id: str) -> BatchStatus:
        """Return a normalized batch status."""

    def iter_batch_results(self, batch_id: str) -> Iterator[BatchResult]:
        """Yield completed batch results."""
