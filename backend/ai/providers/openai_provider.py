from __future__ import annotations

"""OpenAI provider using Responses API and Batch API."""

from collections.abc import Iterator
import json
import os
import tempfile
from typing import Any

from openai import OpenAI

from backend.ai.base import AIProviderError, BatchRequest, BatchResult, BatchStatus
from backend.config import settings


class OpenAIProvider:
    name = "openai"

    def __init__(self) -> None:
        if not settings.openai_api_key:
            raise AIProviderError("OPENAI_API_KEY is required when AI_PROVIDER=openai.")
        self.client = OpenAI(api_key=settings.openai_api_key)

    def generate_text(self, prompt: str, *, model: str, max_tokens: int) -> str:
        response = self.client.responses.create(
            model=model,
            input=prompt,
            max_output_tokens=max_tokens,
        )
        return _extract_openai_text(response)

    def submit_batch(self, requests: list[BatchRequest], *, model: str) -> str:
        if not requests:
            raise AIProviderError("Cannot submit an empty OpenAI batch.")

        temp_path = _write_openai_batch_file(requests, model)
        try:
            with open(temp_path, "rb") as batch_file:
                uploaded = self.client.files.create(file=batch_file, purpose="batch")
            batch = self.client.batches.create(
                input_file_id=uploaded.id,
                endpoint="/v1/responses",
                completion_window="24h",
            )
            return batch.id
        finally:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass

    def get_batch_status(self, batch_id: str) -> BatchStatus:
        batch = self.client.batches.retrieve(batch_id)
        status = _normalize_openai_status(batch.status)
        counts = getattr(batch, "request_counts", None)
        request_counts = {}
        if counts:
            request_counts = {
                "processing": getattr(counts, "total", 0) - getattr(counts, "completed", 0) - getattr(counts, "failed", 0),
                "succeeded": getattr(counts, "completed", 0),
                "errored": getattr(counts, "failed", 0),
                "canceled": 0,
                "expired": 0,
            }
        return BatchStatus(batch_id=batch.id, status=status, request_counts=request_counts)

    def iter_batch_results(self, batch_id: str) -> Iterator[BatchResult]:
        batch = self.client.batches.retrieve(batch_id)
        output_file_id = getattr(batch, "output_file_id", None)
        if not output_file_id:
            raise AIProviderError(f"OpenAI batch {batch_id} has no output file yet.")

        content = self.client.files.content(output_file_id)
        text = _file_response_to_text(content)
        for line in text.splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            custom_id = payload.get("custom_id", "")
            if payload.get("error"):
                yield BatchResult(custom_id=custom_id, error=json.dumps(payload["error"]))
                continue
            response = payload.get("response") or {}
            if response.get("status_code") != 200:
                yield BatchResult(custom_id=custom_id, error=json.dumps(response))
                continue
            yield BatchResult(custom_id=custom_id, text=_extract_openai_text(response.get("body") or {}))


def _write_openai_batch_file(requests: list[BatchRequest], model: str) -> str:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".jsonl", delete=False) as fh:
        for req in requests:
            fh.write(
                json.dumps(
                    {
                        "custom_id": req.custom_id,
                        "method": "POST",
                        "url": "/v1/responses",
                        "body": {
                            "model": model,
                            "input": req.prompt,
                            "max_output_tokens": req.max_tokens,
                        },
                    }
                )
            )
            fh.write("\n")
        return fh.name


def _extract_openai_text(response: Any) -> str:
    if hasattr(response, "output_text") and response.output_text:
        return response.output_text
    data = _to_dict(response)
    if data.get("output_text"):
        return data["output_text"]
    parts: list[str] = []
    for item in data.get("output", []) or []:
        for content in item.get("content", []) or []:
            if content.get("type") == "output_text" and content.get("text"):
                parts.append(content["text"])
    return "\n".join(parts)


def _to_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return {}


def _file_response_to_text(content: Any) -> str:
    if isinstance(content, bytes):
        return content.decode("utf-8")
    if isinstance(content, str):
        return content
    if hasattr(content, "text"):
        return content.text
    if hasattr(content, "read"):
        data = content.read()
        return data.decode("utf-8") if isinstance(data, bytes) else str(data)
    return str(content)


def _normalize_openai_status(status: str) -> str:
    if status == "completed":
        return "ended"
    if status in {"validating", "in_progress", "finalizing"}:
        return "in_progress"
    if status == "cancelled":
        return "canceled"
    return status
