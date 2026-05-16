from __future__ import annotations

"""Google Gemini provider using google-genai."""

from collections.abc import Iterator
import json
import os
import tempfile
from typing import Any

from google import genai
from google.genai import types

from backend.ai.base import AIProviderError, BatchRequest, BatchResult, BatchStatus
from backend.config import settings


class GeminiProvider:
    name = "gemini"

    def __init__(self) -> None:
        if not settings.gemini_api_key:
            raise AIProviderError("GEMINI_API_KEY is required when AI_PROVIDER=gemini.")
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def generate_text(self, prompt: str, *, model: str, max_tokens: int) -> str:
        response = self.client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(max_output_tokens=max_tokens),
        )
        return response.text or ""

    def submit_batch(self, requests: list[BatchRequest], *, model: str) -> str:
        if not requests:
            raise AIProviderError("Cannot submit an empty Gemini batch.")

        temp_path = _write_gemini_batch_file(requests)
        try:
            uploaded = self.client.files.upload(
                file=temp_path,
                config=types.UploadFileConfig(display_name="pokieticker-layer1-batch", mime_type="jsonl"),
            )
            batch = self.client.batches.create(
                model=model,
                src=uploaded.name,
                config={"display_name": "pokieticker-layer1-batch"},
            )
            return batch.name
        except Exception as exc:
            raise AIProviderError(
                "Gemini Batch API is unavailable for this project/model. "
                "Use normal Gemini calls, choose a batch-capable model, or enable a supported paid tier."
            ) from exc
        finally:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass

    def get_batch_status(self, batch_id: str) -> BatchStatus:
        batch = self.client.batches.get(name=batch_id)
        state = _state_name(batch)
        return BatchStatus(batch_id=batch.name, status=_normalize_gemini_status(state), request_counts={})

    def iter_batch_results(self, batch_id: str) -> Iterator[BatchResult]:
        batch = self.client.batches.get(name=batch_id)
        state = _state_name(batch)
        if state != "JOB_STATE_SUCCEEDED":
            raise AIProviderError(f"Gemini batch {batch_id} is not complete: {state}.")

        dest = getattr(batch, "dest", None)
        file_name = getattr(dest, "file_name", None) or getattr(dest, "fileName", None)
        if file_name:
            content = self.client.files.download(file=file_name)
            text = content.decode("utf-8") if isinstance(content, bytes) else str(content)
            for line in text.splitlines():
                if not line.strip():
                    continue
                payload = json.loads(line)
                custom_id = payload.get("key") or payload.get("custom_id") or ""
                if payload.get("error"):
                    yield BatchResult(custom_id=custom_id, error=json.dumps(payload["error"]))
                    continue
                yield BatchResult(custom_id=custom_id, text=_extract_gemini_text(payload.get("response") or payload))
            return

        inlined = getattr(dest, "inlined_responses", None) or getattr(dest, "inlinedResponses", None)
        if inlined:
            for idx, inline_response in enumerate(inlined):
                custom_id = str(idx)
                error = getattr(inline_response, "error", None)
                if error:
                    yield BatchResult(custom_id=custom_id, error=str(error))
                    continue
                yield BatchResult(custom_id=custom_id, text=_extract_gemini_text(getattr(inline_response, "response", inline_response)))
            return

        raise AIProviderError(f"Gemini batch {batch_id} completed without downloadable results.")


def _write_gemini_batch_file(requests: list[BatchRequest]) -> str:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".jsonl", delete=False) as fh:
        for req in requests:
            fh.write(
                json.dumps(
                    {
                        "key": req.custom_id,
                        "request": {
                            "contents": [{"role": "user", "parts": [{"text": req.prompt}]}],
                            "generation_config": {"maxOutputTokens": req.max_tokens},
                        },
                    }
                )
            )
            fh.write("\n")
        return fh.name


def _extract_gemini_text(response: Any) -> str:
    if hasattr(response, "text") and response.text:
        return response.text
    data = _to_dict(response)
    if data.get("text"):
        return data["text"]
    parts: list[str] = []
    for candidate in data.get("candidates", []) or []:
        content = candidate.get("content") or {}
        for part in content.get("parts", []) or []:
            if part.get("text"):
                parts.append(part["text"])
    return "\n".join(parts)


def _state_name(batch: Any) -> str:
    state = getattr(batch, "state", "")
    return getattr(state, "name", state)


def _normalize_gemini_status(state: str) -> str:
    if state == "JOB_STATE_SUCCEEDED":
        return "ended"
    if state in {"JOB_STATE_FAILED"}:
        return "failed"
    if state == "JOB_STATE_CANCELLED":
        return "canceled"
    if state == "JOB_STATE_EXPIRED":
        return "expired"
    return "in_progress"


def _to_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return {}
