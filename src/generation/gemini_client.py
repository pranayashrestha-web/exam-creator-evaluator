"""Reusable Google Gemini API client wrapper using langchain-google-genai."""

import hashlib
from typing import TypeVar

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from config.settings import get_gemini_api_key, get_gemini_model


SchemaT = TypeVar("SchemaT", bound=BaseModel)

# Cache client instances without keeping the raw API key inside cache keys.
_client_cache: dict[tuple[str, float, str], ChatGoogleGenerativeAI] = {}


def _sanitize_error_message(message: str, secret: str | None = None) -> str:
    """Remove any accidental API key occurrence from error messages."""
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _key_fingerprint(api_key: str) -> str:
    """Return a short one-way digest so cache invalidates if the key changes."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def get_gemini_client(
    model_name: str | None = None,
    temperature: float = 0.2,
) -> ChatGoogleGenerativeAI:
    """Return a cached ChatGoogleGenerativeAI client configured from environment.

    Args:
        model_name: Optional model override. Defaults to GEMINI_MODEL or the
            configured fallback in config.settings.
        temperature: Sampling temperature between 0.0 and 2.0.

    Returns:
        Reusable ChatGoogleGenerativeAI client instance.

    Raises:
        ValueError: If the API key is missing/invalid or parameters are invalid.
        RuntimeError: If client initialization fails.
    """
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("temperature must be a number between 0.0 and 2.0.")
    if not (0.0 <= float(temperature) <= 2.0):
        raise ValueError("temperature must be between 0.0 and 2.0.")

    api_key = get_gemini_api_key()
    resolved_model = (model_name or get_gemini_model()).strip()
    if not resolved_model:
        raise ValueError("Gemini model name cannot be empty.")

    cache_key = (resolved_model, float(temperature), _key_fingerprint(api_key))
    if cache_key in _client_cache:
        return _client_cache[cache_key]

    try:
        client = ChatGoogleGenerativeAI(
            model=resolved_model,
            google_api_key=api_key,
            temperature=float(temperature),
            max_retries=2,
        )
    except Exception as exc:
        safe_error = _sanitize_error_message(str(exc), api_key)
        raise RuntimeError(
            f"Failed to initialize Gemini client for model '{resolved_model}': {safe_error}"
        ) from exc

    _client_cache[cache_key] = client
    return client


def clear_gemini_client_cache() -> None:
    """Clear all cached Gemini client instances."""
    _client_cache.clear()


def invoke_structured(
    prompt: str,
    schema: type[SchemaT],
    client: ChatGoogleGenerativeAI | None = None,
) -> SchemaT:
    """Invoke Gemini and validate the response against a Pydantic schema.

    Args:
        prompt: Fully constructed prompt string.
        schema: Pydantic BaseModel class describing the expected structured output.
        client: Optional pre-initialized client (useful for unit tests and reuse).

    Returns:
        A validated instance of `schema`.

    Raises:
        ValueError: If the prompt is empty or Gemini returns malformed output.
        RuntimeError: If the Gemini API call fails.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")

    active_client = client if client is not None else get_gemini_client()
    secret_to_mask = None
    try:
        secret_to_mask = get_gemini_api_key()
    except ValueError:
        # Allow injected mock clients in unit tests without requiring a real key.
        pass

    try:
        structured_model = active_client.with_structured_output(schema)
        raw_response = structured_model.invoke(prompt)
    except ValidationError as exc:
        raise ValueError(
            f"Gemini returned malformed structured output: {exc}"
        ) from exc
    except Exception as exc:
        safe_error = _sanitize_error_message(str(exc), secret_to_mask)
        raise RuntimeError(f"Gemini API request failed: {safe_error}") from exc

    if raw_response is None:
        raise ValueError("Gemini returned an empty response.")

    if isinstance(raw_response, schema):
        return raw_response

    if isinstance(raw_response, dict):
        try:
            return schema.model_validate(raw_response)
        except ValidationError as exc:
            raise ValueError(
                f"Gemini returned malformed structured output: {exc}"
            ) from exc

    raise ValueError(
        f"Unexpected Gemini response type: expected {schema.__name__} or dict, "
        f"got {type(raw_response).__name__}."
    )
