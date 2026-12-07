"""On-demand discovery of structured-output Gemini text models."""

import logging
from collections.abc import Mapping
from datetime import date

from retroai.ai.gemini_client import get_gemini_client
from retroai.core.config import GEMINI_MODEL_CATALOG, is_gemini_text_model

_LOG = logging.getLogger(__name__)


def _metadata(model, *fields):
    for field in fields:
        value = model.get(field) if isinstance(model, Mapping) else getattr(model, field, None)
        if value is not None:
            return value
    return None


def _release_date(model, model_id: str) -> str | None:
    for fields in (
        ("release_date", "releaseDate"), ("launch_date", "launchDate"),
        ("create_time", "createTime", "creation_time", "created_at"),
    ):
        value = _metadata(model, *fields)
        if value:
            value = str(value)[:10]
            try:
                return date.fromisoformat(value if len(value) != 7 else value + "-01").isoformat()[:len(value)]
            except ValueError:
                continue
    return GEMINI_MODEL_CATALOG.get(model_id, {}).get("release_date")


def fetch_available_gemini_models(client=None) -> list[dict]:
    """List text-generation models, falling back to the catalog when offline."""
    entries = {}
    try:
        if client is None:
            client = get_gemini_client()
        if client is not None:
            for model in client.models.list():
                model_id = str(_metadata(model, "name", "model_id") or "").removeprefix("models/")
                actions = _metadata(model, "supported_actions", "supported_generation_methods",
                                    "supportedGenerationMethods")
                if not is_gemini_text_model(model_id) or (
                    actions is not None and not any(
                        str(action).replace("_", "").lower() == "generatecontent"
                        for action in actions
                    )
                ):
                    continue
                entries[model_id] = {
                    "model_id": model_id,
                    "display_name": _metadata(model, "display_name", "displayName")
                    or GEMINI_MODEL_CATALOG.get(model_id, {}).get("label", model_id),
                    "release_date": _release_date(model, model_id),
                }
    except Exception as exc:
        _LOG.warning("Gemini model discovery unavailable (%s); using the catalog.", type(exc).__name__)
        entries.clear()
    if not entries:
        entries = {
            model_id: {"model_id": model_id, "display_name": spec["label"],
                       "release_date": spec.get("release_date")}
            for model_id, spec in GEMINI_MODEL_CATALOG.items()
        }
    return sorted(entries.values(), key=lambda entry: entry["release_date"] or "", reverse=True)
