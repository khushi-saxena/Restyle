"""Phase 1: extract a shared StyleSpec from reference images."""

from __future__ import annotations

import base64
import json
import logging
import re
from typing import Any

from google import genai
from google.genai import types

from config import GEMINI_API_KEY, GEMINI_VISION_MODEL
from resilience import with_retries

logger = logging.getLogger(__name__)

GENERIC_STYLE_SPEC: dict[str, str] = {
    "palette": "Neutral tones with soft accent highlights",
    "lighting": "Soft, even studio lighting with gentle shadows",
    "background": "Clean, minimal backdrop",
    "composition": "Centered product with balanced negative space",
    "mood": "Professional and approachable",
    "summary": "Clean social-media product photography with consistent studio styling",
}

STYLE_PROMPT = """Analyze the attached reference image(s) and extract a reusable visual style guide
for social-media product photography. Return ONLY valid JSON with these exact keys:
palette, lighting, background, composition, mood, summary.
Each value should be a concise string (1-2 sentences) describing that aspect.
Do not include markdown fences or extra keys."""


def _mime_from_bytes(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def style_fragment(spec: dict[str, str]) -> str:
    """Derive a single reusable style fragment string from a StyleSpec."""
    parts = [
        f"Palette: {spec.get('palette', '')}",
        f"Lighting: {spec.get('lighting', '')}",
        f"Background: {spec.get('background', '')}",
        f"Composition: {spec.get('composition', '')}",
        f"Mood: {spec.get('mood', '')}",
    ]
    return ". ".join(p.strip() for p in parts if p.strip()) + "."


def _parse_style_json(text: str) -> dict[str, str]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    data = json.loads(cleaned)
    result: dict[str, str] = {}
    for key in ("palette", "lighting", "background", "composition", "mood", "summary"):
        result[key] = str(data.get(key, GENERIC_STYLE_SPEC[key]))
    return result


async def extract_style(reference_images: list[bytes]) -> dict[str, str]:
    """
    Phase 1: send reference images to the vision model and return a StyleSpec dict.
    Falls back to GENERIC_STYLE_SPEC on any failure.
    """
    if not reference_images:
        logger.warning("No reference images; using generic style spec")
        return dict(GENERIC_STYLE_SPEC)

    if not GEMINI_API_KEY:
        logger.warning("No GEMINI_API_KEY; using generic style spec")
        return dict(GENERIC_STYLE_SPEC)

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        parts: list[Any] = [STYLE_PROMPT]
        for img_bytes in reference_images:
            parts.append(
                types.Part.from_bytes(data=img_bytes, mime_type=_mime_from_bytes(img_bytes))
            )

        async def _call() -> dict[str, str]:
            response = await client.aio.models.generate_content(
                model=GEMINI_VISION_MODEL,
                contents=parts,
            )
            text = response.text or ""
            return _parse_style_json(text)

        return await with_retries(_call, label="style extraction")
    except Exception as exc:
        logger.exception("Style extraction failed, using generic spec: %s", exc)
        return dict(GENERIC_STYLE_SPEC)


def bytes_to_data_uri(data: bytes, mime: str = "image/png") -> str:
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"
