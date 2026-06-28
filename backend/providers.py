"""Image generation providers: Gemini (primary) and fal (failover)."""

from __future__ import annotations

import base64
import logging
import os
from abc import ABC, abstractmethod
from typing import Any

import fal_client
import httpx
from google import genai
from google.genai import types

from config import (
    FAL_KEY,
    FAL_MODEL_ID,
    FORCE_PRIMARY_FAIL,
    GEMINI_API_KEY,
    GEMINI_IMAGE_MODEL,
)
from resilience import TransientError, with_retries
from style import _mime_from_bytes

logger = logging.getLogger(__name__)


class Provider(ABC):
    name: str

    @abstractmethod
    async def generate(
        self,
        product_image: bytes,
        reference_images: list[bytes],
        style_fragment: str,
    ) -> bytes:
        """Return generated image bytes (PNG/JPEG)."""


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY not configured")
        self._client = genai.Client(api_key=GEMINI_API_KEY)

    async def generate(
        self,
        product_image: bytes,
        reference_images: list[bytes],
        style_fragment: str,
    ) -> bytes:
        if FORCE_PRIMARY_FAIL:
            raise TransientError("FORCE_PRIMARY_FAIL: simulated transient Gemini failure")

        prompt = (
            "Restyle this product image for a social-media post. "
            f"Apply this exact visual style: {style_fragment} "
            "Use the reference image(s) as visual style conditioning. "
            "Keep the product recognizable. Output a polished, share-ready image."
        )

        parts: list[Any] = [prompt]
        parts.append(
            types.Part.from_bytes(
                data=product_image,
                mime_type=_mime_from_bytes(product_image),
            )
        )
        for ref in reference_images:
            parts.append(
                types.Part.from_bytes(data=ref, mime_type=_mime_from_bytes(ref))
            )

        async def _call() -> bytes:
            response = await self._client.aio.models.generate_content(
                model=GEMINI_IMAGE_MODEL,
                contents=parts,
                config=types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"]),
            )
            return _extract_image_from_response(response)

        return await with_retries(_call, label=f"{self.name} generate")


class FalProvider(Provider):
    name = "fal"

    def __init__(self) -> None:
        if not FAL_KEY:
            raise ValueError("FAL_KEY not configured")
        os.environ["FAL_KEY"] = FAL_KEY

    async def generate(
        self,
        product_image: bytes,
        reference_images: list[bytes],
        style_fragment: str,
    ) -> bytes:
        prompt = (
            "Restyle this product for social media. "
            f"Style: {style_fragment} "
            "Match the reference aesthetic. Keep the product recognizable."
        )

        product_url = await fal_client.upload_async(product_image, "image/png")
        ref_urls = []
        for ref in reference_images:
            mime = _mime_from_bytes(ref)
            ext = "png" if "png" in mime else "jpeg"
            ref_urls.append(await fal_client.upload_async(ref, f"image/{ext}"))

        image_urls = [product_url, *ref_urls]

        async def _call() -> bytes:
            # NOTE: arg schema must be verified per fal model — seedream/v4/edit expects
            # {prompt, image_urls:[...]} but other models may differ.
            result = await fal_client.subscribe_async(
                FAL_MODEL_ID,
                arguments={"prompt": prompt, "image_urls": image_urls},
            )
            return await _extract_fal_image(result)

        return await with_retries(_call, label=f"{self.name} generate")


def _extract_image_from_response(response: Any) -> bytes:
    """Pull image bytes from a Gemini generate_content response."""
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            inline = getattr(part, "inline_data", None)
            if inline and inline.data:
                data = inline.data
                if isinstance(data, str):
                    return base64.b64decode(data)
                return bytes(data)
    raise ValueError("No image returned from Gemini")


async def _extract_fal_image(result: dict[str, Any]) -> bytes:
    """Pull image bytes from a fal subscribe result."""
    images = result.get("images") or result.get("image")
    if isinstance(images, list) and images:
        item = images[0]
        url = item.get("url") if isinstance(item, dict) else item
    elif isinstance(images, dict):
        url = images.get("url")
    elif isinstance(result.get("image"), str):
        url = result["image"]
    else:
        url = result.get("url") or result.get("output")

    if not url:
        raise ValueError(f"No image URL in fal response: {list(result.keys())}")

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.content


def build_providers() -> list[Provider]:
    """Build ordered provider list: Gemini first, then fal."""
    providers: list[Provider] = []
    if GEMINI_API_KEY:
        providers.append(GeminiProvider())
    if FAL_KEY:
        providers.append(FalProvider())
    return providers


def provider_status() -> dict[str, bool]:
    return {"gemini": bool(GEMINI_API_KEY), "fal": bool(FAL_KEY)}
