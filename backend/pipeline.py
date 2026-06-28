"""Batch orchestration: phase-1 style extraction + bounded parallel generation."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncIterator

from config import MAX_CONCURRENCY, PER_IMAGE_TIMEOUT
from providers import Provider, build_providers
from style import bytes_to_data_uri, extract_style, style_fragment

logger = logging.getLogger(__name__)

# Minimal valid 1x1 PNG for smoke tests
TINY_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082"
)


class FakeProvider(Provider):
    """Test double that returns a 1x1 PNG without calling external APIs."""

    name = "fake"

    async def generate(
        self,
        product_image: bytes,
        reference_images: list[bytes],
        style_fragment: str,
    ) -> bytes:
        await asyncio.sleep(0.01)
        return TINY_PNG


async def _generate_one(
    index: int,
    product_image: bytes,
    reference_images: list[bytes],
    fragment: str,
    providers: list[Provider],
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    """Try providers in order with per-image timeout; return a result event dict."""
    async with semaphore:
        start = time.perf_counter()

        async def _attempt() -> dict[str, Any]:
            last_error: str | None = None
            for provider in providers:
                try:
                    image_bytes = await asyncio.wait_for(
                        provider.generate(product_image, reference_images, fragment),
                        timeout=PER_IMAGE_TIMEOUT,
                    )
                    mime = "image/png" if image_bytes[:4] == b"\x89PNG" else "image/jpeg"
                    duration_ms = int((time.perf_counter() - start) * 1000)
                    return {
                        "type": "result",
                        "index": index,
                        "status": "ok",
                        "provider": provider.name,
                        "image": bytes_to_data_uri(image_bytes, mime),
                        "duration_ms": duration_ms,
                    }
                except asyncio.TimeoutError:
                    last_error = f"Timed out after {PER_IMAGE_TIMEOUT}s"
                    logger.warning("Product %s timed out on %s", index, provider.name)
                except Exception as exc:
                    last_error = str(exc)
                    logger.warning(
                        "Product %s failed on %s: %s", index, provider.name, exc
                    )

            duration_ms = int((time.perf_counter() - start) * 1000)
            return {
                "type": "result",
                "index": index,
                "status": "failed",
                "provider": None,
                "error": last_error or "All providers failed",
                "duration_ms": duration_ms,
            }

        return await _attempt()


async def run_batch(
    product_images: list[bytes],
    reference_images: list[bytes],
    *,
    providers: list[Provider] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """
    Two-phase pipeline:
      1. Extract shared style once from references.
      2. Generate each product in parallel (bounded) with failover + retries.
    Yields NDJSON-ready dicts: style → results → done.
    """
    if providers is None:
        providers = build_providers()

    if not providers:
        yield {"type": "fatal", "error": "No image providers configured (set GEMINI_API_KEY or FAL_KEY)"}
        return

    total = len(product_images)
    provider_names = [p.name for p in providers]

    try:
        spec = await extract_style(reference_images)
        fragment = style_fragment(spec)
        yield {
            "type": "style",
            "spec": spec,
            "total": total,
            "providers": provider_names,
        }

        if total == 0:
            yield {"type": "done", "total": 0}
            return

        semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
        tasks = [
            asyncio.create_task(
                _generate_one(i, img, reference_images, fragment, providers, semaphore)
            )
            for i, img in enumerate(product_images)
        ]

        for coro in asyncio.as_completed(tasks):
            try:
                result = await coro
                yield result
            except Exception as exc:
                logger.exception("Unexpected task failure")
                yield {
                    "type": "result",
                    "index": -1,
                    "status": "failed",
                    "provider": None,
                    "error": str(exc),
                    "duration_ms": 0,
                }

        yield {"type": "done", "total": total}

    except Exception as exc:
        logger.exception("Batch pipeline fatal error")
        yield {"type": "fatal", "error": str(exc)}


async def _smoke_test() -> None:
    """Prove orchestration without API keys: style → N results → done."""
    products = [b"fake-product-1", b"fake-product-2", b"fake-product-3"]
    refs = [b"fake-ref"]
    events: list[dict[str, Any]] = []
    async for event in run_batch(products, refs, providers=[FakeProvider()]):
        events.append(event)

    types_seen = [e["type"] for e in events]
    assert types_seen[0] == "style", f"Expected style first, got {types_seen}"
    assert types_seen[-1] == "done", f"Expected done last, got {types_seen}"

    results = [e for e in events if e["type"] == "result"]
    assert len(results) == len(products), f"Expected {len(products)} results, got {len(results)}"
    for r in results:
        assert r["status"] == "ok"
        assert r["provider"] == "fake"
        assert r["image"].startswith("data:image/")

    print("Smoke test passed:", len(events), "events")
    for e in events:
        print(" ", e["type"], e.get("index", ""))


if __name__ == "__main__":
    asyncio.run(_smoke_test())
