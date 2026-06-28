"""Environment-driven settings and tuning knobs."""

import os

from dotenv import load_dotenv

load_dotenv()


def _bool_env(name: str, default: bool = False) -> bool:
    val = os.getenv(name, str(default)).lower()
    return val in ("1", "true", "yes", "on")


# API keys
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
FAL_KEY: str = os.getenv("FAL_KEY", "")

# Model IDs
GEMINI_VISION_MODEL: str = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash")
GEMINI_IMAGE_MODEL: str = os.getenv("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")
FAL_MODEL_ID: str = os.getenv("FAL_MODEL_ID", "fal-ai/bytedance/seedream/v4/edit")

# Reliability tuning
MAX_CONCURRENCY: int = int(os.getenv("MAX_CONCURRENCY", "4"))
MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "3"))
RETRY_BASE_DELAY: float = float(os.getenv("RETRY_BASE_DELAY", "1.0"))
RETRY_MAX_DELAY: float = float(os.getenv("RETRY_MAX_DELAY", "30.0"))
PER_IMAGE_TIMEOUT: float = float(os.getenv("PER_IMAGE_TIMEOUT", "90"))

# Debug
FORCE_PRIMARY_FAIL: bool = _bool_env("FORCE_PRIMARY_FAIL", False)

# Server
HOST: str = os.getenv("HOST", "0.0.0.0")
PORT: int = int(os.getenv("PORT", "8000"))
