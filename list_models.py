"""
list_models.py
--------------
Lists all models available for a given provider using credentials from .env.

Usage:
    python list_models.py              # uses PROVIDER from .env
    python list_models.py groq         # override provider
    python list_models.py openrouter
    python list_models.py gemini
    python list_models.py openai
"""

import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# Provider map  (same as main.py)
# ---------------------------------------------------------------------------
PROVIDER_ENV_MAP: dict[str, tuple[str, str, str]] = {
    "openrouter": ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "OPENROUTER_MODEL"),
    "groq":       ("GROQ_API_KEY",       "GROQ_BASE_URL",       "GROQ_MODEL"),
    "openai":     ("OPENAI_API_KEY",     "OPENAI_BASE_URL",     "OPENAI_MODEL"),
    "gemini":     ("GEMINI_API_KEY",     "GEMINI_BASE_URL",     "GEMINI_MODEL"),
}


def _parse_api_key(raw: str | None, key_env: str) -> str | None:
    """Return the first usable key from a plain string or JSON array."""
    if not raw:
        return None
    stripped = raw.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list) and parsed:
                return parsed[0].strip()
        except json.JSONDecodeError:
            pass
    return stripped


def list_models(provider: str) -> None:
    provider = provider.strip().lower()

    if provider not in PROVIDER_ENV_MAP:
        print(f"[ERROR] Unknown provider '{provider}'.")
        print(f"        Valid options: {', '.join(PROVIDER_ENV_MAP)}")
        sys.exit(1)

    key_env, url_env, model_env = PROVIDER_ENV_MAP[provider]
    api_key = _parse_api_key(os.getenv(key_env), key_env)
    base_url = os.getenv(url_env)
    current_model = os.getenv(model_env, "(not set)")

    if not api_key:
        print(f"[ERROR] {key_env} is not set in .env")
        sys.exit(1)
    if not base_url:
        print(f"[ERROR] {url_env} is not set in .env")
        sys.exit(1)

    print(f"\n{'─' * 60}")
    print(f"  Provider  : {provider.upper()}")
    print(f"  Base URL  : {base_url}")
    print(f"  Current model ({model_env}): {current_model}")
    print(f"{'─' * 60}\n")

    client = OpenAI(api_key=api_key, base_url=base_url)

    try:
        models = client.models.list()
        model_list = sorted(models.data, key=lambda m: m.id)
    except Exception as exc:
        print(f"[ERROR] Failed to fetch models: {exc}")
        sys.exit(1)

    if not model_list:
        print("No models returned by the API.")
        return

    print(f"{'#':<5}  {'Model ID'}")
    print(f"{'─'*5}  {'─'*50}")
    for i, model in enumerate(model_list, start=1):
        marker = "  <-- current" if model.id == current_model else ""
        print(f"{i:<5}  {model.id}{marker}")

    print(f"\n  Total: {len(model_list)} model(s)")
    print(f"\n  To use a model, set in .env:")
    print(f"    {model_env}=<model_id_from_above>\n")


if __name__ == "__main__":
    provider_arg = sys.argv[1] if len(sys.argv) > 1 else os.getenv("PROVIDER", "openrouter")
    list_models(provider_arg)
