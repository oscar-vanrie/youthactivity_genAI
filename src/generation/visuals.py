from __future__ import annotations

import base64
import os
import re
import time
import urllib.parse
from collections.abc import Callable

import requests
from dotenv import load_dotenv

from src.generation.get_llm import get_llm, invoke_llm

load_dotenv()

_HTTP_TIMEOUT = 90


def _get_hf_token() -> str | None:
    for name in ("HUGGINGFACE_API_KEY", "HUGGINGFACEHUB_API_TOKEN", "HF_TOKEN"):
        value = os.getenv(name)
        if value:
            return value
    return None


def _get_google_api_key() -> str | None:
    return os.getenv("GOOGLE_API_KEY")


def is_cloudflare_flux_configured() -> bool:
    return bool(
        os.getenv("CLOUDFLARE_ACCOUNT_ID") and os.getenv("CLOUDFLARE_API_TOKEN")
    )


def generate_cloudflare_flux_image(prompt: str) -> bytes:
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account_id or not api_token:
        raise RuntimeError(
            "Set both CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN to use Flux."
        )

    response = requests.post(
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell",
        headers={"Authorization": f"Bearer {api_token}"},
        json={"prompt": prompt, "steps": 4},
        timeout=_HTTP_TIMEOUT,
    )
    if not response.ok:
        raise requests.HTTPError(
            f"Cloudflare Workers AI HTTP {response.status_code}: "
            f"{response.text[:300]}",
            response=response,
        )

    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Cloudflare Workers AI returned an invalid response.")
    result = payload.get("result")
    image = result.get("image") if isinstance(result, dict) else None
    if not isinstance(image, str):
        raise ValueError("Cloudflare Workers AI returned no image data.")
    return base64.b64decode(image, validate=True)


def _build_image_prompt(theme: str, title: str, story: str) -> str:
    """Laat een LLM een korte, duidelijke Engelse image-prompt schrijven."""
    llm = get_llm(temperature=0.3)

    system = (
        "Je bent een assistent die een korte, duidelijke Engelse image-prompt schrijft "
        "voor een kindvriendelijke illustratie op een printbare Chiro-spelkaart of thema-badge. "
        "Geef ALLEEN de prompt terug, geen uitleg, geen inleidende tekst, geen aanhalingstekens."
    )
    prompt = (
        f"{system}\n\n"
        f"Thema: {theme}\n"
        f"Titel: {title}\n"
        f"Verhaal/context: {story[:800]}\n\n"
        "Vereisten voor de Engelse image-prompt:\n"
        "- kindvriendelijke, kleurrijke illustratieve stijl (2D/flat vector), geschikt voor kinderen van 8-16 jaar\n"
        "- één duidelijk centraal onderwerp, leesbaar en herkenbaar\n"
        "- GEEN tekst, letters, cijfers, woorden, logo's of watermerk in beeld\n"
        "- vierkant (1:1) formaat voor een badge of spelkaart\n"
        "- beschrijf in maximaal 60 woorden het hoofdonderwerp, decor, kleuren en sfeer\n"
        "Schrijf de prompt in het Engels, in één doorlopend blok, zonder opsommingstekens."
    )

    text = ""
    try:
        text = invoke_llm(llm, prompt).strip()
    except Exception as exc:  # prompt-generatie mag nooit crashen
        print(f"[visuals] LLM image-prompt generatie mislukt ({exc}); gebruik fallback-prompt.")

    text = text.strip().strip('"').strip().strip("`").strip()
    if not text:
        text = (
            "friendly colorful 2D flat vector illustration for a children's scouting game card, "
            f"theme: {theme or title}, bold simple shapes, bright cheerful colors, "
            "single clear subject, no text, square badge"
        )
    return text


def _google_image(prompt: str, reference_image: bytes | None = None) -> bytes:
    api_key = _get_google_api_key()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not configured.")

    image_input: dict[str, str] = {"type": "text", "text": prompt}
    inputs: str | list[dict[str, str]] = prompt
    if reference_image:
        inputs = [
            image_input,
            {
                "type": "image",
                "mime_type": "image/png",
                "data": base64.b64encode(reference_image).decode("ascii"),
            },
        ]

    response = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        headers={
            "x-goog-api-key": api_key,
            "Api-Revision": "2026-05-20",
        },
        json={"model": "gemini-nano-banana-2.1", "input": inputs},
        timeout=_HTTP_TIMEOUT,
    )
    if not response.ok:
        raise requests.HTTPError(
            f"Gemini image generation HTTP {response.status_code}: "
            f"{response.text[:300]}",
            response=response,
        )

    payload = response.json()
    output_image = payload.get("output_image")
    if isinstance(output_image, dict) and isinstance(output_image.get("data"), str):
        return base64.b64decode(output_image["data"], validate=True)

    pending = [payload]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            image_data = item.get("data")
            mime_type = item.get("mime_type", item.get("mimeType", ""))
            if (
                isinstance(image_data, str)
                and isinstance(mime_type, str)
                and mime_type.startswith("image/")
            ):
                return base64.b64decode(image_data, validate=True)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)

    raise ValueError("Gemini returned no image data.")


def _hf_text_to_image(prompt: str) -> bytes | None:
    token = _get_hf_token()
    if not token:
        return None
    url = (
        "https://router.huggingface.co/hf-inference/models/"
        "stabilityai/stable-diffusion-3-medium-diffusers"
    )
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {token}"},
        json={"inputs": prompt},
        timeout=_HTTP_TIMEOUT,
    )
    if not resp.ok:
        raise requests.HTTPError(
            f"Hugging Face HTTP {resp.status_code}: {resp.text[:300]}",
            response=resp,
        )
    if resp.headers.get("content-type", "").startswith("image"):
        return resp.content
    raise RuntimeError("Hugging Face returned a response that was not an image.")


def _pollinations(prompt: str) -> bytes | None:
    """Free image endpoint; retry once after its per-IP rate limit expires."""
    encoded = urllib.parse.quote(prompt)
    url = (
        "https://image.pollinations.ai/prompt/"
        f"{encoded}?width=768&height=768&nologo=true&model=flux"
    )
    for attempt in range(2):
        resp = requests.get(url, timeout=_HTTP_TIMEOUT)
        if resp.ok and resp.headers.get("content-type", "").startswith("image"):
            return resp.content

        message = ""
        if resp.status_code == 402 and attempt == 0:
            try:
                message = resp.json().get("error", {}).get("message", "")
            except (AttributeError, TypeError, ValueError):
                pass
            retry_match = re.search(r"retry after (\d+)s", message, re.IGNORECASE)
            if retry_match:
                delay = int(retry_match.group(1)) + 1
                print(f"[visuals] Pollinations rate limit; retrying in {delay}s.")
                time.sleep(delay)
                continue

        detail = message if resp.status_code == 402 else resp.text[:300]
        raise requests.HTTPError(
            f"Pollinations HTTP {resp.status_code}: {detail or resp.text[:300]}",
            response=resp,
        )

    return None


def _try_generate_image(image_prompt: str) -> tuple[bytes | None, str | None]:
    """Try configured image providers and return any failure details."""
    providers: list[tuple[str, Callable[[str], bytes | None]]] = []
    if is_cloudflare_flux_configured():
        providers.append(("Cloudflare Workers AI Flux", generate_cloudflare_flux_image))
    if _get_google_api_key():
        providers.append(("Gemini Nano Banana 2.1", _google_image))
    if _get_hf_token():
        providers.append(("Hugging Face SD3 Medium", _hf_text_to_image))
    providers.append(("pollinations", _pollinations))

    errors: list[str] = []
    for name, fn in providers:
        try:
            image = fn(image_prompt)
            if image:
                print(f"[visuals] Afbeelding gegenereerd via {name} ({len(image)} bytes).")
                return image, None
            errors.append(f"{name} leverde geen afbeelding.")
        except Exception as exc:  # nooit de app laten crashen door de image-call
            print(f"[visuals] {name} mislukt: {exc}")
            errors.append(f"{name}: {exc}")
    return None, "; ".join(errors)


def generate_activity_visual(
    theme: str, title: str, story: str
) -> tuple[bytes | None, str, str | None]:
    """Genereer een thema-visual (badge/spelkaart).

    Returns the generated image, prompt, and any provider error.
    """
    image_prompt = _build_image_prompt(theme, title, story)
    image_bytes, error = _try_generate_image(image_prompt)
    return image_bytes, image_prompt, error