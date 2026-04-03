"""HTTP/API helpers for LLM and image-generation endpoints."""

from __future__ import annotations

import base64
import json
import ssl
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional


def ssl_context() -> ssl.SSLContext:
    return ssl._create_unverified_context()


def http_json(
    url: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout_s: int = 120,
    retries: int = 1,
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, context=ssl_context(), timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            try:
                err_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                err_body = ""
            raise RuntimeError(
                f"HTTP {e.code} for {url}\nResponse body:\n{err_body[:4000]}"
            ) from e
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(1.0 + attempt * 0.5)
                continue
            raise
    raise RuntimeError(f"HTTP request failed: {last_err}")


def read_image_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def guess_mime(path: str) -> str:
    p = path.lower()
    if p.endswith(".png"):
        return "image/png"
    if p.endswith(".webp"):
        return "image/webp"
    if p.endswith(".gif"):
        return "image/gif"
    return "image/jpeg"


def data_uri(image_bytes: bytes, mime: str) -> str:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def extract_chat_text(resp: Dict[str, Any]) -> str:
    try:
        choice0 = (resp.get("choices") or [])[0] or {}
        msg = choice0.get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content
    except Exception:
        pass
    return json.dumps(resp, ensure_ascii=False)


def extract_json_object(text: str) -> Dict[str, Any]:
    import re

    fenced = re.search(r"```json\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fenced:
        return json.loads(fenced.group(1).strip())
    brace = re.search(r"\{[\s\S]*\}", text)
    if brace:
        return json.loads(brace.group(0))
    return json.loads(text)


def decode_image_bytes(image_resp: Dict[str, Any]) -> bytes:
    data = image_resp.get("data") or []
    if not data:
        raise ValueError(f"Image API returned no data: {image_resp}")
    first = data[0] or {}

    b64 = first.get("b64_json")
    if isinstance(b64, str) and b64.strip():
        return base64.b64decode(b64)

    url = first.get("url")
    if isinstance(url, str) and url.strip():
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, context=ssl_context(), timeout=180) as resp:
            return resp.read()

    b64_alt = first.get("base64")
    if isinstance(b64_alt, str) and b64_alt.strip():
        return base64.b64decode(b64_alt)

    raise ValueError(f"Unsupported image response format: {first}")
