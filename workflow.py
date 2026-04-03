#!/usr/bin/env python3
import argparse
import base64
import datetime as _dt
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple


PROMPT_GUIDE_MD = """# Minimalist Ethereal Motion Photography — Prompt Guide

A structured system to consistently generate soft, abstract, motion-driven images
(floral / objects / architecture / materials)

---

## 1. Core Principle (Most Important)

You are NOT describing an image.

You are describing:

what is moving + how it moves + how that movement transforms form

If motion is unclear → result = just blur
If motion is physical + directional → result = emotion

---

## 2. Prompt Structure (Stable Template)

[SUBJECT]

single subject, large negative space, ultra simple background,

[COMPOSITION]

[LIGHTING]
long exposure photography, slow shutter speed,

[MOTION SOURCE]
captured with [camera motion] + [subject motion],

[MOTION BEHAVIOR]
motion blur physically generated from movement,
[how forms transform]

[MOTION DIRECTION]
directional motion blur following [path],

[EDGE CONTROL]

[FOCUS + CONTRAST]

[ABSTRACTION LEVEL]
in the style of mid-century color field painting,
photorealistic

---

## 3. The 4 Critical Modules

### 3.1 Motion Source (MANDATORY)

Always define BOTH:
camera motion → drift / rotate / handheld / forward movement
subject motion → sway / bend / vibration / airflow / gravity

---

### 3.2 Motion Behavior

Avoid:
blurry, soft focus

Use:
stretched into translucent streaks
layered ghosted forms
soft trailing duplication
partially smeared structures

---

### 3.3 Motion Direction

following the natural curve of the subject
horizontal layering
vertical drift
radial expansion
swirling motion
wave-like flow

---

### 3.4 Edge Control

some edges remain faintly defined, others dissolve into motion trails

---

## 4. Lighting System

high-key natural lighting
soft diffused light
slightly overexposed highlights
smooth tonal gradients

---

## 5. Composition Rules

single subject
large negative space
ultra simple background

---

## 6. Texture Layer

fine grain
subtle imperfections
layered edges
micro surface variation

---

## 7. Motion Strength

Weak → micro-movement
Medium → soft trailing edges
Strong → stretched flowing motion

---

## 8. Abstraction Dial

Real → clear structure
Balanced → abstract yet photoreal
Abstract → dissolving forms

---

## 9. Reusable Base Prompt

Minimalist ethereal photography of [SUBJECT],

single subject, large negative space, ultra simple background,

composition minimal and airy, focusing on form and rhythm,

high-key natural lighting, soft diffused light, slightly overexposed highlights with smooth gradients,

color palette: soft desaturated tones, gentle warm and cool balance,

long exposure photography, slow shutter speed,

captured with subtle handheld camera drift combined with natural subject movement,

motion blur physically generated from movement,
forms stretched into layered translucent streaks and soft ghosted repetitions,

directional motion blur following the natural flow of the subject,

some edges remain faintly defined, others dissolve into motion trails,

very soft focus, low contrast, smooth tonal transitions,

clean, quiet, abstract composition emphasizing movement, light, and material,

in the style of mid-century color field painting,

photorealistic

---

## 10. One-Line Rule

Movement must have a cause, a direction, and a visible transformation of form.
"""


DEFAULT_API_BASE = "https://api.laozhang.ai/v1"
DEFAULT_API_KEY_FALLBACK = "sk-BJpp0aq0N1WFFWdu46Db80D18aD7462c92Ea21C21eB27eBf"


def _ssl_context() -> ssl.SSLContext:
    return ssl._create_unverified_context()


def _http_json(
    url: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout_s: int,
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
            with urllib.request.urlopen(req, context=_ssl_context(), timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            try:
                err_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                err_body = ""
            raise RuntimeError(
                "\n".join(
                    [
                        f"HTTP {e.code} for {url}",
                        "Response body:",
                        err_body[:4000],
                    ]
                )
            ) from e
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(1.0 + attempt * 0.5)
                continue
            raise
    raise RuntimeError(f"HTTP request failed: {last_err}")


def _read_image_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _guess_mime_from_path(path: str) -> str:
    p = path.lower()
    if p.endswith(".png"):
        return "image/png"
    if p.endswith(".webp"):
        return "image/webp"
    if p.endswith(".gif"):
        return "image/gif"
    return "image/jpeg"


def _data_uri_for_image(image_bytes: bytes, mime: str) -> str:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _extract_text_from_chat_response(resp: Dict[str, Any]) -> str:
    # OpenAI-compatible chat.completions
    try:
        choice0 = (resp.get("choices") or [])[0] or {}
        msg = choice0.get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content
    except Exception:
        pass
    return json.dumps(resp, ensure_ascii=False)


def _extract_json_object(text: str) -> Dict[str, Any]:
    # Prefer a fenced ```json ... ``` block, else first {...} object.
    fenced = re.search(r"```json\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
        return json.loads(candidate)
    brace = re.search(r"\{[\s\S]*\}", text)
    if brace:
        return json.loads(brace.group(0))
    return json.loads(text)


def craft_prompt_and_decide(
    api_base: str,
    api_key: str,
    model: str,
    ref_image_bytes: Optional[bytes] = None,
    ref_image_mime: Optional[str] = None,
    extra_instructions: str = "",
) -> Tuple[str, bool, str]:
    url = f"{api_base.rstrip('/')}/chat/completions"

    has_ref = ref_image_bytes is not None and ref_image_mime is not None
    system = (
        "You are a prompt engineer for minimalist ethereal long-exposure motion photography.\n"
        "Use the attached prompt guide as the source of truth.\n\n"
        "Your job:\n"
        + (
            "1) Analyze the reference image (subject, materials, palette, composition, motion potential).\n"
            if has_ref
            else
            "1) No reference image is provided. Craft a prompt purely from the guide and the user's constraints.\n"
        )
        + "2) Produce ONE final image-generation prompt that follows the guide template and includes all critical motion modules.\n"
        + (
            "3) Decide whether to include the reference image in the generation call.\n\n"
            if has_ref
            else
            "3) Set use_reference_image to false because there is no reference image provided.\n\n"
        )
        + "Decision rule:\n"
        + (
            "- use_reference_image = true when the subject's specific identity, texture, palette, or composition should be preserved.\n"
            "- use_reference_image = false when the reference is only inspirational and the prompt alone can achieve the target.\n\n"
            if has_ref
            else
            ""
        )
        + "Output STRICTLY as JSON with keys: prompt (string), use_reference_image (boolean), reasoning (string).\n"
    )

    extra = extra_instructions.strip()
    extra_block = f"\n\nAdditional user constraints:\n{extra}\n" if extra else ""

    user_text = (
        "Prompt guide:\n"
        f"{PROMPT_GUIDE_MD}\n\n"
        + (
            "Now analyze the reference image and produce the JSON output."
            if has_ref
            else
            "Now produce the JSON output based on the guide and constraints."
        )
        + extra_block
    )

    messages: list = [{"role": "system", "content": system}]
    user_content: list = []
    user_content.append({"type": "text", "text": user_text})
    if has_ref:
        user_content.append(
            {"type": "image_url", "image_url": {"url": _data_uri_for_image(ref_image_bytes, ref_image_mime)}}
        )
    messages.append({"role": "user", "content": user_content if has_ref else user_text})

    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            *messages,
        ],
        "temperature": 0.4,
    }

    resp = _http_json(url=url, api_key=api_key, payload=payload, timeout_s=90, retries=1)
    text = _extract_text_from_chat_response(resp)
    obj = _extract_json_object(text)

    prompt = str(obj.get("prompt") or "").strip()
    use_ref = bool(obj.get("use_reference_image"))
    # Text-only mode must never send a reference image.
    if not has_ref:
        use_ref = False
    reasoning = str(obj.get("reasoning") or "").strip()

    if not prompt:
        raise ValueError("Prompt crafting step returned empty prompt.")
    return prompt, use_ref, reasoning


def generate_image(
    api_base: str,
    api_key: str,
    model: str,
    prompt: str,
    size: str,
    ref_image_bytes: Optional[bytes],
    ref_image_mime: Optional[str],
) -> Dict[str, Any]:
    url = f"{api_base.rstrip('/')}/images/generations"
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "size": size,
    }

    # OpenAI-compatible servers vary. Try best-effort: pass reference image when asked.
    if ref_image_bytes is not None and ref_image_mime is not None:
        payload["image"] = _data_uri_for_image(ref_image_bytes, ref_image_mime)

    resp = _http_json(url=url, api_key=api_key, payload=payload, timeout_s=180, retries=1)
    return resp


def _decode_first_image_bytes(image_resp: Dict[str, Any]) -> bytes:
    data = image_resp.get("data") or []
    if not data:
        raise ValueError(f"Image API returned no data: {image_resp}")
    first = data[0] or {}
    # Some providers return b64_json, some return url.
    b64 = first.get("b64_json")
    if isinstance(b64, str) and b64.strip():
        return base64.b64decode(b64)
    url = first.get("url")
    if isinstance(url, str) and url.strip():
        # Download the image.
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, context=_ssl_context(), timeout=180) as resp:
            return resp.read()
    # Some providers may return 'base64' directly
    b64_alt = first.get("base64")
    if isinstance(b64_alt, str) and b64_alt.strip():
        return base64.b64decode(b64_alt)
    raise ValueError(f"Unsupported image response format: {first}")


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def _write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _write_bytes(path: str, b: bytes) -> None:
    with open(path, "wb") as f:
        f.write(b)


def _tiny_sample_png_bytes() -> bytes:
    # 1x1 transparent PNG (some providers reject extremely small images).
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGNgYAAAAAMAASsJTYQAAAAASUVORK5CYII="
    )


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Reference-image prompt workflow -> GPT Image 1.5 (LaoZhang)")
    parser.add_argument("image", nargs="?", help="Path to reference image (jpg/png/webp). If omitted, runs text-only mode.")
    parser.add_argument("--size", default="1024x1024", help="Output size, e.g. 1024x1024 or 1024x1536")
    parser.add_argument("--force-ref", action="store_true", help="Force sending the reference image to the generator")
    parser.add_argument("--no-ref", action="store_true", help="Force NOT sending the reference image to the generator")
    parser.add_argument("--outdir", default="./output", help="Directory to save output")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE, help="API base URL, default LaoZhang /v1 base")
    parser.add_argument("--api-key", default=None, help="API key (overrides env var)")
    parser.add_argument("--vision-model", default="gpt-5.4", help="Decision/crafting model (vision)")
    parser.add_argument("--image-model", default="gpt-image-1.5", help="Image generation model")
    parser.add_argument(
        "--extra",
        default="",
        help="Extra constraints appended to the prompt-crafting step (e.g. 'grid-like structure, weak motion')",
    )
    args = parser.parse_args(argv)

    if args.force_ref and args.no_ref:
        print("Error: cannot set both --force-ref and --no-ref", file=sys.stderr)
        return 2

    api_key = args.api_key or os.environ.get("LAOZHANG_API_KEY") or DEFAULT_API_KEY_FALLBACK
    api_base = args.api_base.rstrip("/")

    if args.image:
        image_path = args.image
        ref_bytes = _read_image_bytes(image_path)
        ref_mime = _guess_mime_from_path(image_path)
        ref_label = os.path.basename(image_path)
    else:
        ref_bytes = None
        ref_mime = None
        ref_label = "none (text-only mode)"

    prompt, use_ref, reasoning = craft_prompt_and_decide(
        api_base=api_base,
        api_key=api_key,
        model=args.vision_model,
        ref_image_bytes=ref_bytes,
        ref_image_mime=ref_mime,
        extra_instructions=args.extra,
    )

    if args.force_ref:
        if ref_bytes is None:
            print("Error: --force-ref requires a reference image path.", file=sys.stderr)
            return 2
        use_ref = True
    if args.no_ref:
        use_ref = False

    image_resp = generate_image(
        api_base=api_base,
        api_key=api_key,
        model=args.image_model,
        prompt=prompt,
        size=args.size,
        ref_image_bytes=ref_bytes if use_ref else None,
        ref_image_mime=ref_mime if use_ref else None,
    )

    img_bytes = _decode_first_image_bytes(image_resp)

    _ensure_dir(args.outdir)
    ts = _timestamp()
    out_img = os.path.join(args.outdir, f"{ts}-gpt-image-1.5.png")
    out_log = os.path.join(args.outdir, f"{ts}-log.txt")

    _write_bytes(out_img, img_bytes)
    _write_text(
        out_log,
        "\n".join(
            [
                f"timestamp: {ts}",
                f"reference: {ref_label}",
                f"api_base: {api_base}",
                f"vision_model: {args.vision_model}",
                f"image_model: {args.image_model}",
                f"size: {args.size}",
                f"use_reference_image: {use_ref}",
                "",
                "reasoning:",
                reasoning,
                "",
                "prompt:",
                prompt,
                "",
                "raw_image_response_keys:",
                ", ".join(sorted(image_resp.keys())),
                "",
                f"output_image: {os.path.abspath(out_img)}",
            ]
        )
        + "\n",
    )

    print(os.path.abspath(out_img))
    print(os.path.abspath(out_log))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

