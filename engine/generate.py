"""Core generation pipeline: reads taste profile, crafts prompts, generates
images, and records gallery cards automatically.

Usage:
    python -m engine.generate --profile form-product --mode botanical-motion
    python -m engine.generate --profile form-product --mode architectural-light --ref photo.png
    python -m engine.generate --profile form-product --batch 5
    python -m engine.generate --profile form-product --init
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

from engine.lib.api import (
    data_uri,
    decode_image_bytes,
    extract_chat_text,
    extract_json_object,
    guess_mime,
    http_json,
    read_image_bytes,
)
from engine.lib.config import ApiConfig, ProfilePaths, PROFILES_DIR
from engine.lib.gallery import GalleryCard, ImageEntry, save_card
from engine.lib.taste import assemble_context, available_modes


def _init_profile(name: str) -> None:
    """Copy the _template profile to create a new named profile."""
    template = PROFILES_DIR / "_template"
    target = ProfilePaths.for_profile(name)

    if target.root.exists():
        print(f"Profile '{name}' already exists at {target.root}")
        return

    if template.exists():
        shutil.copytree(template, target.root)
        print(f"Created profile '{name}' from template at {target.root}")
    else:
        target.ensure_dirs()
        target.manifesto.write_text(
            "# Taste Manifesto\n\n"
            "This is a new taste profile. Feed it reference images and run "
            "the generate -> review -> refine cycle to build taste.\n",
            encoding="utf-8",
        )
        target.anti_patterns.write_text(
            "# Anti-Patterns\n\n"
            "(No anti-patterns recorded yet.)\n",
            encoding="utf-8",
        )
        print(f"Created blank profile '{name}' at {target.root}")


def craft_prompt(
    api_cfg: ApiConfig,
    taste_context: str,
    ref_image_bytes: Optional[bytes] = None,
    ref_image_mime: Optional[str] = None,
    batch_index: int = 0,
    batch_total: int = 1,
) -> Tuple[str, bool, str]:
    """Call the vision model to craft an image-generation prompt from taste context."""
    url = f"{api_cfg.api_base.rstrip('/')}/chat/completions"
    has_ref = ref_image_bytes is not None and ref_image_mime is not None

    variation_note = ""
    if batch_total > 1:
        variation_note = (
            f"\n\nThis is variation {batch_index + 1} of {batch_total}. "
            "Create a DISTINCT prompt that differs in subject, composition, or palette "
            "from other variations while staying within the taste space. "
            "Do not repeat the same subject or framing."
        )

    system = (
        "You are a prompt engineer for tasteful, high-end image generation.\n"
        "Use the attached taste context as your source of truth for style, palette, "
        "composition, and aesthetic principles.\n\n"
        "Your job:\n"
        + (
            "1) Analyze the reference image (subject, materials, palette, composition, motion potential).\n"
            if has_ref
            else "1) No reference image is provided. Craft a prompt purely from the taste context.\n"
        )
        + "2) Produce ONE final image-generation prompt that follows the taste manifesto and mode guide.\n"
        + (
            "3) Decide whether to include the reference image in the generation call.\n\n"
            "Decision rule:\n"
            "- use_reference_image = true when the subject's specific identity, texture, palette, "
            "or composition should be preserved.\n"
            "- use_reference_image = false when the reference is only inspirational.\n\n"
            if has_ref
            else "3) Set use_reference_image to false because there is no reference image.\n\n"
        )
        + "Output STRICTLY as JSON with keys: prompt (string), use_reference_image (boolean), reasoning (string)."
        + variation_note
    )

    user_text = f"Taste context:\n\n{taste_context}"
    if has_ref:
        user_text += "\n\nNow analyze the reference image and produce the JSON output."
    else:
        user_text += "\n\nNow produce the JSON output based on the taste context."

    messages: list = [{"role": "system", "content": system}]
    if has_ref:
        user_content: list = [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {"url": data_uri(ref_image_bytes, ref_image_mime)}},
        ]
        messages.append({"role": "user", "content": user_content})
    else:
        messages.append({"role": "user", "content": user_text})

    payload: Dict[str, Any] = {
        "model": api_cfg.vision_model,
        "messages": messages,
        "temperature": 0.6 if batch_total > 1 else 0.4,
    }

    resp = http_json(url=url, api_key=api_cfg.api_key, payload=payload, timeout_s=90, retries=1)
    text = extract_chat_text(resp)
    obj = extract_json_object(text)

    prompt = str(obj.get("prompt") or "").strip()
    use_ref = bool(obj.get("use_reference_image")) if has_ref else False
    reasoning = str(obj.get("reasoning") or "").strip()

    if not prompt:
        raise ValueError("Prompt crafting step returned empty prompt.")
    return prompt, use_ref, reasoning


def generate_image(
    api_cfg: ApiConfig,
    prompt: str,
    size: str,
    ref_image_bytes: Optional[bytes] = None,
    ref_image_mime: Optional[str] = None,
) -> Dict[str, Any]:
    """Call the image generation API."""
    url = f"{api_cfg.api_base.rstrip('/')}/images/generations"
    payload: Dict[str, Any] = {
        "model": api_cfg.image_model,
        "prompt": prompt,
        "size": size,
    }
    if ref_image_bytes is not None and ref_image_mime is not None:
        payload["image"] = data_uri(ref_image_bytes, ref_image_mime)

    return http_json(url=url, api_key=api_cfg.api_key, payload=payload, timeout_s=180, retries=1)


def run_single(
    api_cfg: ApiConfig,
    paths: ProfilePaths,
    mode: Optional[str],
    size: str,
    ref_path: Optional[str],
    extra: str,
    force_ref: bool,
    no_ref: bool,
    batch_index: int = 0,
    batch_total: int = 1,
) -> Path:
    """Execute one generation cycle: craft prompt -> generate image -> save card."""
    # Read reference image if provided
    ref_bytes: Optional[bytes] = None
    ref_mime: Optional[str] = None
    if ref_path:
        ref_bytes = read_image_bytes(ref_path)
        ref_mime = guess_mime(ref_path)

    # Assemble taste context
    taste_context = assemble_context(
        paths, mode=mode, extra_instructions=extra
    )

    # Craft prompt
    prompt, use_ref, reasoning = craft_prompt(
        api_cfg,
        taste_context,
        ref_image_bytes=ref_bytes,
        ref_image_mime=ref_mime,
        batch_index=batch_index,
        batch_total=batch_total,
    )

    # Apply overrides
    if force_ref:
        if ref_bytes is None:
            raise ValueError("--force-ref requires a reference image path.")
        use_ref = True
    if no_ref:
        use_ref = False

    # Generate
    image_resp = generate_image(
        api_cfg,
        prompt=prompt,
        size=size,
        ref_image_bytes=ref_bytes if use_ref else None,
        ref_image_mime=ref_mime if use_ref else None,
    )
    img_bytes = decode_image_bytes(image_resp)

    # Save outputs
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    img_filename = f"{ts}-{api_cfg.image_model}.png"
    paths.gallery_images_dir.mkdir(parents=True, exist_ok=True)
    img_path = paths.gallery_images_dir / img_filename
    img_path.write_bytes(img_bytes)

    # Create gallery card
    card = GalleryCard(
        id=f"gen-{ts}",
        type="generated",
        mode=mode,
        source=api_cfg.image_model,
        images=[ImageEntry(file=img_filename, role="output")],
        prompt=prompt,
        params={
            "model": api_cfg.image_model,
            "vision_model": api_cfg.vision_model,
            "size": size,
            "use_reference": use_ref,
            "reference_file": os.path.basename(ref_path) if ref_path and use_ref else None,
        },
        notes=f"reasoning: {reasoning}",
    )
    card_path = save_card(card, paths)

    print(f"  Image: {img_path}")
    print(f"  Card:  {card_path}")
    return img_path


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Taste-aware image generation engine"
    )
    parser.add_argument("--profile", required=True, help="Profile name (e.g. form-product)")
    parser.add_argument("--mode", default=None, help="Aesthetic mode (e.g. botanical-motion)")
    parser.add_argument("--ref", default=None, help="Path to reference image")
    parser.add_argument("--size", default="1024x1024", help="Output size (e.g. 1024x1024, 1536x1024)")
    parser.add_argument("--batch", type=int, default=1, help="Number of variations to generate")
    parser.add_argument("--extra", default="", help="Extra instructions for prompt crafting")
    parser.add_argument("--force-ref", action="store_true", help="Force using reference image")
    parser.add_argument("--no-ref", action="store_true", help="Force NOT using reference image")
    parser.add_argument("--init", action="store_true", help="Initialize a new profile from template")
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--vision-model", default=None)
    parser.add_argument("--image-model", default=None)
    args = parser.parse_args(argv)

    if args.init:
        _init_profile(args.profile)
        return 0

    if args.force_ref and args.no_ref:
        print("Error: cannot set both --force-ref and --no-ref", file=sys.stderr)
        return 2

    paths = ProfilePaths.for_profile(args.profile)
    if not paths.root.exists():
        print(f"Error: profile '{args.profile}' not found at {paths.root}", file=sys.stderr)
        print(f"Run: python -m engine.generate --profile {args.profile} --init", file=sys.stderr)
        return 1

    api_cfg = ApiConfig.from_env(
        **{k: v for k, v in {
            "api_base": args.api_base,
            "api_key": args.api_key,
            "vision_model": args.vision_model,
            "image_model": args.image_model,
        }.items() if v}
    )

    if not api_cfg.api_key:
        print("Error: set LAOZHANG_API_KEY env var or pass --api-key", file=sys.stderr)
        return 1

    if args.mode:
        modes = available_modes(paths)
        if modes and args.mode not in modes:
            print(f"Warning: mode '{args.mode}' not found. Available: {', '.join(modes)}", file=sys.stderr)

    batch = max(1, args.batch)
    print(f"Generating {batch} image(s) for profile '{args.profile}'"
          + (f" mode='{args.mode}'" if args.mode else "")
          + f" size={args.size}")

    for i in range(batch):
        if batch > 1:
            print(f"\n--- Variation {i + 1}/{batch} ---")
        try:
            run_single(
                api_cfg=api_cfg,
                paths=paths,
                mode=args.mode,
                size=args.size,
                ref_path=args.ref,
                extra=args.extra,
                force_ref=args.force_ref,
                no_ref=args.no_ref,
                batch_index=i,
                batch_total=batch,
            )
        except Exception as e:
            print(f"Error on variation {i + 1}: {e}", file=sys.stderr)
            if batch == 1:
                return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
