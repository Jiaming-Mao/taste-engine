"""Processes the three-tier import folders into gallery cards.

Supports three prompt-attachment methods:
  A) manifest.yaml  — bulk mapping of filenames to prompts
  B) <filename>.yaml — sidecar metadata per image
  C) subfolder with prompt.txt — batch grouping (ideal for before/after pairs)

Resolution priority: manifest -> sidecar -> batch prompt.txt -> no metadata

Usage:
    python -m engine.ingest --profile form-product
    python -m engine.ingest --profile form-product --tier final
    python -m engine.ingest --profile form-product --dry-run
"""

from __future__ import annotations

import argparse
import datetime as _dt
import fnmatch
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from engine.lib.config import IMAGE_EXTENSIONS, IMPORTS_DIR, IMPORT_TIERS, ProfilePaths
from engine.lib.gallery import GalleryCard, ImageEntry, copy_image_to_gallery, save_card

try:
    import yaml as _yaml
except ImportError:
    _yaml = None  # type: ignore[assignment]


def _yaml_load(text: str) -> Any:
    if _yaml is not None:
        return _yaml.safe_load(text)
    import json
    return json.loads(text)


def _is_image(p: Path) -> bool:
    return p.suffix.lower() in IMAGE_EXTENSIONS


def _timestamp_id(prefix: str = "imp") -> str:
    return f"{prefix}-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"


# ── Method A: manifest.yaml ──────────────────────────────────────────────

def _load_manifest(tier_dir: Path) -> List[Dict[str, Any]]:
    """Load manifest.yaml from a tier directory. Returns list of entry dicts."""
    manifest_path = tier_dir / "manifest.yaml"
    if not manifest_path.exists():
        manifest_path = tier_dir / "manifest.yml"
    if not manifest_path.exists():
        return []
    text = manifest_path.read_text(encoding="utf-8")
    data = _yaml_load(text)
    if isinstance(data, list):
        return data
    return []


def _match_manifest_entry(
    filename: str, manifest: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Find the first manifest entry whose 'images' pattern matches filename."""
    for entry in manifest:
        patterns = entry.get("images", [])
        if isinstance(patterns, str):
            patterns = [patterns]
        for pattern in patterns:
            if fnmatch.fnmatch(filename, pattern):
                return entry
    return None


# ── Method B: sidecar .yaml ──────────────────────────────────────────────

def _load_sidecar(image_path: Path) -> Optional[Dict[str, Any]]:
    """Check for a <name>.yaml sidecar next to the image."""
    for ext in (".yaml", ".yml"):
        sidecar = image_path.with_suffix(ext)
        if sidecar.exists():
            text = sidecar.read_text(encoding="utf-8")
            data = _yaml_load(text)
            if isinstance(data, dict):
                return data
    return None


# ── Method C: batch folder with prompt.txt ────────────────────────────────

def _load_prompt_txt(folder: Path) -> Optional[str]:
    """Read prompt.txt from a folder, if it exists."""
    for name in ("prompt.txt", "prompt.md"):
        p = folder / name
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    return None


# ── Ingestion logic ──────────────────────────────────────────────────────

def _ingest_loose_image(
    image_path: Path,
    tier_dir: Path,
    tier_info: Dict[str, Any],
    manifest: List[Dict[str, Any]],
    paths: ProfilePaths,
    dry_run: bool,
) -> Optional[GalleryCard]:
    """Ingest a single image file at the tier root (not in a subfolder)."""
    # Priority 1: manifest
    meta = _match_manifest_entry(image_path.name, manifest)
    source_label = "manifest"

    # Priority 2: sidecar
    if meta is None:
        meta = _load_sidecar(image_path)
        source_label = "sidecar"

    # Priority 3: no metadata
    if meta is None:
        meta = {}
        source_label = "none"

    prompt = meta.get("prompt")
    source = meta.get("source")
    notes = meta.get("notes")
    reference_file = meta.get("reference")
    tags = meta.get("tags") or []

    card_id = _timestamp_id("imp")

    if not dry_run:
        stored_name = copy_image_to_gallery(image_path, paths)
    else:
        stored_name = image_path.name

    images = [ImageEntry(file=stored_name, role="exemplar")]

    if reference_file and not dry_run:
        ref_src = image_path.parent / reference_file
        if ref_src.exists():
            ref_stored = copy_image_to_gallery(ref_src, paths)
            images.append(ImageEntry(file=ref_stored, role="reference"))

    card = GalleryCard(
        id=card_id,
        type=tier_info["card_type"],
        source=source,
        images=images,
        prompt=prompt,
        rating=tier_info["auto_rating"],
        tags=tags,
        reviewed=True,
        notes=notes,
    )

    if not dry_run:
        save_card(card, paths)

    return card


def _ingest_batch_folder(
    folder: Path,
    tier_info: Dict[str, Any],
    manifest: List[Dict[str, Any]],
    paths: ProfilePaths,
    dry_run: bool,
) -> Optional[GalleryCard]:
    """Ingest a subfolder as a batch (before/after pair or grouped images)."""
    image_files = sorted(f for f in folder.iterdir() if f.is_file() and _is_image(f))
    if not image_files:
        return None

    # Try manifest first for any image in the folder
    meta: Optional[Dict[str, Any]] = None
    for img in image_files:
        meta = _match_manifest_entry(img.name, manifest)
        if meta:
            break

    prompt_txt = _load_prompt_txt(folder)

    if meta is None:
        meta = {}
    if prompt_txt and not meta.get("prompt"):
        meta["prompt"] = prompt_txt

    prompt = meta.get("prompt")
    source = meta.get("source")
    notes = meta.get("notes")
    tags = meta.get("tags") or []

    card_id = _timestamp_id("imp")
    images: list[ImageEntry] = []

    for img in image_files:
        role = _guess_role(img.name)
        if not dry_run:
            stored = copy_image_to_gallery(img, paths)
        else:
            stored = img.name
        images.append(ImageEntry(file=stored, role=role))

    card = GalleryCard(
        id=card_id,
        type=tier_info["card_type"],
        source=source,
        images=images,
        prompt=prompt,
        rating=tier_info["auto_rating"],
        tags=tags,
        reviewed=True,
        batch_label=folder.name,
        notes=notes,
    )

    if not dry_run:
        save_card(card, paths)

    return card


def _guess_role(filename: str) -> str:
    """Infer image role from filename patterns."""
    lower = filename.lower()
    if "before" in lower:
        return "before"
    if "after" in lower:
        return "after"
    if "ref" in lower:
        return "reference"
    return "exemplar"


def _archive_processed(item: Path, tier_dir: Path) -> None:
    """Move a processed file or folder to .ingested/ archive."""
    archive = tier_dir / ".ingested"
    archive.mkdir(exist_ok=True)
    dest = archive / item.name
    counter = 1
    while dest.exists():
        if item.is_dir():
            dest = archive / f"{item.name}-{counter}"
        else:
            dest = archive / f"{item.stem}-{counter}{item.suffix}"
        counter += 1
    shutil.move(str(item), str(dest))


def ingest_tier(
    tier_name: str,
    paths: ProfilePaths,
    dry_run: bool = False,
) -> List[GalleryCard]:
    """Process all images in one import tier folder."""
    tier_dir = IMPORTS_DIR / tier_name
    if not tier_dir.exists():
        return []

    tier_info = IMPORT_TIERS.get(tier_name)
    if not tier_info:
        print(f"  Warning: unknown tier '{tier_name}', skipping", file=sys.stderr)
        return []

    manifest = _load_manifest(tier_dir)
    cards: List[GalleryCard] = []
    processed_items: List[Path] = []

    skip_names = {"manifest.yaml", "manifest.yml", ".ingested", ".DS_Store"}

    # Process subfolders (batch groups)
    for item in sorted(tier_dir.iterdir()):
        if item.name in skip_names or item.name.startswith("."):
            continue
        if item.is_dir():
            card = _ingest_batch_folder(item, tier_info, manifest, paths, dry_run)
            if card:
                cards.append(card)
                processed_items.append(item)
                print(f"  Batch '{item.name}': {len(card.images)} image(s)")

    # Process loose image files
    for item in sorted(tier_dir.iterdir()):
        if item.name in skip_names or item.name.startswith("."):
            continue
        if item.is_file() and _is_image(item):
            card = _ingest_loose_image(item, tier_dir, tier_info, manifest, paths, dry_run)
            if card:
                cards.append(card)
                processed_items.append(item)
                print(f"  Image '{item.name}'")

    # Archive processed items
    if not dry_run:
        for item in processed_items:
            _archive_processed(item, tier_dir)
        # Archive sidecars for processed images
        for item in processed_items:
            if item.is_file():
                for ext in (".yaml", ".yml"):
                    sidecar = item.with_suffix(ext)
                    if sidecar.exists():
                        _archive_processed(sidecar, tier_dir)

    return cards


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest import images into gallery")
    parser.add_argument("--profile", required=True, help="Profile name")
    parser.add_argument("--tier", default=None, help="Only process this tier (final, needs-work, discarded)")
    parser.add_argument("--dry-run", action="store_true", help="Preview what would be ingested")
    args = parser.parse_args(argv)

    paths = ProfilePaths.for_profile(args.profile)
    if not paths.root.exists():
        print(f"Error: profile '{args.profile}' not found at {paths.root}", file=sys.stderr)
        return 1

    tiers = [args.tier] if args.tier else list(IMPORT_TIERS.keys())
    total = 0

    for tier_name in tiers:
        tier_dir = IMPORTS_DIR / tier_name
        if not tier_dir.exists():
            continue
        print(f"\n[{tier_name}] scanning {tier_dir}/")
        cards = ingest_tier(tier_name, paths, dry_run=args.dry_run)
        total += len(cards)
        if not cards:
            print("  (no images to ingest)")

    action = "Would ingest" if args.dry_run else "Ingested"
    print(f"\n{action} {total} card(s) into profile '{args.profile}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
