"""Gallery card read/write/query logic with YAML serialization."""

from __future__ import annotations

import datetime as _dt
import shutil
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

from .config import ProfilePaths


def _timestamp_id(prefix: str = "gen") -> str:
    return f"{prefix}-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"


def _yaml_dump(data: Any) -> str:
    if yaml is not None:
        return yaml.dump(data, default_flow_style=False, allow_unicode=True, sort_keys=False)
    import json
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


def _yaml_load(text: str) -> Any:
    if yaml is not None:
        return yaml.safe_load(text)
    import json
    return json.loads(text)


def _yaml_load_all(text: str) -> list:
    if yaml is not None:
        return list(yaml.safe_load_all(text))
    import json
    return [json.loads(text)]


@dataclass
class ImageEntry:
    file: str
    role: str = "output"  # output | before | after | exemplar | reference


@dataclass
class GalleryCard:
    id: str
    type: str = "generated"
    mode: Optional[str] = None
    source: Optional[str] = None
    created: str = ""
    images: List[ImageEntry] = field(default_factory=list)
    prompt: Optional[str] = None
    params: Optional[Dict[str, Any]] = None
    rating: Optional[int] = None
    feedback: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    reviewed: bool = False
    batch_label: Optional[str] = None
    notes: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.created:
            self.created = _dt.datetime.now().isoformat(timespec="seconds")

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {}
        d["id"] = self.id
        d["type"] = self.type
        if self.mode:
            d["mode"] = self.mode
        if self.source:
            d["source"] = self.source
        d["created"] = self.created
        d["images"] = [{"file": img.file, "role": img.role} for img in self.images]
        d["prompt"] = self.prompt
        if self.params:
            d["params"] = self.params
        d["rating"] = self.rating
        d["feedback"] = self.feedback
        d["tags"] = self.tags
        d["reviewed"] = self.reviewed
        if self.batch_label:
            d["batch_label"] = self.batch_label
        if self.notes:
            d["notes"] = self.notes
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GalleryCard":
        images_raw = d.get("images") or []
        images = []
        for img in images_raw:
            if isinstance(img, dict):
                images.append(ImageEntry(file=img.get("file", ""), role=img.get("role", "output")))
            elif isinstance(img, str):
                images.append(ImageEntry(file=img))
        return cls(
            id=d.get("id", _timestamp_id()),
            type=d.get("type", "generated"),
            mode=d.get("mode"),
            source=d.get("source"),
            created=d.get("created", ""),
            images=images,
            prompt=d.get("prompt"),
            params=d.get("params"),
            rating=d.get("rating"),
            feedback=d.get("feedback"),
            tags=d.get("tags") or [],
            reviewed=d.get("reviewed", False),
            batch_label=d.get("batch_label"),
            notes=d.get("notes"),
        )


def save_card(card: GalleryCard, paths: ProfilePaths) -> Path:
    """Write a gallery card to disk as YAML. Returns the file path."""
    paths.gallery_cards_dir.mkdir(parents=True, exist_ok=True)
    safe_id = card.id.replace("/", "-").replace("\\", "-")
    fpath = paths.gallery_cards_dir / f"{safe_id}.yaml"
    fpath.write_text(_yaml_dump(card.to_dict()), encoding="utf-8")
    return fpath


def load_card(path: Path) -> GalleryCard:
    """Load a single gallery card from a YAML file."""
    text = path.read_text(encoding="utf-8")
    d = _yaml_load(text)
    if not isinstance(d, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(d)}")
    return GalleryCard.from_dict(d)


def load_all_cards(paths: ProfilePaths) -> List[GalleryCard]:
    """Load every gallery card in the profile, sorted by creation date descending."""
    cards_dir = paths.gallery_cards_dir
    if not cards_dir.exists():
        return []
    cards: List[GalleryCard] = []
    for f in cards_dir.iterdir():
        if f.suffix in (".yaml", ".yml", ".json"):
            try:
                cards.append(load_card(f))
            except Exception:
                continue
    cards.sort(key=lambda c: c.created, reverse=True)
    return cards


def query_cards(
    cards: Sequence[GalleryCard],
    *,
    mode: Optional[str] = None,
    card_type: Optional[str] = None,
    min_rating: Optional[int] = None,
    max_rating: Optional[int] = None,
    reviewed_only: bool = False,
    unreviewed_only: bool = False,
    tags: Optional[List[str]] = None,
    limit: Optional[int] = None,
) -> List[GalleryCard]:
    """Filter and return matching cards."""
    result: List[GalleryCard] = []
    for c in cards:
        if mode and c.mode != mode:
            continue
        if card_type and c.type != card_type:
            continue
        if min_rating is not None and (c.rating is None or c.rating < min_rating):
            continue
        if max_rating is not None and (c.rating is None or c.rating > max_rating):
            continue
        if reviewed_only and not c.reviewed:
            continue
        if unreviewed_only and c.reviewed:
            continue
        if tags and not set(tags).issubset(set(c.tags)):
            continue
        result.append(c)
    if limit:
        result = result[:limit]
    return result


def top_exemplars(
    cards: Sequence[GalleryCard],
    mode: Optional[str] = None,
    n: int = 5,
) -> List[GalleryCard]:
    """Return the highest-rated cards, optionally filtered by mode."""
    rated = [c for c in cards if c.rating is not None]
    if mode:
        rated = [c for c in rated if c.mode == mode]
    rated.sort(key=lambda c: (c.rating or 0, c.created), reverse=True)
    return rated[:n]


def recent_feedback(
    cards: Sequence[GalleryCard],
    n: int = 5,
) -> List[GalleryCard]:
    """Return the N most recently reviewed cards that have feedback."""
    with_fb = [c for c in cards if c.reviewed and c.feedback]
    with_fb.sort(key=lambda c: c.created, reverse=True)
    return with_fb[:n]


def copy_image_to_gallery(src: Path, paths: ProfilePaths, filename: Optional[str] = None) -> str:
    """Copy an image file into the gallery images dir. Returns the stored filename."""
    paths.gallery_images_dir.mkdir(parents=True, exist_ok=True)
    dest_name = filename or src.name
    dest = paths.gallery_images_dir / dest_name

    counter = 1
    while dest.exists():
        stem = src.stem if not filename else Path(filename).stem
        suffix = src.suffix if not filename else Path(filename).suffix
        dest = paths.gallery_images_dir / f"{stem}-{counter}{suffix}"
        dest_name = dest.name
        counter += 1

    shutil.copy2(src, dest)
    return dest_name
