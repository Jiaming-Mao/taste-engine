"""Profile paths, API configuration, and defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_API_BASE = "https://api.laozhang.ai/v1"
DEFAULT_VISION_MODEL = "gpt-5.4"
DEFAULT_IMAGE_MODEL = "gpt-image-1.5"

PROFILES_DIR = _PROJECT_ROOT / "profiles"
IMPORTS_DIR = _PROJECT_ROOT / "imports"

IMPORT_TIERS = {
    "final": {"card_type": "import-exemplar", "auto_rating": 5},
    "needs-work": {"card_type": "import-partial", "auto_rating": 3},
    "discarded": {"card_type": "import-rejected", "auto_rating": 1},
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"}


@dataclass
class ApiConfig:
    api_base: str = DEFAULT_API_BASE
    api_key: str = ""
    vision_model: str = DEFAULT_VISION_MODEL
    image_model: str = DEFAULT_IMAGE_MODEL

    @classmethod
    def from_env(cls, **overrides: str) -> "ApiConfig":
        cfg = cls(
            api_key=os.environ.get("LAOZHANG_API_KEY", ""),
            api_base=os.environ.get("API_BASE_URL", DEFAULT_API_BASE),
        )
        for k, v in overrides.items():
            if v and hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


@dataclass
class ProfilePaths:
    root: Path
    manifesto: Path = field(init=False)
    modes_dir: Path = field(init=False)
    gallery_cards_dir: Path = field(init=False)
    gallery_images_dir: Path = field(init=False)
    anti_patterns: Path = field(init=False)
    state_file: Path = field(init=False)
    history_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.manifesto = self.root / "manifesto.md"
        self.modes_dir = self.root / "modes"
        self.gallery_cards_dir = self.root / "gallery" / "cards"
        self.gallery_images_dir = self.root / "gallery" / "images"
        self.anti_patterns = self.root / "anti-patterns.md"
        self.state_file = self.root / ".state.yaml"
        self.history_dir = self.root / ".history"

    def ensure_dirs(self) -> None:
        for d in (
            self.root,
            self.modes_dir,
            self.gallery_cards_dir,
            self.gallery_images_dir,
            self.history_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_profile(cls, name: str) -> "ProfilePaths":
        return cls(root=PROFILES_DIR / name)
