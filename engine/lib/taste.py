"""Reads manifesto, modes, exemplars, anti-patterns, and recent feedback
into a unified prompt context for the generation engine."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

from .config import ProfilePaths
from .gallery import GalleryCard, load_all_cards, top_exemplars, recent_feedback


def _read_if_exists(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return ""


def _card_summary(card: GalleryCard) -> str:
    """Produce a compact text summary of a gallery card for few-shot context."""
    parts: list[str] = []
    parts.append(f"[{card.id}] rating={card.rating}/5")
    if card.mode:
        parts.append(f"mode={card.mode}")
    if card.source:
        parts.append(f"source={card.source}")
    header = " | ".join(parts)

    lines = [header]
    if card.prompt:
        prompt_preview = card.prompt[:300]
        if len(card.prompt) > 300:
            prompt_preview += "..."
        lines.append(f"  prompt: {prompt_preview}")
    if card.feedback:
        lines.append(f"  feedback: {card.feedback}")
    if card.notes:
        lines.append(f"  notes: {card.notes}")
    return "\n".join(lines)


def available_modes(paths: ProfilePaths) -> List[str]:
    """Return names (without .md) of all mode files in the profile."""
    if not paths.modes_dir.exists():
        return []
    return sorted(
        p.stem for p in paths.modes_dir.iterdir() if p.suffix == ".md"
    )


def assemble_context(
    paths: ProfilePaths,
    mode: Optional[str] = None,
    extra_instructions: str = "",
    exemplar_count: int = 5,
    recent_feedback_count: int = 5,
) -> str:
    """Build the full taste context string for the prompt-crafting LLM.

    Reads:
      1. manifesto.md
      2. modes/<mode>.md (if mode specified)
      3. Top-rated gallery cards as few-shot exemplars
      4. anti-patterns.md
      5. Recent reviewed cards with feedback (Tier 1 immediate signal)
      6. Extra user instructions
    """
    sections: list[str] = []

    # 1. Manifesto
    manifesto = _read_if_exists(paths.manifesto)
    if manifesto:
        sections.append(f"# Taste Manifesto\n\n{manifesto}")
    else:
        sections.append("# Taste Manifesto\n\n(No manifesto defined yet. Generate based on general best practices.)")

    # 2. Mode-specific guide
    if mode:
        mode_path = paths.modes_dir / f"{mode}.md"
        mode_text = _read_if_exists(mode_path)
        if mode_text:
            sections.append(f"# Active Mode: {mode}\n\n{mode_text}")
        else:
            sections.append(f"# Active Mode: {mode}\n\n(No mode guide found for '{mode}'. Use manifesto as primary reference.)")

    # 3. Exemplars from gallery
    all_cards = load_all_cards(paths)
    exemplars = top_exemplars(all_cards, mode=mode, n=exemplar_count)
    if exemplars:
        ex_lines = [_card_summary(c) for c in exemplars]
        sections.append(
            "# Top-Rated Exemplars\n\n"
            "These past generations scored highest. Match their quality and style.\n\n"
            + "\n\n".join(ex_lines)
        )

    # 4. Anti-patterns
    anti = _read_if_exists(paths.anti_patterns)
    if anti:
        sections.append(f"# Anti-Patterns (Avoid These)\n\n{anti}")

    # 5. Recent feedback (Tier 1 — immediate signal)
    recent_fb = recent_feedback(all_cards, n=recent_feedback_count)
    if recent_fb:
        fb_lines = [_card_summary(c) for c in recent_fb]
        sections.append(
            "# Recent Feedback\n\n"
            "Recent reviewer notes — adjust for these signals.\n\n"
            + "\n\n".join(fb_lines)
        )

    # 6. Extra instructions
    if extra_instructions.strip():
        sections.append(f"# Additional Instructions\n\n{extra_instructions.strip()}")

    return "\n\n---\n\n".join(sections)
