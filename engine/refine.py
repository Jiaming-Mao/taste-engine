"""Refinement engine: reads all gallery feedback, rewrites manifesto,
mode files, and anti-patterns to crystallize learned taste patterns.

Versioning: before overwriting, saves previous versions to .history/.

Usage:
    python -m engine.refine --profile form-product
    python -m engine.refine --profile form-product --dry-run
    python -m engine.refine --profile form-product --status
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from engine.lib.api import extract_chat_text, extract_json_object, http_json
from engine.lib.config import ApiConfig, ProfilePaths
from engine.lib.gallery import GalleryCard, load_all_cards, query_cards
from engine.lib.taste import _read_if_exists, available_modes

try:
    import yaml as _yaml
except ImportError:
    _yaml = None  # type: ignore[assignment]


def _yaml_load(text: str) -> Any:
    if _yaml is not None:
        return _yaml.safe_load(text)
    import json
    return json.loads(text)


def _yaml_dump(data: Any) -> str:
    if _yaml is not None:
        return _yaml.dump(data, default_flow_style=False, allow_unicode=True, sort_keys=False)
    import json
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


def _save_history(path: Path, history_dir: Path) -> None:
    """Save a timestamped backup of a file before overwriting."""
    if not path.exists():
        return
    history_dir.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = history_dir / f"{path.stem}-{ts}{path.suffix}"
    dest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")


def _compute_stats(cards: List[GalleryCard]) -> Dict[str, Any]:
    """Compute summary statistics from gallery cards."""
    total = len(cards)
    reviewed = [c for c in cards if c.reviewed]
    rated = [c for c in cards if c.rating is not None]

    rating_dist = Counter(c.rating for c in rated)
    avg_rating = sum(c.rating for c in rated) / len(rated) if rated else 0.0

    mode_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"count": 0, "ratings": [], "feedback": []})
    for c in cards:
        mode_key = c.mode or "unspecified"
        mode_stats[mode_key]["count"] += 1
        if c.rating is not None:
            mode_stats[mode_key]["ratings"].append(c.rating)
        if c.feedback:
            mode_stats[mode_key]["feedback"].append(c.feedback)

    for k, v in mode_stats.items():
        ratings = v["ratings"]
        v["avg_rating"] = sum(ratings) / len(ratings) if ratings else None
        v["rating_count"] = len(ratings)

    type_dist = Counter(c.type for c in cards)

    return {
        "total_cards": total,
        "reviewed_count": len(reviewed),
        "rated_count": len(rated),
        "average_rating": round(avg_rating, 2),
        "rating_distribution": dict(rating_dist),
        "mode_stats": dict(mode_stats),
        "type_distribution": dict(type_dist),
    }


def _build_refinement_prompt(
    paths: ProfilePaths,
    cards: List[GalleryCard],
    stats: Dict[str, Any],
) -> str:
    """Build the prompt for the LLM to rewrite taste documents."""
    current_manifesto = _read_if_exists(paths.manifesto)
    current_anti = _read_if_exists(paths.anti_patterns)
    modes = available_modes(paths)
    mode_texts: Dict[str, str] = {}
    for m in modes:
        mode_texts[m] = _read_if_exists(paths.modes_dir / f"{m}.md")

    # Collect all feedback and exemplars
    high_rated = [c for c in cards if c.rating is not None and c.rating >= 4]
    low_rated = [c for c in cards if c.rating is not None and c.rating <= 2]
    with_feedback = [c for c in cards if c.feedback]

    def _card_block(c: GalleryCard) -> str:
        parts = [f"[{c.id}] rating={c.rating} mode={c.mode or 'none'} type={c.type}"]
        if c.prompt:
            parts.append(f"  prompt: {c.prompt[:200]}")
        if c.feedback:
            parts.append(f"  feedback: {c.feedback}")
        if c.notes:
            parts.append(f"  notes: {c.notes}")
        return "\n".join(parts)

    sections = []

    sections.append(
        "# Current Manifesto\n\n"
        + (current_manifesto or "(empty)")
    )

    if mode_texts:
        mode_section = "# Current Mode Files\n\n"
        for m, text in mode_texts.items():
            mode_section += f"## Mode: {m}\n\n{text or '(empty)'}\n\n"
        sections.append(mode_section)

    sections.append(
        "# Current Anti-Patterns\n\n"
        + (current_anti or "(empty)")
    )

    sections.append(
        f"# Gallery Statistics\n\n"
        f"Total cards: {stats['total_cards']}\n"
        f"Reviewed: {stats['reviewed_count']}\n"
        f"Average rating: {stats['average_rating']}\n"
        f"Rating distribution: {stats['rating_distribution']}\n"
    )

    if high_rated:
        blocks = [_card_block(c) for c in high_rated[:15]]
        sections.append("# High-Rated Cards (4-5)\n\n" + "\n\n".join(blocks))

    if low_rated:
        blocks = [_card_block(c) for c in low_rated[:15]]
        sections.append("# Low-Rated Cards (1-2)\n\n" + "\n\n".join(blocks))

    if with_feedback:
        blocks = [_card_block(c) for c in with_feedback[:20]]
        sections.append("# Cards With Feedback\n\n" + "\n\n".join(blocks))

    evidence = "\n\n---\n\n".join(sections)

    mode_list = ", ".join(modes) if modes else "(none defined yet)"

    prompt = f"""You are a taste refinement engine. Your job is to analyze all gallery evidence
and rewrite the taste profile documents to be more specific and effective.

EVIDENCE:
{evidence}

YOUR TASK:
Analyze the patterns across all ratings and feedback. Identify:
- What consistently scores high (and why)
- What consistently scores low (and why)
- Recurring feedback themes
- Gaps in the current manifesto or mode guides

Then produce updated versions of ALL taste documents.

CURRENT MODES: {mode_list}

OUTPUT FORMAT — respond with a JSON object containing these keys:
- "manifesto": the full rewritten manifesto.md content (markdown string)
- "modes": an object mapping mode name -> full rewritten mode file content
  (include ALL current modes; you may suggest new modes if the evidence supports them)
- "anti_patterns": the full rewritten anti-patterns.md content
- "changelog": a brief summary of what changed and why (2-5 bullet points)

RULES:
- Preserve what works. Don't throw away effective principles just to rewrite.
- Be SPECIFIC. Replace vague guidance with concrete patterns learned from the evidence.
- When prompts scored high, extract the specific vocabulary and structures that worked.
- When feedback says "too X", add that to anti-patterns and adjust the manifesto.
- Keep the documents concise and actionable — not academic.
- Mode files should contain mode-specific vocabulary, palette guidance, prompt templates,
  and concrete examples of what works.
"""
    return prompt


def _load_state(paths: ProfilePaths) -> Dict[str, Any]:
    if paths.state_file.exists():
        text = paths.state_file.read_text(encoding="utf-8")
        return _yaml_load(text) or {}
    return {}


def _save_state(paths: ProfilePaths, state: Dict[str, Any]) -> None:
    paths.state_file.write_text(_yaml_dump(state), encoding="utf-8")


def print_status(paths: ProfilePaths) -> None:
    """Print refinement status: card count, last refinement, etc."""
    cards = load_all_cards(paths)
    stats = _compute_stats(cards)
    state = _load_state(paths)
    last_count = state.get("last_refinement_card_count", 0)
    last_time = state.get("last_refinement_time", "never")
    reviewed_count = stats["reviewed_count"]
    new_since = reviewed_count - last_count

    print(f"Profile: {paths.root.name}")
    print(f"Total cards: {stats['total_cards']}")
    print(f"Reviewed: {reviewed_count}")
    print(f"Average rating: {stats['average_rating']}")
    print(f"Rating distribution: {stats['rating_distribution']}")
    print(f"Last refinement: {last_time} ({last_count} reviewed cards at that time)")
    print(f"New reviews since last refinement: {new_since}")
    if new_since >= 8:
        print(f"\nRecommendation: run refinement (≥8 new reviews since last run)")
    print(f"\nModes: {', '.join(available_modes(paths)) or '(none)'}")


def refine(
    paths: ProfilePaths,
    api_cfg: ApiConfig,
    dry_run: bool = False,
) -> bool:
    """Run the full refinement cycle."""
    cards = load_all_cards(paths)
    reviewed = [c for c in cards if c.reviewed]

    if len(reviewed) < 3:
        print("Not enough reviewed cards to refine (need at least 3).")
        return False

    stats = _compute_stats(cards)
    prompt = _build_refinement_prompt(paths, cards, stats)

    print("Calling LLM for taste refinement...")
    url = f"{api_cfg.api_base.rstrip('/')}/chat/completions"
    payload = {
        "model": api_cfg.vision_model,
        "messages": [
            {"role": "system", "content": "You are a taste refinement engine that analyzes image generation feedback and rewrites style guides to be more effective."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
    }

    resp = http_json(url=url, api_key=api_cfg.api_key, payload=payload, timeout_s=120, retries=1)
    text = extract_chat_text(resp)

    try:
        result = extract_json_object(text)
    except Exception as e:
        print(f"Error parsing LLM response: {e}", file=sys.stderr)
        print(f"Raw response:\n{text[:2000]}", file=sys.stderr)
        return False

    new_manifesto = result.get("manifesto", "")
    new_modes = result.get("modes", {})
    new_anti = result.get("anti_patterns", "")
    changelog = result.get("changelog", "")

    if dry_run:
        print("\n=== DRY RUN — would write: ===\n")
        print(f"--- manifesto.md ({len(new_manifesto)} chars) ---")
        print(new_manifesto[:500] + "..." if len(new_manifesto) > 500 else new_manifesto)
        print(f"\n--- anti-patterns.md ({len(new_anti)} chars) ---")
        print(new_anti[:500] + "..." if len(new_anti) > 500 else new_anti)
        for m, content in new_modes.items():
            print(f"\n--- modes/{m}.md ({len(content)} chars) ---")
            print(content[:300] + "..." if len(content) > 300 else content)
        print(f"\n--- Changelog ---\n{changelog}")
        return True

    # Save history before overwriting
    history_dir = paths.history_dir
    _save_history(paths.manifesto, history_dir)
    _save_history(paths.anti_patterns, history_dir)
    for m in available_modes(paths):
        _save_history(paths.modes_dir / f"{m}.md", history_dir)

    # Write updated files
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    changelog_footer = f"\n\n---\n*Last refined: {ts}*\n\n### Changelog\n{changelog}\n"

    if new_manifesto:
        paths.manifesto.write_text(new_manifesto + changelog_footer, encoding="utf-8")
        print(f"  Updated: {paths.manifesto}")

    if new_anti:
        paths.anti_patterns.write_text(new_anti + changelog_footer, encoding="utf-8")
        print(f"  Updated: {paths.anti_patterns}")

    if new_modes:
        paths.modes_dir.mkdir(parents=True, exist_ok=True)
        for mode_name, content in new_modes.items():
            if not content:
                continue
            mode_path = paths.modes_dir / f"{mode_name}.md"
            _save_history(mode_path, history_dir)
            mode_path.write_text(content + changelog_footer, encoding="utf-8")
            print(f"  Updated: {mode_path}")

    # Update state
    state = _load_state(paths)
    state["last_refinement_card_count"] = len([c for c in cards if c.reviewed])
    state["last_refinement_time"] = _dt.datetime.now().isoformat(timespec="seconds")
    _save_state(paths, state)

    print(f"\nRefinement complete. Changelog:\n{changelog}")
    return True


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Refine taste profile from gallery feedback")
    parser.add_argument("--profile", required=True, help="Profile name")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing")
    parser.add_argument("--status", action="store_true", help="Show refinement status only")
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--vision-model", default=None)
    args = parser.parse_args(argv)

    paths = ProfilePaths.for_profile(args.profile)
    if not paths.root.exists():
        print(f"Error: profile '{args.profile}' not found at {paths.root}", file=sys.stderr)
        return 1

    if args.status:
        print_status(paths)
        return 0

    api_cfg = ApiConfig.from_env(
        **{k: v for k, v in {
            "api_base": args.api_base,
            "api_key": args.api_key,
            "vision_model": args.vision_model,
        }.items() if v}
    )

    if not api_cfg.api_key:
        print("Error: set LAOZHANG_API_KEY env var or pass --api-key", file=sys.stderr)
        return 1

    success = refine(paths, api_cfg, dry_run=args.dry_run)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
