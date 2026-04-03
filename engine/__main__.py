"""Allow `python -m engine` to show usage help."""

print("""Taste Engine — Self-Improving Image Generation System

Available commands:
    python -m engine.generate  --profile <name> [--mode <mode>] [--batch N] [--ref image.png]
    python -m engine.ingest    --profile <name> [--tier final|needs-work|discarded] [--dry-run]
    python -m engine.refine    --profile <name> [--dry-run] [--status]

Quick start:
    python -m engine.generate --profile form-product --init     # Create new profile
    python -m engine.ingest   --profile form-product            # Ingest imported images
    python -m engine.generate --profile form-product --batch 3  # Generate 3 images
    python -m engine.refine   --profile form-product --status   # Check refinement status
    python -m engine.refine   --profile form-product            # Run taste refinement
""")
