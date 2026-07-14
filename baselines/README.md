# Pinned performance baselines

Baseline files are created explicitly with `mini-kv promote-baseline`; a successful run never
updates them automatically. A baseline is comparable only when the Task Card semantic version,
benchmark suite hash, and environment key all match.

The three checked-in JSON files were explicitly promoted from stable 2026-07-13 attempts on the
documented RTX 5070 Ti Laptop environment. Each embeds its complete benchmark result, including
raw samples, suite hash, source hash and environment key. A second full verifier pass produced a
real `PASS` regression result for every Task Card.

These files are intentionally hardware-specific. Re-promote inspected stable attempts instead of
editing timing fields when moving to a different GPU, CUDA/PyTorch stack, or benchmark protocol.
