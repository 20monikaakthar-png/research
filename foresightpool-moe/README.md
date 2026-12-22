# ForesightPool-MoE: equal-byte communication Kill-Test

This repository implements a compact GPT-style training harness comparing independent local training, quantized sparse delta exchange, public-anchor summary distillation, and a hybrid of delta plus summary. The scientific question is whether summary-bearing methods improve held-out validation loss under the same measured per-peer upload-plus-download budget on non-IID shards.

## Current verification status

The source now includes summary KD, resumable per-round checkpoints, synthetic smoke data, a bounded TinyStories streaming pipeline with disjoint tokenizer-fit/anchor/validation splits, a strict wire codec, and an independent verifier with a 12-case tampering suite. The local sandbox cannot currently run PyTorch because the required CPU-wheel host (`download.pytorch.org`) is outside its network allowlist. **No T4 experiment has been run and there is no scientific verdict.** Do not treat old smoke outputs as results for the current implementation; they predate the current runner/KD path.

The project stays within its declared scope: no security/Proof-of-Foresight claims, remote activation routing, consumer-memory breakthrough, or energy savings. `public_anchor_pool` is for training/exchange only; `val_holdout` is kept disjoint.

## Units and byte budget

`1 KiB = 1,024 bytes`; `1 MiB = 1,048,576 bytes`. Budgets are integer `budget_bytes`. Every serialized packet includes the 32-byte header and CRC. For every peer and round, the enforced rule is `upload_bytes + download_bytes <= budget_bytes`. Symmetric runs reserve half the budget for each direction; hybrid splits into separately capped delta and summary packets. Summary slot demand is compared with `effective_anchor_seqs × usable_positions`; the runner raises the effective anchor count deterministically only when requested anchors cannot fill the packet. For example, a 1 MiB pure-summary direction with `top_m=8`, `W=1`, and 256-token sequences needs 21,843 slots, so 64 requested sequences are raised to 86 when the public pool supports it. This is logged per round.

## Local CPU setup

The sandbox has a lightweight venv at `.venv` with NumPy, PyYAML, pytest, and Matplotlib. Install an **official CPU-only PyTorch** wheel separately; do not install the default PyPI CUDA bundle on a CPU-only host. On a machine allowed to reach the PyTorch CPU wheel index, use `.venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu`, then record the exact `torch.__version__` in the dependency lock and verify `torch.cuda.is_available()` is `False`. This sandbox cannot reach that host, so torch is currently absent and the dependency pin is intentionally unresolved. Then run from this directory:

```bash
python -m pytest -v
python -m src.runner --mode smoke --config configs/smoke.yaml --output-dir results/smoke
python verify/audit_killtest.py --sweep-dir results/smoke
python -m src.analyze --sweep-dir results/smoke
python -m src.plot --sweep-dir results/smoke --out-dir results/smoke/plots
```

The Colab T4 notebook mounts Drive, builds/caches TinyStories, runs the timing probe, and defaults to a paused sweep (`PROCEED_TO_SWEEP=False`). Only enable it after reviewing measured ETA and quota. The real sweep requires a CUDA GPU; local CPU-only execution is not supported.

## Verdict and publication rules

No empirical GO/AMBIGUOUS/NO-GO verdict exists until real T4 results pass the independent verifier. `pure_summary` peer-mean and post-hoc parameter-average references must be reported separately. Prior-art details must be independently verified; keep `[VERIFY CITATION]` where not verified. Do not infer anything about decentralized deployment from the single-GPU sequential peer emulation.
