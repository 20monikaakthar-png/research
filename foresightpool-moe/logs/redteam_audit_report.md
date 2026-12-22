# Static cold-read audit — updated 2026-12-22

## Verdict: `STATIC_AUDITED_PENDING_COLAB_PYTORCH_GATE`

Static review and local Torch-independent verification are complete for this turn. This is **not** Colab-ready/READY sign-off: PyTorch is absent in the local environment, so model-dependent tests, current smoke, and the new Colab gate have not executed. No GPU budget has been spent.

## Root cause and initialization correction

The anomalous round -1 validation loss (about 40.86) came from relying on PyTorch's default `nn.Embedding` initialization, whose standard deviation is 1.0, while the token embedding is tied to the output projection. The resulting initial logits were far too large for a near-uniform vocabulary distribution. In `src/model.py:69-85`, the model now explicitly initializes embedding/linear weights with normal std 0.02, initializes biases to zero, avoids reinitializing tied weights, and scales residual output projections by `0.02 / sqrt(2 * n_layers)`. The step-zero test in `tests/test_methods_determinism.py:16-20` asserts validation cross-entropy is within `ln(512) - 0.5` to `ln(512) + 1.5`.

## Summary anchor capacity policy

`src/methods.py:9-13` computes the minimum sequences needed to fill deterministic packet slots and uses `min(pool_size, max(requested, required))`; it never exceeds the public pool and preserves a larger requested count. Slots per sequence are `(seq_len - window_W) * window_W`. For a pure-summary 1 MiB total budget, each direction gets 524,288 bytes; with `top_m=8`, the 48-byte framing/subheader and 24-byte slot entries yield 21,843 upload slots. At sequence length 256 and `window_W=1`, 255 usable positions require `ceil(21,843/255)=86` sequences rather than 64. `src/runner.py:75-87` uses that count for packet construction and logs requested/effective counts; round metrics record `effective_anchor_seqs` at `src/runner.py:194`.

## Cold-read findings

- **FP32 KD:** `src/methods.py:25-34` casts logits and consensus log-probabilities to FP32, normalizes only the communicated Top-m target support, retains the full-vocabulary `log_softmax` denominator, and applies temperature-squared scaling. `:44-74` mixes KD with NTP only when a previous summary is supplied (the runner supplies it only for `r >= 1`), applies gradient clipping, and uses autocast/scaler only on CUDA.
- **Error feedback/reconstruction:** `src/codec.py:54-63` accumulates prior residual before encoding, decodes the transmitted packet, reconstructs omitted chunks as zero, and returns the remaining error. `src/runner.py:161-169` retains one residual per peer and averages decoded peer contributions before downlink re-encoding.
- **Aggregation/caps/post-sync:** codec aggregation divides sparse chunk contributions by peer count and re-truncates under downlink capacity (`src/codec.py:82-89`); `src/runner.py:176-184` checks hybrid subpackets and validates per-peer budgets. Sparse/hybrid peers are reloaded from the same global vector and post-sync state hashes must match (`src/runner.py:168-169, 185-186`).
- **Round -1 and diagnostics:** `src/runner.py:117-140` records pre-training validation losses, hashes, zero bytes/tokens, and a round -1 checkpoint. Pure-summary evaluation and its parameter-average, best-peer, and peer-0 diagnostics remain separately tagged (`src/runner.py:181-183, 194`).
- **Resume/OOM/AMP/CPU:** checkpoint state includes peer/optimizer states, global vector, residuals, previous summary, token count, and init hash (`src/runner.py:133-140, 196`). Resume truncates uncommitted JSONL tails. The CUDA OOM fallback clears cache, enables gradient checkpointing, then resumes from the last committed checkpoint (`src/runner.py:204-214`). CPU paths avoid CUDA autocast/scaler; timing/real sweep modes explicitly require CUDA (`src/runner.py:241-244, 268-269`).
- **Microexperts:** `src/model.py:13-19, 50-60` uses a rank-constrained low-rank expert in parallel with the shared FFN in each block; rank must be smaller than model width. This is static review only, not a runtime microexpert test.
- **Scope note:** All checked experiment configs use `window_W=1`. The generalized `window_W>1` duplicated-position interpretation has not been runtime-tested; do not infer results for it from this gate.

## Verification actually performed

- `python3 -m py_compile src/*.py verify/*.py tests/*.py`: passed.
- `.venv/bin/python -m pytest -q tests/test_hybrid_codec_standalone.py tests/test_data_disjoint.py tests/test_verifier_catches_fraud.py`: **20 passed** after the latest source edits.
- Notebook static validation: nbformat 4.5, 14 cells with unique IDs, every code cell parses as Python AST.
- Full pytest, step-zero Torch-dependent test, smoke, smoke audit, and Colab Cell 5 gate: **not run** because local PyTorch is intentionally absent. Earlier full pytest collection failure remains due to missing `torch` imports in Torch-dependent tests. Existing `results/smoke/` outputs are stale and excluded from the bundle.
- Colab timing probe, optional/primary sweep, and result export: **not run**. `PROCEED_TO_SWEEP=False` remains the operator gate.

## Colab bundle

Created `foresightpool_moe_colab_bundle.zip` from the executable project sources, tests, verifier, configs, README, requirements, notebook, and bundle helper. It is **45,648 bytes** (under 5 MiB), SHA-256 `409199e8250537c0367c209315aacceef5a3e5418d4de3917e381e077a65a5b3`. It excludes `.venv/`, `__pycache__/`, `data/cache/`, `.pt` checkpoints, logs, and stale `results/smoke/` outputs. Archive contents were inspected; the Colab gate has not been executed.

No attempt was made to install PyTorch locally or bypass the network allowlist. No TinyStories download, GPU run, push, or remote action occurred.
