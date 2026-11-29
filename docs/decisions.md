# Decisions & pre-registered criteria — Prototype 0.1

Written **before** any training run. Changes after results come in must be logged below with the reason, not silently edited. ("Don't let implementation convenience quietly redefine the hypothesis.")

## Hypotheses

- **E1 — Channel type.** At an equal number of context slots, a learned latent message from the Visualizer lets the Reasoner answer more questions correctly than a text message.
- **E2 — Intention steering.** When the channel is narrow, a Visualizer steered by the Reasoner's internal state (learned intention tokens read at layer L) carries more task-relevant information than (a) an unsteered Visualizer and (b) a Visualizer steered only by the question's word embeddings.

## Success / failure criteria

"Beats" means: the gap between mean accuracies is larger than the spread (max − min) across ≥3 seeds of either config.

- **E2 supported:** at B ≤ 2 slots, intention-token steering beats unsteered *and* beats word-embedding steering, on both `test` and `heldout`.
- **E2 weakened:** intention-token steering ≈ word-embedding steering. Interpretation: the LLM's internal "intention" adds nothing beyond the words of the question at this scale. This is a reportable negative result for the brief's open question #1, not a bug to tune away.
- **E2 trivial:** steering helps but pooled prompt hidden states match intention tokens. Interpretation: learned intention tokens aren't needed; a simple pooled readout carries the same signal.
- **E1:** reported as accuracy-vs-slots curves (B ∈ {1, 2, 4, 8}) for latent vs. text, in both steered and unsteered conditions, with B-oracle (full ground-truth description) as the text ceiling. Caveat stated in every E1 result: one latent slot is a 1024–2048-d float vector, so equal *slots* is not equal *information*.

## Controls (a result is untrusted if its control fails)

- Shuffled image (visual tokens from another image) ≈ config A (no image).
- Shuffled intention (steering from another question) < matched steering.
- Overfit check: ~100% accuracy on 64 training examples before any sweep.

## Decision log

- **2026-11-28 — World design (shapes_v1).** 3×3 grid, one object per cell (unambiguous positions). 6 colors × 5 shapes × 2 sizes. Held-out color+shape combos: yellow star, blue triangle, red diamond, green circle, purple square. These never appear in train/val/test images or question text. 7 question types sampled uniformly. Relation questions never refer to objects by position (otherwise they're answerable from text). 20k/1k/2k/2k images × 5 questions.
- **2026-11-28 — Models.** Qwen3-0.6B-Base (hidden 1024, 28 layers) for sweeps; Qwen3-1.7B-Base (hidden 2048, 28 layers) for confirmation; DINOv2-small (257 tokens × 384-d = CLS + 256 patches). All frozen.
- **2026-11-28 — Environment.** The user's shell sources ROS 2 Jazzy, whose `PYTHONPATH` leaks into the venv and breaks pytest. Run project commands as `env -u PYTHONPATH uv run ...`.
- **2026-11-28 — M2: Visualizer reads DINOv2 layer 4 patch tokens.** Linear probes (`experiments/m2_probes/`) show:
  - Color, shape, size and grid position can all be read from object-center patches at ≈100% from layer 4 on (color at every layer). The worry that DINOv2's color-jitter training would erase color does not hold for these saturated colors; re-check on real photos in 0.2.
  - On held-out color+shape objects, shape becomes color-independent only from layer 4. Color read-out degrades in deeper layers (0.99 → ~0.8), consistent with deep features fusing color and shape. Layer 4 is the best compromise: 0.98 color / 1.00 shape / 1.00 size on held-out objects.
  - A single whole-scene vector (CLS or mean of patches) recovers each cell's color only ~70% and shape ~87% (chance 50%). A generic one-vector summary loses scene detail, which is the premise E2 depends on.
  - **Caveat:** the layer was chosen partly using held-out-split probe results. All E1/E2 configs share this encoder layer, so comparisons between them are unaffected, but absolute held-out accuracies should be read as slightly optimistic.
- **2026-11-28 — M3: Reasoner harness + config A.** Prompt: `Image:<K slots>\nQuestion: …\nAnswer: <answer>\n`; loss and exact match on answer tokens only. Exact match is computed in one pass (all answer tokens are the argmax), not by generating text.
  - **Config A (blind, 8 learned constant slots, 8,192 params, 1 epoch, ~3 min):** test 0.353, heldout 0.345 macro-avg exact match. The majority-answer baseline is 0.350 / 0.353. The blind model learns answer priors and nothing else, as intended.
  - **One-pass vs. generation:** 88.5% agreement on 200 val examples for the blind model. All 23 disagreements are bf16 near-ties (top-2 margin ≤ 0.125), expected for a model that is 50/50 on yes/no. Re-check on M4 models; if agreement stays < 99% on confident models, compute the final logits in fp32.
  - **Speed:** one epoch (100k questions) on Qwen3-0.6B takes ~3 min without images, much faster than the plan's estimate.
