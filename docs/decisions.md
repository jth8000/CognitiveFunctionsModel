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
- **2026-11-28 — M4: added an alignment pre-stage (protocol change, before any E1/E2 run).** The first latent-channel runs barely learned. Diagnosis:

  | run (K=8 unless noted) | test | shuffled | notes |
  |---|---|---|---|
  | QA only, 2 epochs | 0.381 | 0.366 | ≈ blind (0.353) |
  | 64 raw patch tokens, no bottleneck, QA 1 epoch | 0.430 | 0.358 | so the resampler bottleneck is *not* the main problem |
  | 2 alignment epochs + QA 2 epochs | 0.496 | 0.344 | |
  | 10 alignment epochs + QA 2 epochs | **0.780** | 0.334 | 91% exact full-scene descriptions after alignment; heldout 0.776 |

  Cause: QA supervises only 1–3 answer tokens per example, too sparse for a frozen LLM to learn to read soft tokens. Fix (as in LLaVA's stage 1): first train the channel to make the Reasoner reproduce the full scene description ("Describe the image." → `top left: large red circle; …`, ~30 tokens), then train on QA. **Every config gets the identical pre-stage**, so comparisons are unaffected. Protocol from here: 10 alignment epochs, then 3 QA epochs (QA accuracy was still rising at 2).
  - Observation to revisit in E1 (one run, not a result): the 8 slots carry enough to *describe* the scene nearly perfectly (91%), but QA from the same slots reaches only 78%, with relations at 59%. The frozen 0.6B Reasoner may reason better over text than over soft tokens.
  - Also added: chunked, checkpointed answer loss (long descriptions overflowed memory) and optional gradient checkpointing.
- **2026-11-28 — M4 result: unsteered latent channel, K sweep (seed 0, 10 align + 3 QA epochs).**

  | K | exact descriptions (val) | test | heldout | shuffled image | color | position | relation |
  |---|---|---|---|---|---|---|---|
  | 1 | 0.152 | 0.488 | 0.487 | 0.351 | 0.418 | 0.220 | 0.504 |
  | 2 | 0.370 | 0.542 | 0.533 | 0.336 | 0.419 | 0.239 | 0.515 |
  | 4 | 0.376 | 0.501 | 0.480 | 0.351 | 0.410 | 0.239 | 0.502 |
  | 8 | 0.890 | 0.750 | 0.745 | 0.337 | 0.704 | 0.635 | 0.663 |

  - Every shuffled-image control falls to the blind level (~0.35). Heldout ≈ test, so the channel generalizes to unseen color+shape combinations.
  - One seed only. K=4 ≤ K=2 may be noise; the 3-seed `e2_none` cells in M5 will settle it.
  - The gap between describing and answering widens as K shrinks. K=2 slots reproduce 37% of scenes word-perfectly, yet color questions reach only 0.42 and position questions 0.24. Hypothesis, not yet tested: alignment teaches a readout keyed by position (the description lists objects in position order), while QA needs lookups keyed by attributes ("where is the small star?"). Few slots can support the first without the second. M7 probes can test this.
- **2026-11-28 — M5 protocol (written before any steered run).**
  - **Shared alignment.** Every E2 run for a given (K, seed) starts from the same aligned Visualizer, `experiments/align_k{K}_s{seed}`: the 10-epoch description pre-stage of the c_latent protocol. For seed 0 this is the alignment stage of the M4 run `c_latent_k{K}_s0`; seeds 1 and 2 get alignment-only runs. Each E2 run then trains 3 QA epochs. The unsteered cell ("none") goes through this same path instead of reusing the continuous M4 runs, so all four sources share it exactly: a fresh optimizer, a 100-step re-warmup, and the LR schedule resumed at the alignment boundary. `cfm/train.py` refuses a checkpoint whose protocol fields differ.
  - **One steering module for all sources** (`cfm/comms/steering.py`):
    1. Pool the source to one 1024-d vector.
    2. z-score each dimension (BatchNorm, no affine).
    3. Pass it through an MLP (1024 → 512 → K×256) whose output layer starts at zero.
    4. Add the result to the K resampler queries before the first block.

    Because the output layer starts at zero, a steered run begins exactly at its aligned unsteered checkpoint.
  - **Pooling.** Pooling covers only the question's own tokens and excludes the constant `Question:` prefix. Measured on Qwen3-0.6B, position 0 is an attention sink: its norm is ~6,400 at layers 7–21, while other tokens are ~30–180. Even without it, a few dimensions are 10–60× the median, which is why each dimension is z-scored.
  - **Sources.**

    | Source | What is pooled |
    |---|---|
    | `words` | layer-0 (input) embeddings |
    | `hidden` | hidden states at layer L |
    | `intent` | 4 learned intention tokens after the question, read at layer L |

    `words` and `intent` have the same number of steering parameters; `intent` adds 4,096 for its tokens. Mean-pooled word embeddings drop word order: "Is A left of B?" and "Is B left of A?" pool to the same vector. That loss is the intended contrast (raw words vs. contextualized states). It also makes `words` weaker than an attention-pooled baseline would be. So if `intent` beats `words` but `hidden` ≈ `intent`, the result counts as "E2 trivial".
  - **Choosing L.** Try L ∈ {7, 14, 21, 28} for `hidden` and `intent` separately. Pick each one by **val** accuracy at K=2, seed 0, with ties going to the shallower layer. The choice is written to `experiments/m5_layer_choice.json` and never looks at test or heldout.
  - **Grid.** 4 sources × K ∈ {1, 2, 4, 8} × seeds {0, 1, 2}. K ≤ 2 runs first, because the E2 criterion is about B ≤ 2 (`scripts/m5_sweep.py`).
  - **Control.** Shuffled intention: same image and question, but steering computed from another example's question.
  - **Qwen3-1.7B confirmation** comes after the 0.6B grid. It needs its own alignment runs, so check in first.
