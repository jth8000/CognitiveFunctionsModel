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
- **2026-11-29 — M5 result: E2 on Qwen3-0.6B (62 runs, all succeeded). Verdict by the pre-registered criteria: "E2 weakened".** Figure: `experiments/m5_e2/accuracy_vs_k.png` (`scripts/plot_e2.py`).

  - **Layer choice** (val accuracy, K=2, seed 0): hidden {L7 0.932, L14 0.871, L21 0.901, L28 0.919} → L7; intent {L7 0.920, L14 0.946, L21 0.905, L28 0.912} → L14. These one-seed differences (0.01–0.06) are about the size of the seed spread measured later, so the layer is only weakly determined.

  - **Test accuracy**, mean ± half-spread over 3 seeds (heldout in parentheses):

    | source | K=1 | K=2 | K=4 | K=8 |
    |---|---|---|---|---|
    | none | 0.488±0.006 (0.491) | 0.524±0.020 (0.508) | 0.554±0.076 (0.539) | 0.765±0.119 (0.761) |
    | words | 0.907±0.002 (0.799) | 0.911±0.002 (0.770) | 0.903±0.009 (0.758) | 0.900±0.034 (0.881) |
    | hidden L7 | 0.877±0.018 (0.719) | 0.903±0.029 (0.792) | 0.837±0.084 (0.757) | 0.840±0.027 (0.835) |
    | intent L14 | 0.900±0.004 (0.668) | 0.916±0.026 (0.773) | 0.852±0.063 (0.771) | 0.860±0.052 (0.850) |

  - **Criteria at B ≤ 2:**
    - Intent beats none by 0.39–0.41 on test and 0.18–0.27 on heldout, far beyond the spreads.
    - Intent does **not** beat words. Test: K=1 0.900 vs 0.907; K=2 0.916 vs 0.911, a gap of 0.005 against an intent spread of 0.052. Heldout: K=1 0.668 vs 0.799 (words ahead); K=2 0.773 vs 0.770.
    - The result is therefore "weakened": in this setup, the LLM's internal state adds nothing over the question's words. Hidden ≈ intent as well.

  - **Controls pass:**
    - Shuffled image gives 0.33–0.35, the blind level.
    - Shuffled intention gives 0.27–0.49, at or below blind for K ≤ 2: steering from the wrong question actively misdirects the Visualizer.

  - **Caveat: a ceiling effect limits what this test could show.** At K ≤ 2, every steered source is already at ≥0.99 on 5 of the 7 question types (exist, color, position, shape, size): for those, the words alone fully specify what to look at. All remaining errors are in count (0.80–0.86) and relation (~0.5–0.6, near chance even at K=8). So intent could only have won on those two types, and their failures may be limits of the 0.6B Reasoner rather than of the message. M6's B-oracle will show whether Qwen3-0.6B can answer relation questions even from perfect text. A fair second test of E2 needs questions where *what to look for* has to be inferred rather than read off the words. Examples: world knowledge ("anything the color of a banana?"), negation, superlatives, multi-hop references.

  - **Other observations:**
    - **Steering beats extra slots.** One steered slot (0.90) beats eight unsteered slots (0.765).
    - **Steered runs lose more on heldout**, especially at small K: test→heldout drops by 0.10–0.23, while unsteered runs drop by ~0. At K=1, intent heldout *count* is 0.13 vs 0.66 unsteered. Hypothesis: steering for a never-seen word combination ("yellow star") is out of distribution. A mean of word embeddings is additive, so it degrades least at K=1. Check in M7 by splitting heldout accuracy by whether the question names a held-out combo.
    - **Unsteered accuracy follows alignment quality**, which varies with the seed. Exact-description rates and the matching QA scores:

      | K | exact descriptions (seeds 0/1/2) | QA test |
      |---|---|---|
      | 4 | 0.38 / 0.58 / 0.65 | 0.50 / 0.51 / 0.65 |
      | 8 | 0.89 / 0.87 / 0.69 | 0.86 / 0.82 / 0.62 |

      Steered runs are mostly insensitive to it.
    - **Steered hidden/intent are lower at K=4/8 than at K ≤ 2** (position 0.70–0.87 vs 0.99), with larger seed spread. Not understood yet.
    - **Resumed vs continuous runs:** the "none" cell (fresh optimizer from the aligned checkpoint) matched the continuous M4 runs within 0.01 at K = 1, 2, 4, but scored 0.859 vs 0.750 at K=8. All E2 cells share the resumed path, so the comparisons stand. Absolute unsteered numbers depend somewhat on the optimizer path.
    - **Scoring:** over 54 runs, greedy-generation EM minus one-pass EM is −0.001 on average (range ±0.025 on 200-example checks; agreement 0.93–1.0). Disagreements are symmetric bf16 near-ties, not a bias, so fp32 logits aren't needed for comparisons.
- **2026-11-29 — M6 protocol, text channel for E1 (written before any full M6 run).**
  - **Budget: B slots = the first B object phrases**, not the plan's 4 words per slot. A phrase is 5 words ("top left: large red circle"), so a word budget would cut objects in half. B=8 always covers the whole scene (≤6 objects). A text slot takes about 7 context positions, while a latent slot takes 1 but carries 1024 floats; equal slots is not equal information in either direction.
  - **Reader (Reasoner side).** Frozen Qwen reads `Description: <text>\n`, then config A's 8 learned prompt vectors, then the question. Nothing else is trained. The prompt vectors give it the same chance as the latent configs to learn the answer format.
    - One reader per kind (generic, focused) × 3 seeds, trained 3 epochs on **oracle** text.
    - The budget is sampled uniformly from {1, 2, 4, 8, all} per training example.
    - Evaluated at every budget on oracle text and on describer text. Oracle text with no limit is **B-oracle**.
  - **Describers (Visualizer side).** Both start from the aligned K=8 Visualizer (`align_k8_s{seed}`) plus frozen Qwen, with greedy decoding; the message is the first B phrases.
    - generic: "Describe the image."
    - focused: trained for the QA-stage budget (3 epochs over the training questions, gradient checkpointing for memory) to write the focused description given "Describe the image for the question: <q>".

    The text sender therefore contains a frozen LLM decoder, as a real captioning tool would. The bottleneck being compared is only the message between Visualizer and Reasoner.
  - **Pipeline mismatch is intended.** Readers train on clean oracle text and are tested on describer text, as a text-interface consumer would be.
  - **Control.** Shuffled descriptions: another image's description at full budget, which should fall to the blind level.
  - **How E1 is read** (the criterion itself is unchanged). At each B, compare latent with describer-written text under the seed-spread "beats" rule:
    - unsteered: `e2_none_k{B}` vs generic text
    - steered: `e2_words_k{B}` and `e2_intent_k{B}` vs focused text

    B-oracle is the text ceiling.
  - **Smoke-test hint (300 steps, not a result).** With perfect text and no budget limit, relation questions scored 0.54, about chance. If that holds after full training, relation failures are a Reasoner limit and not a channel limit.
- **2026-11-29 — E2b protocol, a second test of E2 (written before any E2b run).** Motivation: the ceiling effect in M5. In shapes_v1 the question's words name the target directly, so word-embedding steering was enough. E2b uses questions where the target has to be *understood*. Question set: `e2b_questions.jsonl`, same images; generator `cfm/world/questions_e2b.py`.
  - **`know_color` / `know_shape`.** The object is referred to through everyday knowledge, e.g. "What shape is the object that is the color of a banana?" or "What color is the object shaped like a yield sign?"
    - Validation and test also use referents never seen in training (types `*_new`), e.g. "a lemon" or "a delta symbol". A word-embedding steering signal can't have *learned* those mappings.
    - Referents were filtered beforehand. Each one must be named correctly by frozen Qwen3-0.6B-Base zero-shot (top choice by ≥ 0.25 logits), must not contain the answer word, and must map correctly in reality (Qwen's "snowflake → star" was dropped).
    - So a failure on `*_new` means the steering didn't carry the LLM's knowledge, not that the LLM lacks it. Qwen gets most orange referents wrong (carrot → yellow, pumpkin → red), so orange has a single seen referent and no `*_new` questions.
  - **`order`.** "What color is the circle that is above the star?" vs. "What color is the star that the circle is above?"
    - Both use the same multiset of tokens (tested), so the `words` source receives *identical* input while the target differs. The two candidate objects always differ in the asked attribute.
    - Expected for `words` at K=1: about 0.5 on `order`. Much more would point to a leak.
  - **Data and runs.**
    - Data: 99k train, 5k val and 10k test questions. 25% are `order`, since fewer scenes support it.
    - Runs: sources none, words, hidden L7, intent L14. The layers are M5's choice and are not searched again.
    - Grid: K ∈ {1, 2} × seeds {0, 1, 2}, starting from `align_k{K}_s{seed}`, 3 QA epochs (`configs/e2b_steer.yaml`).
    - Text ceiling: B-oracle reader (full ground-truth description, 3 seeds; `configs/e2b_text.yaml`).
  - **Criteria** ("beats" = the seed-spread rule), on `test` at K=1, for `order` and for `know_color_new` + `know_shape_new` (averaged):

    | Verdict | Condition |
    |---|---|
    | supported | intent beats words on both |
    | trivial | intent beats words, but hidden ≈ intent (the LLM's state matters; learned intention tokens are not needed) |
    | weakened | intent ≈ words on both |

    Results on one of the two question families only are reported as such. K=2 is reported alongside but not used for the verdict: with two slots, word steering can send both candidate objects and leave the choice to the Reasoner.
- **2026-11-29 — E1b protocol: E1 with an adaptable Reasoner (written before any E1b run).**
  - **Motivation.** In M6, seed 0, text beat the unsteered latent channel at K ≥ 2: 0.64 / 0.86 / 0.94 vs 0.52 / 0.55 / 0.77 at K = 2 / 4 / 8. A frozen Reasoner reads text natively but latent vectors as a foreign input. The same 8 vectors let it *describe* scenes 91% exactly, yet it answers questions from them only 77% of the time. E1b asks whether the E1 comparison changes when the Reasoner may adapt, identically in every condition. That is also the regime the Rememberer would need.
  - **Adapter, identical in every E1b run** (`cfm/reasoner/lora.py`): LoRA on the Reasoner. Embeddings and the output layer stay frozen.

    | Setting | Value |
    |---|---|
    | rank, alpha | 16, 32 |
    | layers | q, k, v, o, gate, up, down projections of all 28 layers |
    | size | ~10.1M parameters, ~1.7% of the model |
    | init | B = 0, so training starts at the frozen model |
    | optimizer | AdamW, lr 2e-4, weight decay 0, its own gradient clip of 1.0 |
    | schedule | its own: 100-step warmup + cosine to 10% over the QA steps |
    | when | QA stage only |

    Every cell has exactly 4,689 QA steps (3 epochs × 100k questions / batch 64).

    The channel side keeps its frozen-protocol settings (latent lr 1e-3, text and blind lr 3e-3), as in M5 and M6.
  - **Cells.**

    | Cell | Starting point | Runs |
    |---|---|---|
    | latent, unsteered (`e1b_none_k{K}`) | `align_k{K}_s{seed}` | K ∈ {1, 2, 4, 8} × seeds 0–2 |
    | latent, words-steered (`e1b_words_k{K}`) | `align_k{K}_s{seed}` | K ∈ {1, 2, 4, 8} × seeds 0–2 |
    | text readers, generic and focused (`e1b_text_{kind}`) | — | seeds 0–2 |
    | blind + LoRA control (`e1b_blind`) | — | seeds 0–2 |

    - Words is M5's best source, and its steering input (layer-0 embeddings) is unaffected by LoRA.
    - Text readers train on oracle text and are evaluated on oracle text and on M6's unchanged describer texts at every budget.
    - Hidden/intent steering with LoRA is *not* included: LoRA would also change the pass-1 states those sources read, which is a separate question.
  - **Reading.**
    1. Within E1b, apply the "beats" rule at each K: unsteered = `e1b_none` vs generic describer text; steered = `e1b_words` vs focused describer text.
    2. Compare each pairing's latent − text gap between frozen (M5/M6) and E1b. "LoRA removes text's home-field advantage" if the gap at K ≥ 2 shrinks by more than the seed spreads.
  - **Control.** blind + LoRA must stay near the majority baseline (0.35). Without an image, the adapter can learn only answer priors.
- **2026-11-29 — M6 results: E1 with a frozen Qwen3-0.6B.** `test` split, 3 seeds, mean ± spread (max − min). The latent columns are M5's runs. Blind = 0.35.

  | K | latent, unsteered | generic describer text | latent, words-steered | latent, intent L14 | focused describer text | focused *oracle* text |
  |---|---|---|---|---|---|---|
  | 1 | 0.488±0.012 | 0.504±0.008 | 0.907±0.004 | 0.900±0.007 | 0.760±0.218 | 0.917±0.007 |
  | 2 | 0.524±0.040 | 0.634±0.006 | 0.911±0.003 | 0.916±0.053 | 0.790±0.205 | 0.970±0.004 |
  | 4 | 0.554±0.153 | 0.846±0.030 | 0.903±0.018 | 0.852±0.126 | 0.823±0.159 | 0.987±0.001 |
  | 8 | 0.765±0.237 | 0.918±0.042 | 0.900±0.069 | 0.860±0.104 | 0.839±0.152 | 0.995±0.001 |

  B-oracle (full ground-truth description): generic reader 0.943±0.009, focused reader 0.995±0.001.

  - **Unsteered: text wins.**
    - Under the "beats" rule text wins at K = 1 (gap 0.016 vs spread 0.012, marginal), K = 2 and K = 4.
    - At K = 8 the gap (0.153) is under the latent spread (0.237), so it is not "beats". Even so, text is ahead in every seed: 0.94 / 0.92 / 0.90 vs 0.86 / 0.82 / 0.62.
  - **Steered: latent is ahead on test, but not by the rule, and it loses that lead on heldout.**
    - On test, words-steered latent is ahead of the focused describer's text at every K in every seed, by 0.02–0.28. The focused describer's seed spread (0.15–0.22) keeps the rule from firing. Intent gives the same picture.
    - On heldout, words-steered latent scores 0.799 / 0.770 / 0.758 at K = 1 / 2 / 4, against focused describer text at 0.759 / 0.792 / 0.826. At K = 2 and 4, text is ahead in seeds 0 and 1 and behind in seed 2.
    - Perfect question-aware text beats steered latent at K = 2 (0.970 vs 0.911) and marginally at K = 1 (gap 0.010 vs spread 0.007). The steered text channel is limited by its describer, not by the text format.
  - **Text generalizes; steered latent doesn't.**
    - Text channels barely drop on heldout: generic 0.918 → 0.904, focused 0.839 → 0.834. The generic describer gets the first phrase exactly right 94–100% of the time on unseen color+shape combinations.
    - Steered latent drops 0.10–0.15 (M5's observation). Discrete words compose; a steering vector for an unseen combination is out of distribution.
  - **Controls pass.**
    - Shuffled descriptions score 0.33 (generic) and 0.29 (focused), the blind level.
    - Generation check: agreement 0.965–1.0.
  - **What each channel is good at**, by question type (test):
    - **Relation: text.**
      - B-oracle relation: 0.77 with the generic reader, 1.00 with the focused reader (the two objects come first).
      - Focused describer at K = 2: 0.73.
      - Words-steered latent: 0.52 at K = 2, 0.77 at K = 8.
      - **Correction:** the smoke-test hint (0.54) reflected undertraining. M5's caveat that relation failures "may be limits of the 0.6B Reasoner" is contradicted: the Reasoner answers relations from text, so the latent channel's ~0.5 at K ≤ 2 is a channel failure.
    - **Count: latent, at small K.**
      - Words-steered latent at K = 1: 0.84, against 0.59 for focused oracle text.
      - One phrase names one object, but a count needs every match, while one latent slot can carry an aggregate. This is the one place where the "more information per slot" caveat visibly pays off.
    - **Single-object attributes** (color, shape, size, position):
      - Steered latent and focused oracle text both score ~1.00.
      - The focused *describer* scores 0.66–0.92 at K = 1, because it often puts the wrong object first. Its first phrase is exact 0.83 / 0.77 / 0.52 of the time across seeds.
  - **Describers.**
    - **Generic** (aligned K=8 Visualizer + frozen Qwen, "Describe the image."): the full description is exact 0.90 / 0.86 / 0.67 of the time on test, yet QA from it scores 0.94 / 0.92 / 0.90. Most description errors don't matter to most questions.
    - **Focused** (trained 3 epochs): the full description is exact 0.70 / 0.62 / 0.43 of the time; QA scores 0.90 / 0.88 / 0.74.
    - Both follow the seed's alignment quality.
    - At full budget, generic text beats focused text (0.918 vs 0.839). Asking frozen Qwen to *pick out* the relevant object from 8 unsteered latent slots is harder than transcribing them all. That is the same weakness the unsteered latent channel has.
  - **Same Visualizer, read two ways.** At K = 8, each seed's unsteered latent run and its generic describer start from the same aligned Visualizer.
    - Decoding the slots to text and answering from that text: 0.94 / 0.92 / 0.90.
    - Feeding the slots straight to the frozen Reasoner: 0.86 / 0.82 / 0.62.
    - The information is in the slots, but the frozen Reasoner reasons better over its own words. That is E1b's motivation.
  - **Verdict: E1 is not supported with a frozen Reasoner.**
    - Text beats unsteered latent.
    - Steered latent stays ahead of a learned question-aware describer on test (not significant by the rule) but not on heldout.
    - A perfect question-aware description would beat steered latent.
  - **Caveats on the verdict:**
    - Equal slots is not equal information: a text slot takes ~7 positions, a latent slot is 1024 floats.
    - The world is discrete and lossless, which favors text.
    - The Reasoner is frozen and native to text. E1b tests that last point.
- **2026-11-29 — E1b amendment (after M6 results, before any E1b run): reporting only, the verdict rule is unchanged.**
  - M6's focused describer has a seed spread of 0.15–0.22, which comes from alignment quality, not from the channel. The steered "beats" test can therefore hardly fire.
  - E1b also reports, descriptively:
    - per-seed results for each pairing, with the number of seeds in which latent is ahead
    - test and heldout separately
    - the K = 8 same-Visualizer comparison (latent run vs its generic describer's text, per seed)
- **2026-11-30 — E2b hang and a stall watchdog (operational, no effect on results).**
  - What happened: `b_text_e2b_s2` (B-oracle reader, seed 2) stopped right after step 500 and sat for 16 h. PyTorch's backward worker thread spun at 100% CPU with the GPU idle and the main thread waiting on it. Seeds 0 and 1 of the same config had finished normally in ~30 min each.
  - The cause is unknown. No driver error was visible without root, and debuggers can't attach (ptrace is restricted).
  - Fix:
    - `scripts/run_sweep.py` now watches each run. After 30 min with no log output, it sends SIGUSR1, which makes `cfm/train.py` dump every thread's Python stack into the run's log. It then kills the run and retries once. A second stall marks the run failed, and the sweep moves on.
    - Normal runs log every ~3 min; the longest quiet stretch is the final evaluation, ~7 min.
  - The run was killed and is re-run from scratch with the same seed. If the hang is data-dependent, it will recur at the same step, and the stack dump will show where.
- **2026-11-30 — Cause of the E2b hang: the machine suspended mid-run.**
  - The desktop suspends after 15 idle minutes on AC power. The system journal shows a suspend for each incident:
    - Nov 29, 21:01–21:03, a few minutes after `b_text_e2b_s2`'s last log line (20:59). After the resume the GPU never finished the job's pending work, and the process spun for 16 h.
    - Nov 30, 13:49–18:47, during the first rerun. The watchdog had no chance to fire while the machine slept. It fired 19 s after the resume, and the retry then finished normally in 29 min.
  - Fix: `run_grid` now holds a systemd sleep-inhibitor lock (`systemd-inhibit --what=sleep --mode=block`) for the whole sweep and releases it when the sweep ends. No power settings were changed. The running E2b → E1b chain got the same lock by hand.
  - The watchdog stays as a second line of defense.
  - No result is affected: the stalled attempts were discarded, and every run in the sweeps finished cleanly from scratch.
- **2026-11-30 — E2b results: a second test of E2 on Qwen3-0.6B.** `test` split, 3 seeds, mean ± spread (max − min). "new" = mean of `know_color_new` and `know_shape_new` (referents never seen in training).

  | K=1 | overall | know (seen referents) | new | order | shuffled image | shuffled intention |
  |---|---|---|---|---|---|---|
  | none | 0.542±0.044 | 0.59 / 0.56 | 0.561±0.042 | 0.440±0.016 | 0.277 | — |
  | words | 0.764±0.014 | 1.00 / 1.00 | 0.613±0.050 | 0.594±0.062 | 0.278 | 0.258 |
  | hidden L7 | **0.868±0.012** | 1.00 / 1.00 | **0.670±0.031** | **0.999±0.001** | 0.281 | 0.265 |
  | intent L14 | 0.857±0.021 | 1.00 / 1.00 | 0.643±0.052 | **1.000±0.000** | 0.283 | 0.298 |
  | B-oracle text (full description) | 0.856±0.008 | 0.997 / 0.995 | 0.645 | 0.999 | 0.274 (shuffled text) | — |

  At K=2: words order 0.838±0.328 (one seed found how to send both candidates); hidden and intent stay at 1.00 on order; "new" is 0.58–0.68 for every steered source. Validation gives the same picture.
  - **Verdict, per family (as pre-registered):**
    - **`order`: "trivial".** Intent beats words by 0.41, far beyond the spreads. Pooled hidden states match intent (0.999 vs 1.000), so learned intention tokens aren't needed. Steering from the LLM's internal state is what solves it: the words source gets identical input for both phrasings and stays near chance.
    - **`know_*_new`: "weakened".** Intent ≈ words (0.643 vs 0.613; the gap of 0.030 is under the spread of 0.052).
  - **Caveat on `know_*_new`: the range is compressed.**
    - A perfect full text description gets only 0.645 on these questions, and the unsteered channel already gets 0.561.
    - The frozen Reasoner names the referent's color zero-shot (the referent filter), but it uses that knowledge inside a question only about two-thirds of the time.
    - With only ~0.1 between floor and ceiling, this family cannot separate the sources. That is a limit of the 0.6B Reasoner, not evidence about steering.
  - **`order` is not a leak for words.** Words scores 0.59, not 0.50, at K=1. One latent slot (1024 floats) can carry both candidate objects, and the Reasoner then picks by word order. The steering vector itself is identical for both phrasings (tested).
  - **Controls pass.**
    - Shuffled image: 0.28, the question-only level for these types.
    - Shuffled intention: 0.26–0.30 at K=1, at or below that level. Steering from the wrong question misdirects.
  - **Observation for E1 (not pre-registered):** on E2b questions, **one** slot steered by the LLM's state (hidden 0.868, intent 0.857) matches the **full perfect text description** (0.856), on every type. Words-steered (0.764) does not.
  - **Reading across M5 and E2b:**
    - When the question's words name the target, words-steering is enough (M5).
    - When the target must be understood from word order, steering from the Reasoner's internal state succeeds where words fail (1.00 vs 0.59).
    - A cheap pooled readout of the Reasoner's hidden states carries that state as well as learned intention tokens do. The broad E2 claim, that the Reasoner's understanding should steer perception, is supported on `order`. The specific mechanism, learned intention tokens, adds nothing over the pooled readout at this scale.
