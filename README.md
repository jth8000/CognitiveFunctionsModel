# Cognitive Functions Model

An exploratory research project. Can AI systems be built from specialized *cognitive functions* that talk to each other in learned internal representations, instead of one language model calling tools through text?

## The idea

**Hypothesis.** Artificial intelligence may benefit from being organized around cognitive functions that continuously exchange internal representations, rather than around a single model optimized to succeed at discrete, externally defined tasks. The functions here are perception, deliberation, memory and action.

**What usually happens today.** An agent is an LLM at the center, with perception, memory and action bolted on as tools. Those tools are mostly MCP servers or function calls, and they speak **text**. That's convenient and plug-and-play, but everything the model learns about its environment has to fit through a verbal description. Nothing flows the other way either: the model's developing *intention* can't shape what the tools perceive, except through the words of a query.

**The alternative explored here.** Specialized neural modules (a *Reasoner*, a *Visualizer*, later a *Rememberer* and an action system) are connected by **learned embedding channels**. The Reasoner's internal state can steer what the Visualizer looks for, and the Visualizer answers in a representation the Reasoner has learned to read.

The full original brief, including the longer-term architecture (memory, autonomous attention, action), is in [`CognitiveFunctionsModelStartingPlan.md`](CognitiveFunctionsModelStartingPlan.md). It was written as a starting point for discussion. The plan has since been revised; [`docs/decisions.md`](docs/decisions.md) is the record of what was actually decided and found.

## What prototype 0.1 tests

The broad hypothesis is too big to test directly, so 0.1 tests a precondition of it. It wires two cognitive functions together and asks whether the **interface between them** matters. The modules are still trained and scored on an external criterion (exact-match answers to questions), because that is what makes the comparison measurable.

Two questions, given equal weight:

- **E1: Text vs. embedding messages.** With the same message size, does a Reasoner answer more questions correctly when the Visualizer sends learned embeddings than when it sends a written description? A written description is what a tool would return.
- **E2: Intention steering.** When the channel is narrow, does steering the Visualizer with the Reasoner's *internal state* help more than steering it with the question's words alone? The internal state is read from learned "intention tokens".

Success and failure criteria were written in [`docs/decisions.md`](docs/decisions.md) **before** any run. Changes after seeing results are logged there with their reasons.

## How it's tested

```mermaid
flowchart LR
    Q[Question] --> R1["Reasoner, pass 1<br/>reads the question"]
    R1 -- "steering signal (E2)" --> V
    I[Image] --> D["DINOv2<br/>(frozen)"] --> V["Visualizer adapter<br/>K learned queries"]
    V -- "K message slots:<br/>embeddings or text (E1)" --> R2["Reasoner, pass 2<br/>(frozen Qwen3)"]
    Q --> R2 --> A[Answer]
```

- **World.** Synthetic scenes: 3–6 colored shapes on a 3×3 grid, rendered at 224×224. Questions are generated from the scene graph, so every answer is exact. Question types: color, shape, size, position, count, existence, spatial relations.
  - A **held-out** split contains color+shape combinations never seen in training (e.g. a yellow star), to test generalization.
  - The **E2b** question set refers to objects through everyday knowledge ("the object the color of a banana") or through word order alone. On these questions, the words of the question are not enough to know what to look for.
- **Models.** Everything big is frozen; only small adapters (~1–5M parameters) are trained.

  | Module | Model | Trained part |
  |---|---|---|
  | Reasoner | Qwen3-0.6B-Base | nothing (only the intention tokens it reads) |
  | Visualizer | DINOv2-small features | a Perceiver-style resampler: K learned queries compress the image into K message slots |
  | Projector | — | maps messages into the Reasoner's input space |
  | Steering module | — | turns the Reasoner's pass-1 state into shifts of the Visualizer's queries |
- **The grid.** Message type (embeddings / text) × steering (none / steered), swept over message size K ∈ {1, 2, 4, 8} slots.
  - For text, one slot equals one object phrase, e.g. "top left: large red circle".
  - Steering sources: the question's word embeddings, the Reasoner's hidden states, or learned intention tokens.
- **Baselines and controls.**
  - *Blind*: no image at all.
  - *B-oracle*: a perfect written description, which is the best a text channel could do.
  - *Shuffled image*: another image's message.
  - *Shuffled intention*: steering from another question.
  - Every result uses 3 seeds and is reported as mean ± spread.
- **Hardware.** Everything runs on one RTX 4070 Ti (12 GB).

## Status and findings so far (2026-11-29)

| Milestone | What | Result |
|---|---|---|
| M0–M3 | Synthetic world, DINOv2 probes, Reasoner harness, blind baseline | DINOv2 layer 4 encodes color, shape and position almost perfectly. Blind baseline 0.35 (= always guessing the most common answer). |
| M4 | Embedding channel, unsteered | Works only after an *alignment* stage, in which the channel first learns to make the frozen Reasoner describe the scene. Then 8 slots reach 0.77 test accuracy on average (0.62–0.86 across seeds, depending on how well alignment went); with 1–4 slots, accuracy is only ~0.5. |
| M5 | E2: steering | Steering helps enormously: **1 steered slot (0.90) beats 8 unsteered slots (0.77)**. But the Reasoner's internal state did **not** beat plain word embeddings, a pre-registered "weakened" outcome. A likely ceiling effect: on these questions the words already say what to look at. |
| M6 | E1: text channel | With a frozen Reasoner, **text wins or ties**. Unsteered: written descriptions beat embeddings, e.g. 2 slots 0.63 vs 0.52, 8 slots 0.92 vs 0.77. Steered: 1 embedding slot (0.91) is ahead of a learned question-aware describer's 1 phrase (0.76) on test, in every seed but not by the pre-registered margin, and it loses that lead on held-out combinations. A perfect question-aware description would beat it (0.97 vs 0.91 at 2 slots). Text decoded from the Visualizer's own slots answers better than the slots themselves (0.92 vs 0.77 at 8 slots): the information is there, but the frozen Reasoner reasons better over words. Embeddings do win on counting at 1–2 slots. |
| E2b | E2 on questions where words aren't enough | **The Reasoner's internal state matters when the question must be understood.** "What color is the circle that is above the star?" vs "What color is the star that the circle is above?" use the same words, so word-embedding steering scores 0.59; steering from the Reasoner's hidden state scores **1.00**. But a simple pooled readout of hidden states does as well as learned intention tokens (pre-registered verdict: "trivial"). Questions about never-seen referents ("the color of a lemon") couldn't separate the sources: even a perfect text description scores only 0.65 there. With state-based steering, **one** embedding slot matches a full perfect text description (0.87 vs 0.86). |
| E1b | E1 again, with an adaptable Reasoner (identical LoRA in every condition) | Running. Tests whether text's lead comes from the Reasoner being frozen and native to text. |

Details, numbers and caveats: [`docs/decisions.md`](docs/decisions.md).

## Repository layout

```
cfm/world/        scene generator, renderer, question programs, descriptions (shapes_v1 and E2b)
cfm/visualizer/   DINOv2 wrapper, cached features, resampler
cfm/reasoner/     frozen Qwen3 with "sockets": slot inputs, hidden-state readout, generation
cfm/comms/        channels (blind, latent, text), projector, steering
cfm/train.py      one training loop for every experiment, driven by configs/*.yaml
scripts/          data generation, probes, sweeps, results tables and plots
docs/decisions.md pre-registered criteria + decision and results log
```

## Running it

Requires [uv](https://docs.astral.sh/uv/) and a CUDA GPU. If your shell sets `PYTHONPATH` (ROS does), prefix commands with `env -u PYTHONPATH`.

```bash
uv sync
uv run python scripts/generate_data.py          # data/shapes_v1: images, scene graphs, questions
uv run python scripts/generate_e2b.py           # E2b question set for the same images
uv run python scripts/cache_features.py         # DINOv2 layer-4 patch features
uv run pytest                                   # sanity checks (world, models, gradients, generation)

uv run python -m cfm.train configs/a_blind.yaml # one run: blind baseline (~3 min)
uv run python scripts/m5_sweep.py               # E2 sweep (~12 h); m6_sweep.py, e2b_sweep.py likewise
uv run python scripts/results_table.py --match e2_ --split test
```

Run outputs (checkpoints, metrics, TensorBoard logs) go to `experiments/`, which is not committed.

## Roadmap

Planned for 0.2 and later, once 0.1's questions are answered:
- **Multi-round exchange:** the Reasoner looks, updates its intention, and looks again.
- **Text and embeddings together:** the Visualizer sends a short description ("thinking aloud") alongside embedding slots (a "subconscious" signal). M6 suggests the two are complementary: text did better on spatial relations and unseen combinations, while embeddings did better on counting with 1–2 slots.
- **A Rememberer:** stores Visualizer messages and replays them later, a test of whether the learned channel works as a reusable "common language".
- **Real images.**
- **An action system.**
