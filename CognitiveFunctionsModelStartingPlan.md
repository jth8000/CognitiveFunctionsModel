I've consolidated the discussion into a research and implementation brief intended to be handed directly to Claude. It includes the original hypothesis, proposed cognitive architecture, subsystem responsibilities, initial model choices, hardware constraints, development roadmap, training strategy, and unresolved research questions.

I also included instructions for Claude to act as a technical collaborator: challenge assumptions, identify implementation problems, and help refine the architecture rather than simply accepting the proposal.

# Distributed Cognitive Architecture for Embodied AI

## Research Hypothesis and Initial Implementation Proposal

**Project status:** Early-stage research concept\
**Prototype:** 0.1 — Latent Communication and Visual Memory\
**Development environment:** Linux Mint, NVIDIA RTX 4070 Ti, 32 GB RAM\
**Primary objective:** Investigate whether specialized neural subsystems can learn to communicate and coordinate through latent representations, producing a more integrated form of AI cognition.

---

# 1. Executive Summary

The central hypothesis is that a more capable form of embodied AI may be developed through a distributed cognitive architecture consisting of specialized, continuously interacting neural subsystems.

Current AI agents commonly use a large language model (LLM) as their central intelligence, with perception, memory, and action implemented as tools, APIs, or externally defined services.

This architecture is effective for discrete tasks, but may limit the development of persistent, adaptive agents that maintain an ongoing relationship with their environment.

An alternative is to organize AI around cognitive functions rather than externally defined software tasks.

The proposed architecture consists initially of three primary neural subsystems:

- **Reasoner:** Interprets goals, develops intentions, deliberates, directs attention, and coordinates activity.
- **Visualizer:** Processes sensory information and maintains useful representations of the environment.
- **Rememberer:** Stores, retrieves, associates, and updates information and experiences.

An additional action subsystem would eventually translate intentions into actions and evaluate their consequences.

The subsystems would communicate through learned latent representations rather than relying primarily on natural-language instructions or manually programmed tool calls.

Their communication protocols would be jointly optimized through task performance, environmental feedback, and external supervision.

The goal is to develop a system in which specialized neural components learn not only their individual functions, but also how to communicate, coordinate, and influence one another.

The resulting architecture would operate continuously, maintaining an evolving internal representation of its environment and using experience to improve its behavior.

# 2. Theoretical Hypothesis

## 2.1 Functional specialization

Human cognition is not implemented by one general-purpose processor. Different neural systems perform specialized functions while communicating through distributed neural activity.

This project takes inspiration from that organization.

Rather than attempting to reproduce the biological brain literally, the proposal is to develop digital approximations of important cognitive functions.

Potential subsystems include:

| Subsystem     | Cognitive function                                              |
| ------------- | --------------------------------------------------------------- |
| Reasoner      | Deliberation, interpretation, intention, planning               |
| Visualizer    | Perception, spatial understanding, environmental awareness      |
| Rememberer    | Episodic memory, associations, retrieval, contextual continuity |
| Action system | Motor control, action selection, outcome evaluation             |

These functions would not necessarily correspond one-to-one with particular brain regions.

Neuroscience provides inspiration for functional specialization, recurrent processing, attention, and distributed communication.

## 2.2 Learned latent communication

The central architectural proposition is that subsystems should communicate through learned representations.

For example:

1. The reasoner receives a user request.
2. It develops an internal representation of its intention.
3. That representation is communicated to the visualizer and rememberer.
4. The visualizer processes the environment in light of the intention and relevant memories.
5. The rememberer retrieves or updates relevant information.
6. Both return latent representations to the reasoner.
7. The reasoner integrates these representations into its ongoing computation.
8. The process repeats as necessary.

The communication representations do not necessarily need to be human-readable.

The receiving subsystem only needs to learn how to interpret and use them correctly.

This raises three distinct requirements:

- **Human interpretability:** Whether a human can understand what a representation means.
- **System interpretability:** Whether the receiving subsystem can use the representation correctly.
- **Grounded correctness:** Whether the information and resulting interpretation correspond to external reality.

The latter two are essential. Human interpretability would be useful for debugging but is not necessarily required.

## 2.3 Joint optimization

The subsystems should be trained not only on their individual tasks, but also on whether their communication is useful to the overall system.

For example, if the visualizer sends a representation corresponding to a truck but the reasoner interprets it as a car, the system should receive feedback that helps correct the failure.

Training should consider:

- Accuracy of the final result.
- Quality of individual subsystem outputs.
- Whether communication representations are correctly interpreted.
- Whether retrieved memories are useful.
- Whether the system appropriately directs attention.
- Whether the system recognizes uncertainty.
- Whether repeated interactions improve performance.

An important concern is that subsystems might learn to agree with one another without representing reality accurately.

Therefore, internal agreement cannot be the sole optimization objective. External grounding, prediction accuracy, and independent evaluation are necessary.

## 2.4 Distributed attention and autonomous activity

The reasoner should not necessarily be the only subsystem that determines what information is important.

The reasoner may direct attention by sending learned signals to other subsystems.

However, the visualizer or rememberer should also be capable of independently identifying significant information and requesting attention.

For example:

- The visualizer detects an unexpected event and requests attention.
- The rememberer retrieves an important related experience.
- The reasoner changes its focus based on these inputs.
- An urgent event can interrupt ongoing processing.

This suggests distinguishing between two communication functions:

1. **Information:** What a subsystem perceives, remembers, or infers.
2. **Attention/control:** What another subsystem should focus on or investigate.

These may be represented through separate latent channels.

# 3. Proposed Architecture

## 3.1 Reasoner

The reasoner is initially envisioned as a relatively small LLM with access to its intermediate hidden representations.

The important idea is to expose an internal representation of its developing intention before that intention is converted into explicit language.

For example, given:

"Describe the car in this photograph, including its type, make, model, and color."

The reasoner should develop an internal representation of what it wants to accomplish before generating an explicit plan such as:

"I need to identify the car, determine its type, make, model, and color."

The intention representation would be communicated directly to the other subsystems.

Potential outputs:

- Intention representations.
- Attention representations.
- Current reasoning state.
- Final natural-language responses.

Potential inputs:

- User prompts.
- Visualizer representations.
- Rememberer representations.
- Previous reasoning state.
- Feedback from the action system.

An initial experiment would introduce learned intention tokens into a pretrained transformer. The hidden states at these token positions could serve as task-conditioned intention representations.

Multiple layers should be investigated rather than assuming one particular hidden state is sufficient.

Intention, attention, and reasoning state may require separate representations.

**Initial model candidate:** Qwen3 4B, with Qwen3 1.7B as a smaller development alternative.

The model would initially be frozen, with trainable intention tokens and projection adapters.

A direct Hugging Face Transformers implementation is preferable to relying exclusively on Ollama, because intermediate activations and trainable components need to be accessible.

## 3.2 Visualizer

The visualizer should not primarily be a language-generation model.

Its purpose is to process sensory information and generate useful internal representations that other cognitive systems can interpret.

Potential capabilities:

- Object and feature perception.
- Shape and appearance representation.
- Spatial relationships.
- Scene understanding.
- Visual attention.
- Recognition across viewpoints.
- Temporal changes and motion.
- Uncertainty estimation.

The visualizer should receive:

- Raw visual input.
- Reasoner intention representations.
- Reasoner attention representations.
- Relevant memory representations.

It should return learned perceptual representations rather than requiring textual descriptions.

**Initial model candidate:** DINOv2 ViT-S/14.

DINOv2 is a self-supervised visual foundation model that provides image and patch-level features without requiring textual output.

The initial implementation would freeze DINOv2 and train a small adapter to compress its patch representations into a sequence of latent communication tokens.

An example:

Image → DINOv2 → Patch embeddings → Learned adapter → Shared latent representations.

The initial visualizer should be evaluated on whether its representations preserve useful visual information, rather than merely whether they can be translated into language.

## 3.3 Rememberer

The rememberer is the subsystem most likely to require a custom architecture.

Its responsibilities include:

- Recording incoming information.
- Deciding what to retain.
- Maintaining working memory.
- Retrieving relevant experiences.
- Associating related information.
- Updating existing memories.
- Providing contextual representations to other subsystems.

It should receive information from both the reasoner and visualizer.

It should also be capable of independently determining that something is worth remembering.

The proposed initial architecture is a hybrid neural and persistent-storage system.

Potential components:

| Component          | Proposed implementation             |
| ------------------ | ----------------------------------- |
| Memory encoder     | MLP with GELU                       |
| Memory keys        | Learned projection                  |
| Memory values      | Learned projection                  |
| Write gate         | Linear layer with sigmoid           |
| Working memory     | GRU                                 |
| Retrieval          | Attention-based retrieval           |
| Output adapter     | Projection into shared latent space |
| Persistent storage | SQLite                              |
| Vector search      | FAISS                               |

The GRU would maintain a compact working-memory state. It would not be responsible for holding all long-term memories.

Persistent storage would hold individual memory records, including learned representations, timestamps, source information, confidence, and relationships.

The retriever would use learned queries to identify relevant memories and combine their representations.

An important distinction is that the rememberer should not become merely a conventional vector database. The goal is to investigate learned memory encoding, retrieval, updating, and contextual association.

## 3.4 Action system

Not included in the first prototype.

Eventually, the action system should:

- Translate intentions into actions.
- Maintain an understanding of available actions.
- Predict potential consequences.
- Execute actions.
- Observe the results.
- Report outcomes and errors to other subsystems.

This closes the perception–cognition–action loop:

Perception → Reasoning → Action → Environment → Perception.

# 4. Shared Communication Architecture

The subsystems may have different internal neural architectures and different embedding dimensions.

They should not necessarily be forced to use identical representations internally.

Instead, learned projection layers would translate their internal representations into a shared communication space.

For example:

- Reasoner internal dimension: Dr.
- Visualizer internal dimension: Dv.
- Rememberer internal dimension: Dm.
- Shared communication dimension: Ds.

Each subsystem would have adapters for translating into and out of the shared space.

The initial shared communication space could use 256-dimensional tokens.

This is a provisional hyperparameter, not an assumed optimal dimension.

The shared space should support multiple kinds of information:

- Semantic representations.
- Spatial representations.
- Temporal representations.
- Episodic representations.
- Intentional representations.
- Attention and control representations.

It should not require all information to be compressed into one universal vector.

Structured information and raw sensory data should remain available when exact details are needed.

## Recurrent communication

The architecture should eventually support continuous, recurrent communication.

The reasoner sends intention and attention representations.

The visualizer and rememberer return information.

Those outputs influence the reasoner's subsequent internal state.

The reasoner can then update its intention and direct additional processing.

The visualizer and rememberer can also communicate directly with each other.

For the initial prototype, a central Python orchestrator will manage execution. However, the neural communication itself should be learned rather than manually translated into natural-language instructions.

# 5. Initial Hardware and Software

Current hardware:

- NVIDIA GeForce RTX 4070 Ti, 12 GB VRAM.
- 32 GB system RAM.
- Linux Mint.
- AMD Ryzen 7 processor.

The 12 GB VRAM constraint makes training large models from scratch impractical, but it is sufficient for a prototype using frozen pretrained models and small trainable adapters.

Recommended stack:

| Component            | Technology                |
| -------------------- | ------------------------- |
| Programming language | Python 3.11               |
| Neural framework     | PyTorch                   |
| Model loading        | Hugging Face Transformers |
| Reasoner             | Qwen3                     |
| Visualizer           | DINOv2                    |
| Memory               | Custom PyTorch network    |
| Persistent storage   | SQLite                    |
| Vector retrieval     | FAISS                     |
| Experiment tracking  | TensorBoard               |
| GPU acceleration     | CUDA through PyTorch      |

Use mixed precision where appropriate.

Avoid loading multiple large models into GPU memory simultaneously if unnecessary. Models can be run sequentially, with intermediate outputs stored for training.

# 6. Initial Prototype: Image Understanding and Latent Communication

The first prototype should be intentionally narrow.

Its purpose is to test the communication hypothesis without introducing desktop interaction, autonomous action, or a complicated environment.

## Task

The user supplies a photograph and asks the system to describe an object.

Example:

"Describe the car in this photograph, including its type, make, model, and color."

## Initial workflow

1. The reasoner interprets the prompt.
2. It generates task-conditioned intention representations.
3. The visualizer receives the photograph and intention representations.
4. The visualizer generates latent perceptual representations.
5. The reasoner receives those representations.
6. The reasoner produces a textual description.
7. An external evaluator compares the answer against ground truth.
8. Training updates the relevant adapters and communication interfaces.

Initially, the rememberer can be excluded from the first experiment. It should be integrated once the reasoner–visualizer connection works.

## Visualizer implementation

DINOv2 ViT-S/14 produces 384-dimensional patch representations.

At 224 × 224 input resolution, there are 256 image patches.

A small learned adapter could compress those representations into eight 256-dimensional latent tokens.

Example architecture:

DINOv2 (frozen)\
→ Patch representations\
→ Learned projection\
→ Latent query attention\
→ Eight shared-space tokens.

## Reasoner implementation

Load Qwen3 through Hugging Face Transformers.

Expose intermediate hidden states.

Introduce trainable intention tokens that are processed alongside the user's prompt.

The hidden states at those token positions become the reasoner's intention representations.

Train the intention interface and projection layers while keeping most or all of the pretrained LLM frozen.

The reasoner's outputs should eventually include:

- Intention tokens.
- Attention tokens.
- Reasoning state.
- Natural-language response.

## Communication

The visualizer's output must be projected into the reasoner's input embedding dimension.

The resulting continuous tokens can be incorporated into the reasoner's transformer using its `inputs_embeds` interface.

The objective is to let the reasoner interpret visual information directly through learned latent communication.

# 7. Training Strategy

The initial approach should be staged.

Do not attempt joint training of every subsystem immediately.

### Stage 1: Visual representation

Load DINOv2, extract patch representations, and train the visual adapter.

Evaluate whether useful information is retained in the compressed tokens.

### Stage 2: Intention representation

Load Qwen3 and experiment with intermediate hidden states and learned intention tokens.

Evaluate whether the resulting representations are useful for guiding visual processing.

### Stage 3: Latent communication

Connect the visualizer and reasoner.

Train the adapters using image-description datasets.

Keep the pretrained models frozen.

### Stage 4: Memory

Implement the custom rememberer and test persistent storage, retrieval, and working memory.

### Stage 5: Recurrent communication

Allow the reasoner, visualizer, and rememberer to exchange representations over multiple iterations.

Evaluate whether repeated interaction improves performance.

### Stage 6: Joint optimization

Experiment with jointly training communication interfaces and selected subsystem parameters.

Investigate whether the systems develop more useful representations and coordination behavior.

## Training objectives

Potential objectives include:

- Final task accuracy.
- Caption-generation loss.
- Visual representation preservation.
- Cross-subsystem communication consistency.
- Memory retrieval accuracy.
- Prediction accuracy.
- Attention efficiency.
- Uncertainty calibration.

External supervision is important.

The system should not be rewarded merely because its subsystems agree with each other.

# 8. Evaluation and Experimental Design

The most important question is whether latent communication provides an advantage over explicit natural-language communication.

Compare at least three configurations:

**A. Text-only baseline**

The reasoner receives the user prompt without visualizer latent representations.

**B. Natural-language communication**

The visualizer's information is translated into a textual description before reaching the reasoner.

**C. Learned latent communication**

The reasoner receives visualizer representations through learned projection layers.

Evaluate:

- Description accuracy.
- Object identification.
- Attribute accuracy.
- Ability to identify uncertainty.
- Generalization to unfamiliar images.
- Performance with ambiguous images.
- Whether repeated processing improves results.

For memory experiments, compare:

- No persistent memory.
- Conventional vector retrieval.
- Learned memory encoder and retriever.
- Learned memory with recurrent working state.

For joint training, investigate whether overall performance improves beyond what can be achieved by training each subsystem independently.

# 9. Proposed Development Structure

```
cognitive-ai/
│
├── configs/
│   └── prototype.yaml
│
├── models/
│   ├── reasoner/
│   │   ├── model.py
│   │   └── intention.py
│   │
│   ├── visualizer/
│   │   ├── encoder.py
│   │   └── adapter.py
│   │
│   └── rememberer/
│       ├── encoder.py
│       ├── memory.py
│       ├── retriever.py
│       └── working_state.py
│
├── communication/
│   ├── latent_space.py
│   ├── projections.py
│   └── messages.py
│
├── storage/
│   ├── database.py
│   └── vector_store.py
│
├── training/
│   ├── train_visualizer.py
│   ├── train_reasoner.py
│   ├── train_memory.py
│   └── train_joint.py
│
├── evaluation/
│   ├── caption_metrics.py
│   ├── retrieval_metrics.py
│   └── communication_metrics.py
│
├── datasets/
├── experiments/
└── main.py
```

The subsystems should remain modular and communicate through documented interfaces.

The orchestrator should not become responsible for interpreting every message. Its job is to manage execution, routing, and synchronization.

# 10. Open Research Questions

These questions should guide further development.

1. Can an LLM's intermediate hidden states provide a useful representation of its developing intention?
2. Should intention, attention, and reasoning state be separate latent representations?
3. Can a visualizer learn useful perceptual representations specifically for another subsystem to interpret?
4. Can independently trained neural systems develop a shared communication protocol through joint optimization?
5. How can communication errors be detected and attributed to individual subsystems?
6. How should memory be represented, updated, and retrieved?
7. Can subsystems autonomously identify important information and request attention?
8. How should attention and computational resources be allocated dynamically?
9. Does recurrent interaction produce capabilities that isolated subsystems do not possess?
10. Does latent communication provide meaningful advantages over conventional multimodal architectures and natural-language tool interfaces?

# 11. Related Research Areas

These are useful conceptual connections to investigate, not established validations of the proposed architecture.

- Global Workspace Theory.
- Predictive Processing.
- Active Inference.
- Hierarchical Reinforcement Learning.
- Self-supervised representation learning.
- Contrastive learning.
- Vision transformers.
- Perceiver and Perceiver IO.
- Recurrent neural networks and state-space models.
- Differentiable memory architectures.
- Learned attention and routing.
- World models.
- Vision-language-action models.
- Multi-agent and modular neural architectures.

Particular attention should be paid to work on learned communication protocols, latent interfaces, recurrent cognition, and differentiable memory.

# 12. Instructions for Further Development

The purpose of this document is to establish a research direction, not to claim that the architecture is already validated or that every implementation decision is settled.

The next objective is to turn the proposal into a technically sound and achievable development plan.

Please act as a critical technical collaborator.

In particular:

1. Evaluate whether the proposed architecture is internally coherent.
2. Identify existing research and architectures that already address similar problems.
3. Distinguish genuinely novel hypotheses from established techniques.
4. Challenge questionable assumptions, especially concerning latent communication and LLM hidden states.
5. Recommend practical implementations that fit the available hardware.
6. Identify simpler experiments that could falsify or validate the central hypothesis.
7. Help design the rememberer architecture in greater technical detail.
8. Explain unfamiliar ML concepts as necessary; the project author has software engineering experience but is not an ML engineer or researcher.
9. Avoid prematurely expanding the project into a complete autonomous agent.
10. Preserve the distinction between the long-term cognitive architecture and the narrow initial prototype.

**Immediate priority:** Develop the first working experiment connecting a pretrained visual encoder to a small LLM through learned latent communication, with intention representations exposed from the reasoner.

The first milestone should be small enough to implement and evaluate on an RTX 4070 Ti with 12 GB VRAM and 32 GB system RAM.

The ultimate research question is whether a collection of specialized neural systems can learn to communicate, coordinate, and maintain an integrated understanding of an environment, producing a more flexible form of embodied AI than an LLM-centered tool architecture.

I'd give Claude this document as the starting context, then ask it to critique the architecture before writing code. In particular, I'd have it investigate whether the proposed intention-token approach and joint latent training are technically sound, and whether there are existing architectures we should learn from rather than reinvent.

One thing I'd be keen to preserve throughout the project: **don't let implementation convenience quietly redefine the hypothesis.** The initial prototype is a test of the larger idea, not the final architecture.
