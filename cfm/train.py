"""One training loop for every experiment, driven by a YAML config.

Only the channel's parameters (incl. intention tokens and steering) are
trained. The LLM and DINOv2 stay frozen. The loss is the cross-entropy on
answer tokens.

Usage:
  uv run python -m cfm.train configs/a_blind.yaml [--set key=value ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import faulthandler
import json
import math
import random
import signal
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from cfm.comms.channels import BlindChannel, LatentChannel, PatchChannel
from cfm.comms.text import TextMessages, focus_examples, shuffle_contexts
from cfm.evaluate import format_summary, majority_baseline, summarize
from cfm.reasoner.model import Reasoner
from cfm.visualizer.features import FeatureStore
from cfm.world.dataset import load_questions, load_scenes
from cfm.world.describe import full_description

DESCRIBE_Q = "Describe the image."


def description_examples(split: str, root: Path) -> list[dict]:
    """One example per image: question "Describe the image.", answer = full scene description."""
    return [{"image_id": i, "type": "describe", "question": DESCRIBE_Q, "answer": full_description(sc)}
            for i, sc in sorted(load_scenes(split, root).items())]  # fmt: skip


@dataclass
class Config:
    name: str
    llm: str = "Qwen/Qwen3-0.6B-Base"
    grad_checkpointing: bool = False
    channel: str = "blind"  # blind (config A) | latent (M4+) | patches (diagnostic upper bound)
    n_slots: int = 8
    # latent channel
    features: str = "dinov2-small_L4"
    d_shared: int = 256
    resampler_layers: int = 2
    heads: int = 4
    # steering (M5, E2): none | words | hidden | intent (cfm/comms/steering.py)
    steer: str = "none"
    steer_layer: int = 14  # LLM layer read for hidden/intent (0 = input embeddings, 28 = last)
    n_intent: int = 4  # number of learned intention tokens
    steer_hidden: int = 512
    # text channel (M6, E1): the Reasoner also reads "Description: <text>" (cfm/comms/text.py)
    text: str = "none"  # none | generic | focused
    text_budgets: tuple[int, ...] = (1, 2, 4, 8, 0)  # objects per message, sampled per training example; 0 = all
    describer_texts: str | None = None  # dir of describer outputs ({split}.json), evaluated alongside oracle text
    train_task: str = "qa"  # qa | focus_describe (train the focused describer instead of answering)
    questions: str = "questions"  # question set: questions (shapes_v1) | e2b_questions (E2b, same images)
    # adaptable Reasoner (E1b): LoRA rank (0 = frozen). Trained in the QA stage only, with its own learning
    # rate and schedule (warmup + cosine over the QA steps), identical for every channel type.
    lora_rank: int = 0
    lora_alpha: float = 32.0
    lora_lr: float = 2e-4
    lora_warmup: int = 100  # LoRA's own warmup, so its schedule is identical whatever the channel config says
    # optimization
    lr: float = 3e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    epochs: float = 1.0
    warmup_steps: int = 50
    eval_every: int = 500
    eval_max: int = 2000  # val examples used for the periodic evals during training
    # Alignment pre-stage: before question-answering, train the channel to make the Reasoner
    # reproduce the full scene description (~30 supervised tokens per image instead of 1-3).
    align_epochs: float = 0.0  # passes over the training *images*; 0 = no pre-stage
    stop_after_align: bool = False  # run only the pre-stage (to produce channel_aligned.pt)
    # Start from another run's channel_aligned.pt instead of aligning again (M5: every steering
    # source starts from the same aligned Visualizer). The LR schedule resumes where that run's
    # alignment ended; the optimizer is fresh, so it warms up again over warmup_steps.
    init_from: str | None = None
    train_max: int | None = None  # use only the first N training questions (overfit check)
    final_splits: tuple[str, ...] = ("val", "test", "heldout")
    seed: int = 0
    data_root: str = "data/shapes_v1"
    out_dir: str = "experiments"

    @classmethod
    def load(cls, path: str, overrides: list[str]) -> Config:
        d = yaml.safe_load(Path(path).read_text())
        while "base" in d:  # inherit another config's values (path relative to the working directory)
            base = yaml.safe_load(Path(d.pop("base")).read_text())
            d = {**base, **d}  # a base may itself have a base; the loop resolves the chain
        names = {f.name for f in dataclasses.fields(cls)}
        for kv in overrides:
            k, v = kv.split("=", 1)
            assert k in names, f"unknown config key {k!r}"
            d[k] = yaml.safe_load(v)
        for k in ("final_splits", "text_budgets"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_channel(cfg: Config, reasoner: Reasoner) -> torch.nn.Module:
    if cfg.channel == "blind":
        return BlindChannel(reasoner, cfg.n_slots, seed=cfg.seed)
    if cfg.channel == "latent":
        return LatentChannel(reasoner, cfg.n_slots, cfg.d_shared, cfg.resampler_layers, cfg.heads,
                             steer=cfg.steer, steer_layer=cfg.steer_layer, n_intent=cfg.n_intent,
                             steer_hidden=cfg.steer_hidden, seed=cfg.seed)  # fmt: skip
    assert cfg.steer == "none", "steering needs the latent channel"
    if cfg.channel == "patches":
        return PatchChannel(reasoner, cfg.n_slots, pool=16 // int(cfg.n_slots**0.5), d_shared=cfg.d_shared)
    raise ValueError(f"unknown channel {cfg.channel!r}")


@dataclass
class Setup:
    """Everything needed to run a batch."""

    reasoner: Reasoner
    channel: torch.nn.Module
    store: FeatureStore | None
    n_slots: int

    def slots(self, examples: list[dict], shuffle_images: bool = False, shuffle_intent: bool = False) -> torch.Tensor:
        feats = None
        if self.channel.uses_images:
            feats = self.store.get([e["image_id"] for e in examples], shuffle=shuffle_images)
        kw = {"shuffle_intent": True} if shuffle_intent else {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.channel(examples, feats, **kw)

    def run(self, examples: list[dict], shuffle_images: bool = False, shuffle_intent: bool = False):
        contexts = [e["context"] for e in examples] if "context" in examples[0] else None
        batch = self.reasoner.build_batch([e["question"] for e in examples], [e["answer"] for e in examples],
                                          self.n_slots, contexts)  # fmt: skip
        return self.reasoner.answer_loss(batch, self.slots(examples, shuffle_images, shuffle_intent))


def batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


@torch.no_grad()
def evaluate(s: Setup, examples: list[dict], shuffle_images: bool = False, shuffle_intent: bool = False,
             batch_size: int = 128) -> tuple[dict, float]:  # fmt: skip
    s.channel.eval()
    correct, losses = [], []
    for chunk in batches(examples, batch_size):
        loss, em = s.run(chunk, shuffle_images, shuffle_intent)
        correct += em.tolist()
        losses.append(loss.item() * len(chunk))
    s.channel.train()
    return summarize(examples, correct), sum(losses) / len(examples)


@torch.no_grad()
def check_generation_agreement(s: Setup, examples: list[dict]) -> dict:
    """Compare one-pass exact match with real greedy generation (see Reasoner docstring)."""
    s.channel.eval()
    _, em = s.run(examples)
    slots = s.slots(examples)
    gen = []
    for i, e in enumerate(examples):
        text, finished, _ = s.reasoner.generate(e["question"], slots[i] if s.n_slots else None, e.get("context"))
        gen.append(finished and text == e["answer"])
    s.channel.train()
    one = em.tolist()
    return {"one_pass_em": sum(one) / len(one), "generation_em": sum(gen) / len(gen),
            "agree": sum(a == b for a, b in zip(one, gen)) / len(one)}  # fmt: skip


def lr_at(step: int, total: int, warmup: int) -> float:
    """Linear warmup, then cosine decay to 10% of the peak."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


# Fields that must match between a run and the checkpoint it starts from (init_from):
# they determine the aligned channel and the LR schedule being resumed.
PROTOCOL_KEYS = ("llm", "channel", "n_slots", "features", "d_shared", "resampler_layers", "heads", "lr",
                 "weight_decay", "batch_size", "align_epochs", "epochs", "warmup_steps", "seed", "data_root")  # fmt: skip


def load_aligned(cfg: Config, channel: torch.nn.Module) -> None:
    path = Path(cfg.init_from)
    src = yaml.safe_load((path.parent / "config.yaml").read_text())
    diff = {k: (src.get(k), getattr(cfg, k)) for k in PROTOCOL_KEYS if src.get(k) != getattr(cfg, k)}
    assert not diff, f"{path} was trained with a different protocol: {diff}"
    missing, unexpected = channel.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith(("steer_source.", "steering.")) for k in missing), missing
    print(f"loaded aligned channel from {path} (new, untrained: {len(missing)} steering tensors)")


@torch.no_grad()
def report_alignment(s: Setup, val_describe: list[dict]) -> dict:
    dsum, dloss = evaluate(s, val_describe)
    print(f"alignment: val description loss {dloss:.3f}, "
          f"exact full-scene descriptions {dsum['by_type']['describe']:.3f}", flush=True)  # fmt: skip
    s.channel.eval()
    demo_slots = s.slots(val_describe[:2])
    for e, sl in zip(val_describe[:2], demo_slots):
        print(f"  true: {e['answer']}\n  said: {s.reasoner.generate(DESCRIBE_Q, sl, max_new=60)[0]}")
    s.channel.train()
    return {"val_describe_loss": dloss, "val_describe_exact": dsum["by_type"]["describe"]}


def final_eval_text(s: Setup, cfg: Config, msgs: TextMessages, all_train: list[dict], metrics: dict) -> None:
    """Every split x source (oracle, describer) x budget. metrics["splits"][split] holds the oracle text
    with no budget limit (B-oracle), with a shuffled-description control."""
    sources = ["oracle"] + (["describer"] if cfg.describer_texts else [])
    budgets = sorted(set(cfg.text_budgets) | {0}, key=lambda b: b or 1_000)
    metrics["text"] = {src: {str(b): {} for b in budgets} for src in sources}
    root = Path(cfg.data_root)
    for split in cfg.final_splits:
        qs = load_questions(split, root, cfg.questions)
        for src in sources:
            for b in budgets:
                summ, vloss = evaluate(s, msgs.attach(qs, b, src))
                summ["loss"] = vloss
                metrics["text"][src][str(b)][split] = summ
                print(format_summary(f"{split:<8s}{src:>10s} B={b or 'all'}", summ), flush=True)
        full = dict(metrics["text"]["oracle"]["0"][split])
        full["majority_baseline"] = majority_baseline(all_train, qs)["overall"]
        shuf, _ = evaluate(s, shuffle_contexts(msgs.attach(qs, 0)))
        full["shuffled_text"] = shuf
        print(format_summary(f"{split:<8s}  shuffled descriptions", shuf), flush=True)
        metrics["splits"][split] = full


def train(cfg: Config) -> dict:
    seed_everything(cfg.seed)
    out = Path(cfg.out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))
    root = Path(cfg.data_root)

    reasoner = Reasoner(cfg.llm, grad_checkpointing=cfg.grad_checkpointing)
    lora_params = reasoner.enable_lora(cfg.lora_rank, cfg.lora_alpha) if cfg.lora_rank else []
    channel = build_channel(cfg, reasoner).to(reasoner.device)
    if cfg.init_from:
        load_aligned(cfg, channel)
    store = FeatureStore(root, cfg.features, reasoner.device) if channel.uses_images else None
    s = Setup(reasoner, channel, store, cfg.n_slots)
    params = [p for p in channel.parameters() if p.requires_grad]
    n_steer = sum(p.numel() for n, p in channel.named_parameters() if n.startswith(("steer_source.", "steering.")))
    print(f"trainable parameters: {sum(p.numel() for p in params):,} (steering: {n_steer:,})"
          + (f" + Reasoner LoRA {sum(p.numel() for p in lora_params):,}" if lora_params else ""))  # fmt: skip

    all_train = load_questions("train", root, cfg.questions)
    train_qs = all_train[: cfg.train_max] if cfg.train_max else all_train
    rng = random.Random(cfg.seed)
    val_probe = rng.sample(load_questions("val", root, cfg.questions), cfg.eval_max)
    if cfg.train_task == "focus_describe":
        scenes = {**load_scenes("train", root), **load_scenes("val", root)}
        train_qs, val_probe = focus_examples(train_qs, scenes), focus_examples(val_probe, scenes)
    else:
        assert cfg.train_task == "qa", cfg.train_task
    msgs = TextMessages(cfg.text, root) if cfg.text != "none" else None
    if msgs:
        if cfg.describer_texts:
            msgs.load_written(Path(cfg.describer_texts), cfg.final_splits)
        val_probe = msgs.attach(val_probe, [rng.choice(cfg.text_budgets) for _ in val_probe])

    steps_per_epoch = math.ceil(len(train_qs) / cfg.batch_size)
    qa_steps = max(1, round(steps_per_epoch * cfg.epochs))
    align_qs = description_examples("train", root) if cfg.align_epochs else []
    align_steps = round(math.ceil(len(align_qs) / cfg.batch_size) * cfg.align_epochs)
    total = align_steps + qa_steps
    assert align_steps or not (cfg.stop_after_align or cfg.init_from), "needs align_epochs > 0"
    # With init_from, the alignment steps were done by another run: resume the schedule after them.
    start = align_steps if cfg.init_from else 0
    val_describe = description_examples("val", root)[:500] if align_steps else []
    if align_steps:
        print(f"alignment pre-stage: {align_steps} steps on scene descriptions"
              f"{' (done already: init_from)' if start else ''}, then {qa_steps} QA steps")  # fmt: skip
    alignment: dict = {}
    if start:
        alignment = report_alignment(s, val_describe)  # sanity check that the checkpoint loaded correctly

    def lr_factor(i: int) -> float:  # i = optimizer steps taken in this process
        f = lr_at(start + i, total, cfg.warmup_steps)
        return f * min(1.0, (i + 1) / cfg.warmup_steps) if start else f  # fresh optimizer: warm up again

    def lora_factor(i: int) -> float:  # LoRA adapts in the QA stage only, on the same schedule in every run
        q = start + i - align_steps
        return 0.0 if q < 0 else lr_at(q, qa_steps, cfg.lora_warmup)

    groups = [{"params": params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}]
    if lora_params:
        groups.append({"params": lora_params, "lr": cfg.lora_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lr_factor, lora_factor][: len(groups)])
    tb = SummaryWriter(out / "tb")

    step, t0, run_loss, run_em = start, time.time(), 0.0, 0.0
    order: list[dict] = []
    while step < total:
        if step == align_steps and align_steps and not start:
            order = []  # switch from descriptions to questions
            alignment = report_alignment(s, val_describe)
            tb.add_scalar("val/describe_exact", alignment["val_describe_exact"], step)
            torch.save({k: v.cpu() for k, v in channel.state_dict().items()}, out / "channel_aligned.pt")
            if cfg.stop_after_align:
                break
        if not order:
            order = (align_qs if step < align_steps else train_qs)[:]
            rng.shuffle(order)
        chunk, order = order[: cfg.batch_size], order[cfg.batch_size :]
        if msgs and step >= align_steps:
            chunk = msgs.attach(chunk, [rng.choice(cfg.text_budgets) for _ in chunk])
        loss, em = s.run(chunk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if lora_params:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        sched.step()
        step += 1
        first = step == start + 1
        run_loss = loss.item() if first else 0.98 * run_loss + 0.02 * loss.item()
        run_em = em.float().mean().item() if first else 0.98 * run_em + 0.02 * em.float().mean().item()
        if step % 50 == 0:
            tb.add_scalar("train/loss", run_loss, step)
            tb.add_scalar("train/exact_match", run_em, step)
            tb.add_scalar("train/lr", sched.get_last_lr()[0], step)
            if lora_params:
                tb.add_scalar("train/lora_lr", sched.get_last_lr()[1], step)
        if step % cfg.eval_every == 0 or step == total:
            summ, vloss = evaluate(s, val_probe)
            tb.add_scalar("val/loss", vloss, step)
            tb.add_scalar("val/exact_match", summ["overall"], step)
            print(f"step {step}/{total}  train loss {run_loss:.3f} em {run_em:.3f}  |  "
                  f"val loss {vloss:.3f} em {summ['overall']:.3f}  ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip

    metrics: dict = {"config": dataclasses.asdict(cfg), "trainable_params": sum(p.numel() for p in params),
                     "steering_params": n_steer, "lora_params": sum(p.numel() for p in lora_params),
                     "steps": total, "align_steps": align_steps,
                     "alignment": alignment, "splits": {}}  # fmt: skip
    if cfg.stop_after_align:
        metrics["train_seconds"] = time.time() - t0
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        tb.close()
        print(f"\nalignment only (stop_after_align): wrote {out / 'channel_aligned.pt'}")
        return metrics

    torch.save({k: v.cpu() for k, v in channel.state_dict().items()}, out / "channel.pt")
    if lora_params:
        torch.save(reasoner.lora_state_dict(), out / "lora.pt")
    metrics["train_seconds"] = time.time() - t0
    if cfg.train_task == "focus_describe":
        summ, vloss = evaluate(s, val_probe)
        metrics["focus_describe_val"] = {"exact": summ["overall"], "loss": vloss}
        print(f"focused describer: exact focused descriptions on {len(val_probe)} val questions {summ['overall']:.3f}")
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        tb.close()
        return metrics
    agreement = check_generation_agreement(s, val_probe[:200])
    metrics["generation_check"] = agreement
    print(f"generation check on 200 val examples: one-pass EM {agreement['one_pass_em']:.3f}, "
          f"greedy-generation EM {agreement['generation_em']:.3f}, agree {agreement['agree']:.3f}")  # fmt: skip
    print("\nfinal evaluation (exact match):")
    if msgs:
        final_eval_text(s, cfg, msgs, all_train, metrics)
    for split in cfg.final_splits if not msgs else ():
        qs = train_qs if split == "train" else load_questions(split, root, cfg.questions)
        summ, vloss = evaluate(s, qs)
        summ["loss"] = vloss
        summ["majority_baseline"] = majority_baseline(all_train, qs)["overall"]
        print(format_summary(split, summ))
        if channel.uses_images:
            # Control: same questions, but each gets a different image's features.
            shuf, _ = evaluate(s, qs, shuffle_images=True)
            summ["shuffled_image"] = shuf
            print(format_summary("  shuffled image", shuf))
        if getattr(channel, "steered", False):
            # Control: right image, but the Visualizer is steered by a different question.
            shuf, _ = evaluate(s, qs, shuffle_intent=True)
            summ["shuffled_intent"] = shuf
            print(format_summary("  shuffled intent", shuf))
        metrics["splits"][split] = summ
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    tb.close()
    print(f"\nwrote {out / 'metrics.json'}")
    return metrics


def main() -> None:
    # `kill -USR1 <pid>` prints every thread's Python stack to stderr without stopping the run;
    # the sweep's stall watchdog uses it before killing a hung run (docs/decisions.md, E2b hang).
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--set", nargs="*", default=[], help="override config values, e.g. --set seed=1 lr=1e-3")
    args = p.parse_args()
    train(Config.load(args.config, args.set))


if __name__ == "__main__":
    main()
