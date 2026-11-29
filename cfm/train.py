"""One training loop for every experiment, driven by a YAML config.

Only the channel's parameters (and later the intention tokens and steering)
are trained. The LLM and DINOv2 stay frozen. The loss is the cross-entropy on
answer tokens.

Usage:
  uv run python -m cfm.train configs/a_blind.yaml [--set key=value ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from cfm.comms.channels import BlindChannel
from cfm.evaluate import format_summary, majority_baseline, summarize
from cfm.reasoner.model import Reasoner
from cfm.world.dataset import load_questions


@dataclass
class Config:
    name: str
    llm: str = "Qwen/Qwen3-0.6B-Base"
    channel: str = "blind"  # blind (config A) | latent (M4+)
    n_slots: int = 8
    lr: float = 3e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    epochs: float = 1.0
    warmup_steps: int = 50
    eval_every: int = 500
    eval_max: int = 2000  # val examples used for the periodic evals during training
    train_max: int | None = None  # use only the first N training questions (overfit check)
    final_splits: tuple[str, ...] = ("val", "test", "heldout")
    seed: int = 0
    data_root: str = "data/shapes_v1"
    out_dir: str = "experiments"

    @classmethod
    def load(cls, path: str, overrides: list[str]) -> Config:
        d = yaml.safe_load(Path(path).read_text())
        types = {f.name: f.type for f in dataclasses.fields(cls)}
        for kv in overrides:
            k, v = kv.split("=", 1)
            assert k in types, f"unknown config key {k!r}"
            d[k] = yaml.safe_load(v)
        if "final_splits" in d:
            d["final_splits"] = tuple(d["final_splits"])
        return cls(**d)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_channel(cfg: Config, reasoner: Reasoner) -> torch.nn.Module:
    if cfg.channel == "blind":
        return BlindChannel(reasoner, cfg.n_slots, seed=cfg.seed)
    raise ValueError(f"unknown channel {cfg.channel!r}")


def batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def run_batch(reasoner: Reasoner, channel: torch.nn.Module, examples: list[dict], n_slots: int):
    batch = reasoner.build_batch([e["question"] for e in examples], [e["answer"] for e in examples], n_slots)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        slots = channel(examples)
    return reasoner.answer_loss(batch, slots)


@torch.no_grad()
def evaluate(reasoner, channel, examples: list[dict], n_slots: int, batch_size: int = 128) -> tuple[dict, float]:
    channel.eval()
    correct, losses = [], []
    for chunk in batches(examples, batch_size):
        loss, em = run_batch(reasoner, channel, chunk, n_slots)
        correct += em.tolist()
        losses.append(loss.item() * len(chunk))
    channel.train()
    return summarize(examples, correct), sum(losses) / len(examples)


@torch.no_grad()
def check_generation_agreement(reasoner, channel, examples: list[dict], n_slots: int) -> dict:
    """Compare one-pass exact match with real greedy generation (see Reasoner docstring)."""
    channel.eval()
    _, em = run_batch(reasoner, channel, examples, n_slots)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        slots = channel(examples)
    gen = []
    for i, e in enumerate(examples):
        text, finished, _ = reasoner.generate(e["question"], slots[i] if n_slots else None)
        gen.append(finished and text == e["answer"])
    channel.train()
    one = em.tolist()
    return {"one_pass_em": sum(one) / len(one), "generation_em": sum(gen) / len(gen),
            "agree": sum(a == b for a, b in zip(one, gen)) / len(one)}  # fmt: skip


def lr_at(step: int, total: int, warmup: int) -> float:
    """Linear warmup, then cosine decay to 10% of the peak."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def train(cfg: Config) -> dict:
    seed_everything(cfg.seed)
    out = Path(cfg.out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))
    root = Path(cfg.data_root)

    reasoner = Reasoner(cfg.llm)
    channel = build_channel(cfg, reasoner).to(reasoner.device)
    params = [p for p in channel.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in params):,}")

    train_qs = load_questions("train", root)
    if cfg.train_max:
        train_qs = train_qs[: cfg.train_max]
    val_qs = load_questions("val", root)
    rng = random.Random(cfg.seed)
    val_probe = rng.sample(val_qs, min(cfg.eval_max, len(val_qs)))

    steps_per_epoch = math.ceil(len(train_qs) / cfg.batch_size)
    total = max(1, round(steps_per_epoch * cfg.epochs))
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, cfg.warmup_steps))
    tb = SummaryWriter(out / "tb")

    step, t0, run_loss, run_em = 0, time.time(), 0.0, 0.0
    order: list[dict] = []
    while step < total:
        if not order:
            order = train_qs[:]
            rng.shuffle(order)
        chunk, order = order[: cfg.batch_size], order[cfg.batch_size :]
        loss, em = run_batch(reasoner, channel, chunk, cfg.n_slots)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        run_loss = 0.98 * run_loss + 0.02 * loss.item() if step > 1 else loss.item()
        run_em = 0.98 * run_em + 0.02 * em.float().mean().item() if step > 1 else em.float().mean().item()
        if step % 50 == 0:
            tb.add_scalar("train/loss", run_loss, step)
            tb.add_scalar("train/exact_match", run_em, step)
            tb.add_scalar("train/lr", sched.get_last_lr()[0], step)
        if step % cfg.eval_every == 0 or step == total:
            s, vloss = evaluate(reasoner, channel, val_probe, cfg.n_slots)
            tb.add_scalar("val/loss", vloss, step)
            tb.add_scalar("val/exact_match", s["overall"], step)
            print(f"step {step}/{total}  train loss {run_loss:.3f} em {run_em:.3f}  |  "
                  f"val loss {vloss:.3f} em {s['overall']:.3f}  ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip

    torch.save({k: v.cpu() for k, v in channel.state_dict().items()}, out / "channel.pt")
    agreement = check_generation_agreement(reasoner, channel, val_probe[:200], cfg.n_slots)
    print(f"generation check on 200 val examples: one-pass EM {agreement['one_pass_em']:.3f}, "
          f"greedy-generation EM {agreement['generation_em']:.3f}, agree {agreement['agree']:.3f}")
    metrics: dict = {"config": dataclasses.asdict(cfg), "steps": total, "train_seconds": time.time() - t0,
                     "generation_check": agreement, "splits": {}}  # fmt: skip
    print("\nfinal evaluation (exact match):")
    for split in cfg.final_splits:
        qs = load_questions(split, root)
        s, vloss = evaluate(reasoner, channel, qs, cfg.n_slots)
        s["loss"] = vloss
        s["majority_baseline"] = majority_baseline(train_qs, qs)["overall"]
        metrics["splits"][split] = s
        print(format_summary(split, s))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    tb.close()
    print(f"\nwrote {out / 'metrics.json'}")
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--set", nargs="*", default=[], help="override config values, e.g. --set seed=1 lr=1e-3")
    args = p.parse_args()
    train(Config.load(args.config, args.set))


if __name__ == "__main__":
    main()
