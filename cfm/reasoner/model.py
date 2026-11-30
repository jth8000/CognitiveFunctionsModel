"""The Reasoner: a frozen Qwen3 language model with two "sockets".

Socket 1 (input): continuous vectors can be placed into the token sequence
in place of ordinary word embeddings ("slots"). Visual tokens enter this way.

Socket 2 (output): we can read the model's hidden state at any layer, at any
position: e.g. at learned "intention tokens" appended after the question.

Prompt format (one example):
    Image:<slot 1>...<slot K>
    Question: What color is the large triangle?
    Answer: red\n

Only the answer tokens (" red", "\n") are scored. The trailing newline is the
stop signal, so "every answer token predicted correctly" means "greedy
decoding would produce exactly these tokens and stop". That lets us measure
exact-match accuracy with one forward pass instead of generating text.

Two ways it can differ from real generation, both checked in train.py on a sample:
- Tokenization: the same text can be tokenized more than one way (".\n" vs
  "." + "\n"), and only the canonical tokenization counts. This can only
  under-count, and a model trained on canonical answers produces canonical tokens.
- Near-ties: logits are bf16 (resolution ~0.125 at typical magnitudes). When the
  top two tokens are within that, one-pass scoring and step-by-step generation
  (with a KV cache) can break the tie differently, in either direction. This
  matters only when the model is genuinely unsure (e.g. the blind baseline on
  yes/no questions: 88.5% agreement, every disagreement a near-tie).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from cfm.reasoner.lora import add_lora, lora_state_dict

SLOT = -1  # placeholder id inside our token lists, replaced by a vector before the forward pass


def question_block(q: str) -> str:
    return f"\nQuestion: {q}\nAnswer:"


def answer_block(a: str) -> str:
    return f" {a}\n"


def intent_block(q: str) -> str:
    return f"Question: {q}"


@dataclass
class Batch:
    ids: torch.Tensor  # (B, T) token ids; slot positions hold the pad id
    attention_mask: torch.Tensor  # (B, T)
    slot_b: torch.Tensor  # (B*K,) batch index of each slot
    slot_t: torch.Tensor  # (B*K,) sequence position of each slot
    tgt_b: torch.Tensor  # (N,) batch index of each scored answer token
    tgt_t: torch.Tensor  # (N,) its position (predicted from position t-1)
    tgt_ids: torch.Tensor  # (N,) its token id
    n: int
    n_slots: int


class Reasoner(nn.Module):
    def __init__(self, name: str = "Qwen/Qwen3-0.6B-Base", device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 grad_checkpointing: bool = False):  # fmt: skip
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        self.lm.requires_grad_(False)
        if grad_checkpointing:
            # Recompute each layer's activations during backward instead of storing them:
            # ~30% slower, much less memory. Needed for long slot sequences and the 1.7B model.
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.lm.model.train()  # HF only checkpoints in train mode; we have no dropout, so this is safe
        self.device, self.dtype = device, dtype
        self.dim: int = self.lm.config.hidden_size
        self.num_layers: int = self.lm.config.num_hidden_layers
        self.pad_id: int = self.tok.pad_token_id
        self._cache: dict[str, list[int]] = {}
        # Typical size of a real token embedding; adapters scale their outputs to match.
        self.embed_rms: float = self.embed.weight.float().pow(2).mean().sqrt().item()

    def enable_lora(self, r: int, alpha: float) -> list[nn.Parameter]:
        """Make the Reasoner adaptable (E1b): LoRA on every attention/MLP projection. Returns the new
        trainable parameters; everything else stays frozen. Embeddings and the output layer are untouched."""
        self.lora_params = add_lora(self.lm.model, r, alpha)
        return self.lora_params

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        return lora_state_dict(self.lm)

    @property
    def embed(self) -> nn.Embedding:
        return self.lm.get_input_embeddings()

    def encode(self, text: str) -> list[int]:
        if text not in self._cache:
            if len(self._cache) > 500_000:
                self._cache.clear()
            self._cache[text] = self.tok(text, add_special_tokens=False)["input_ids"]
        return self._cache[text]

    # ------------------------------------------------------------ batches

    def _sequences(self, questions, answers, n_slots, contexts=None, answer_ids=None):
        seqs, tgts = [], []
        for i, q in enumerate(questions):
            seq: list[int] = []
            if contexts is not None:
                seq += self.encode(f"Description: {contexts[i]}\n")
            if n_slots > 0:
                seq += self.encode("Image:") + [SLOT] * n_slots
            seq += self.encode(question_block(q))
            if answer_ids is not None:
                ans = answer_ids[i]
            else:
                ans = self.encode(answer_block(answers[i])) if answers is not None else []
            tgts.append(list(range(len(seq), len(seq) + len(ans))))
            seqs.append(seq + ans)
        return seqs, tgts

    def build_batch(
        self,
        questions: list[str],
        answers: list[str] | None,
        n_slots: int,
        contexts: list[str] | None = None,
        answer_ids: list[list[int]] | None = None,
        pad_left: bool = False,
    ) -> Batch:
        """Token layout for each example.

        n_slots > 0:  "Image:" + slots + question + answer
        contexts:     "Description: <text>\n" first (text channel, E1)
        answers=None: no answer tokens (for generation).
        answer_ids:   score these exact answer tokens instead of tokenizing `answers`.
        pad_left:     pad at the start instead of the end, for generate_batch (which appends at the
                      end and passes explicit position ids; answer_loss assumes right padding).
        """
        seqs, tgts = self._sequences(questions, answers, n_slots, contexts, answer_ids)
        T = max(map(len, seqs))
        ids = torch.full((len(seqs), T), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), T), dtype=torch.long)
        slot_b, slot_t, tgt_b, tgt_t, tgt_ids = [], [], [], [], []
        for b, seq in enumerate(seqs):
            off = T - len(seq) if pad_left else 0
            for t, tok in enumerate(seq):
                if tok == SLOT:
                    slot_b.append(b)
                    slot_t.append(off + t)
                else:
                    ids[b, off + t] = tok
            mask[b, off : off + len(seq)] = 1
            for t in tgts[b]:
                tgt_b.append(b)
                tgt_t.append(off + t)
                tgt_ids.append(seq[t])

        def lt(x):
            return torch.tensor(x, dtype=torch.long, device=self.device)

        return Batch(ids.to(self.device), mask.to(self.device), lt(slot_b), lt(slot_t),
                     lt(tgt_b), lt(tgt_t), lt(tgt_ids), len(seqs), n_slots)  # fmt: skip

    def _embed_with_slots(self, batch: Batch, slots: torch.Tensor | None) -> torch.Tensor:
        emb = self.embed(batch.ids)
        if batch.n_slots == 0:
            return emb
        assert slots is not None and slots.shape == (batch.n, batch.n_slots, self.dim), slots.shape
        # Out-of-place insert so gradients flow back into `slots`.
        filled = torch.zeros_like(emb).index_put((batch.slot_b, batch.slot_t), slots.reshape(-1, self.dim).to(emb.dtype))
        is_slot = torch.zeros(emb.shape[:2], dtype=torch.bool, device=emb.device)
        is_slot[batch.slot_b, batch.slot_t] = True
        return torch.where(is_slot[..., None], filled, emb)

    # ------------------------------------------------------------ answering

    def _answer_hidden(self, batch: Batch, slots: torch.Tensor | None) -> torch.Tensor:
        """(N, D) final hidden states at the positions that predict each scored answer token."""
        emb = self._embed_with_slots(batch, slots)
        h = self.lm.model(inputs_embeds=emb, attention_mask=batch.attention_mask).last_hidden_state
        # The output at position t-1 predicts token t. Only these positions get logits
        # (the vocabulary is 151k, so logits for every position would be huge).
        return h[batch.tgt_b, batch.tgt_t - 1]

    def answer_logits(self, batch: Batch, slots: torch.Tensor | None = None) -> torch.Tensor:
        """(N, vocab) logits predicting each scored answer token. For small batches/checks."""
        return self.lm.lm_head(self._answer_hidden(batch, slots)).float()

    def _chunk_loss(self, h: torch.Tensor, tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.lm.lm_head(h).float()
        return F.cross_entropy(logits, tgt, reduction="sum"), logits.argmax(-1) != tgt

    def answer_loss(self, batch: Batch, slots: torch.Tensor | None = None, chunk: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean cross-entropy over answer tokens, and per-example exact match (bool, (B,)).

        Logits are computed `chunk` positions at a time and recomputed during the
        backward pass (checkpointing), so long answers (scene descriptions: ~35 tokens
        x 64 examples x 151k vocab) never need the full logit table in memory at once.
        """
        h = self._answer_hidden(batch, slots)
        total, wrong = h.new_zeros((), dtype=torch.float32), []
        for i in range(0, h.shape[0], chunk):
            hc, tc = h[i : i + chunk], batch.tgt_ids[i : i + chunk]
            if torch.is_grad_enabled() and hc.requires_grad:
                loss_c, wrong_c = torch.utils.checkpoint.checkpoint(self._chunk_loss, hc, tc, use_reentrant=False)
            else:
                loss_c, wrong_c = self._chunk_loss(hc, tc)
            total = total + loss_c
            wrong.append(wrong_c)
        wrong_t = torch.cat(wrong).float()
        n_wrong = torch.zeros(batch.n, device=wrong_t.device).index_add(0, batch.tgt_b, wrong_t)
        return total / h.shape[0], n_wrong == 0

    @torch.no_grad()
    def generate(
        self, question: str, slots: torch.Tensor | None = None, context: str | None = None, max_new: int = 8
    ) -> tuple[str, bool, list[int]]:
        """Greedy decoding for one example, until a newline. For demos and checks.

        Returns (text, finished, token_ids). finished=False means it hit max_new
        without emitting a newline, which counts as a wrong answer.
        """
        was_training = self.lm.model.training
        self.lm.model.eval()  # gradient checkpointing (train mode) would disable the KV cache
        try:
            n_slots = 0 if slots is None else slots.shape[-2]
            batch = self.build_batch([question], None, n_slots, None if context is None else [context])
            emb = self._embed_with_slots(batch, None if slots is None else slots.reshape(1, n_slots, self.dim))
            out = self.lm(inputs_embeds=emb, use_cache=True)
            generated: list[int] = []
            for _ in range(max_new):
                nxt = out.logits[0, -1].argmax().item()
                generated.append(nxt)
                if "\n" in self.tok.decode(generated):
                    return self.tok.decode(generated).split("\n")[0].strip(), True, generated
                nxt_emb = self.embed(torch.tensor([[nxt]], device=self.device))
                out = self.lm(inputs_embeds=nxt_emb, cache=out.cache, use_cache=True)
            return self.tok.decode(generated).strip(), False, generated
        finally:
            self.lm.model.train(was_training)

    def _newline_tokens(self) -> torch.Tensor:
        """(vocab,) bool: tokens whose text contains a newline (the stop signal). Computed once."""
        if not hasattr(self, "_nl"):
            # The output layer is padded beyond the tokenizer's vocabulary; those ids never stop.
            nl = torch.zeros(self.lm.config.vocab_size, dtype=torch.bool)
            nl[: len(self.tok)] = torch.tensor(["\n" in self.tok.decode([i]) for i in range(len(self.tok))])
            self._nl = nl.to(self.device)
        return self._nl

    @torch.no_grad()
    def generate_batch(
        self, questions: list[str], slots: torch.Tensor | None = None, contexts: list[str] | None = None,
        max_new: int = 64,
    ) -> list[tuple[str, bool]]:
        """Greedy decoding for a batch, each output cut at its first newline.

        Returns (text, finished) per example, as `generate` does. Left padding keeps every
        prompt's last token at the end, where new tokens are appended.
        """
        was_training = self.lm.model.training
        self.lm.model.eval()
        try:
            n_slots = 0 if slots is None else slots.shape[1]
            batch = self.build_batch(questions, None, n_slots, contexts, pad_left=True)
            emb = self._embed_with_slots(batch, slots)
            mask = batch.attention_mask
            # Padding positions get position ids too; they're masked out, so any value works.
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            out = self.lm(inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=True)
            nl = self._newline_tokens()
            done = torch.zeros(batch.n, dtype=torch.bool, device=self.device)
            generated = []
            for _ in range(max_new):
                nxt = out.logits[:, -1].argmax(-1)
                generated.append(nxt)
                done |= nl[nxt]
                if done.all():
                    break
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
                pos = pos[:, -1:] + 1
                out = self.lm(inputs_embeds=self.embed(nxt[:, None]), attention_mask=mask, position_ids=pos,
                              cache=out.cache, use_cache=True)  # fmt: skip
            toks = torch.stack(generated, 1).tolist()
            results = []
            for row in toks:
                text = self.tok.decode(row)
                results.append((text.split("\n")[0].strip(), "\n" in text))
            return results
        finally:
            self.lm.model.train(was_training)

    # ------------------------------------------------------------ reading internal state

    def prompt_states(
        self, questions: list[str], layer: int, intention: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run "Question: <q>" (+ M intention tokens right after it) and read layer `layer`.

        Returns:
          h       (B, T, D) hidden states at `layer` (0 = input embeddings, before any block)
          q_mask  (B, T)    True at question-token positions
          intent  (B, M, D) hidden states at the intention-token positions, or None
        Intention tokens go *after* the question because each position can only
        attend to earlier ones: placed first, they couldn't see the question.
        """
        M = 0 if intention is None else intention.shape[0]
        q_ids = [self.encode(intent_block(q)) for q in questions]
        lens = [len(x) for x in q_ids]
        T = max(lens) + M
        ids = torch.full((len(q_ids), T), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(q_ids), T), dtype=torch.long)
        for b, x in enumerate(q_ids):
            ids[b, : len(x)] = torch.tensor(x)
            mask[b, : len(x) + M] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        lens_t = torch.tensor(lens, device=self.device)
        q_mask = torch.arange(T, device=self.device)[None] < lens_t[:, None]
        if M:
            b_idx = torch.arange(len(q_ids), device=self.device).repeat_interleave(M)
            t_idx = (lens_t[:, None] + torch.arange(M, device=self.device)[None]).reshape(-1)
            batch = Batch(ids, mask, b_idx, t_idx, *(torch.empty(0, dtype=torch.long),) * 3, len(q_ids), M)
            emb = self._embed_with_slots(batch, intention[None].expand(len(q_ids), M, self.dim))
        else:
            emb = self.embed(ids)
        if layer == 0:
            h = emb
        else:
            out = self.lm.model(inputs_embeds=emb, attention_mask=mask, output_hidden_states=True)
            h = out.hidden_states[layer]
        intent = h[b_idx, t_idx].reshape(len(q_ids), M, self.dim) if M else None
        return h, q_mask, intent
