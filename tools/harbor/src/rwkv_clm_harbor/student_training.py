"""CPU-only teacher-forced next-byte training for the bounded Harbor student actor."""

from __future__ import annotations

import random
import time
import unicodedata
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .student import ByteGRUActor, EOS_TOKEN, MAX_COMMAND_BYTES, MAX_CONTEXT_BYTES, VOCAB_SIZE


def train_actor(
    actor: ByteGRUActor,
    examples: Sequence[dict[str, str]],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> dict[str, Any]:
    """Update the actor's persistent next-byte parameters from allowed labelled examples.

    Every example contains the exact permitted proposer context and one synthetic demonstration
    command. Loss is applied only to command bytes and EOS; task text is context, never a target.
    """
    if not examples or len(examples) > 512:
        raise ValueError("training example count must be in [1, 512]")
    if not 1 <= epochs <= 200 or not 1 <= batch_size <= 32:
        raise ValueError("training epochs or batch size exceed the bounded profile")
    if not 1e-5 <= learning_rate <= 0.1:
        raise ValueError("learning rate is outside the bounded profile")
    materialized: list[tuple[list[int], list[int], int]] = []
    for index, example in enumerate(examples):
        if set(example) != {"context", "command"}:
            raise ValueError(f"training example {index} has an unexpected schema")
        if not isinstance(example["context"], str) or not isinstance(example["command"], str):
            raise ValueError(f"training example {index} context and command must be text")
        context = example["context"].encode("utf-8")
        command = example["command"].encode("utf-8")
        if not context or len(context) > MAX_CONTEXT_BYTES:
            raise ValueError(f"training example {index} context is empty or too large")
        if (not command or len(command) > MAX_COMMAND_BYTES or b"\n" in command
                or b"\r" in command or any(unicodedata.category(char) == "Cc" for char in example["command"])):
            raise ValueError(f"training example {index} command is empty, control-bearing, or too large")
        materialized.append((list(context) + list(command) + [EOS_TOKEN], list(command), len(context)))

    initial_sha = actor.parameter_sha256()
    actor.cpu().train()
    optimizer = torch.optim.AdamW(actor.parameters(), lr=learning_rate, weight_decay=0.0)
    order = list(range(len(materialized)))
    rng = random.Random(seed)
    total_tokens = 0
    losses: list[float] = []
    optimizer_steps = 0
    started = time.perf_counter()

    for _epoch in range(epochs):
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch = [materialized[i] for i in order[start : start + batch_size]]
            lengths = [len(sequence) - 1 for sequence, _command, _context_len in batch]
            width = max(lengths)
            inputs = torch.zeros((len(batch), width), dtype=torch.long)
            targets = torch.zeros((len(batch), width), dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.bool)
            for row, (sequence, command, context_len) in enumerate(batch):
                length = lengths[row]
                inputs[row, :length] = torch.tensor(sequence[:-1], dtype=torch.long)
                targets[row, :length] = torch.tensor(sequence[1:], dtype=torch.long)
                first_target = context_len - 1
                last_target = context_len + len(command)
                mask[row, first_target:last_target] = True
            logits = actor(inputs)
            per_token = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="none"
            ).reshape_as(targets)
            selected = per_token[mask]
            if selected.numel() == 0:
                raise RuntimeError("training batch has no command target tokens")
            loss = selected.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            total_tokens += int(selected.numel())
            optimizer_steps += 1

    actor.eval()
    final_sha = actor.parameter_sha256()
    if final_sha == initial_sha:
        raise RuntimeError("training completed without changing persistent actor parameters")
    return {
        "initial_parameter_sha256": initial_sha,
        "final_parameter_sha256": final_sha,
        "parameters_changed": True,
        "examples": len(materialized),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "optimizer_steps": optimizer_steps,
        "target_tokens": total_tokens,
        "mean_training_loss": sum(losses) / len(losses),
        "last_training_loss": losses[-1],
        "training_wall_ms": round((time.perf_counter() - started) * 1000, 3),
        "device": "cpu",
        "objective": "command-byte-next-token-cross-entropy",
        "teacher_assisted": False,
    }
