import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from dgpt.trainer import Trainer


def save_checkpoint(
    trainer: "Trainer",
    checkpoint_path: str,
    step: int,
    consumed_tokens: int | None = None,
    data_position: int | None = None,
    *,
    corpus_sha256: str | None = None,
    batch_size: int | None = None,
) -> None:
    """Save after a completed update to a checkpoint file."""
    checkpoint_dict = {}

    checkpoint_dict["model_state"] = trainer.model.state_dict()
    checkpoint_dict["optimizer_state"] = trainer.optimizer.state_dict()
    checkpoint_dict["start_step"] = step + 1
    checkpoint_dict["consumed_tokens"] = consumed_tokens
    checkpoint_dict["data_position"] = data_position
    checkpoint_dict["corpus_sha256"] = corpus_sha256
    checkpoint_dict["batch_size"] = batch_size
    checkpoint_dict["warmup_steps"] = trainer.warmup_steps
    checkpoint_dict["total_steps"] = trainer.total_steps
    checkpoint_dict["microbatch_size"] = trainer.microbatch_size
    checkpoint_dict["max_grad_norm"] = trainer.max_grad_norm
    checkpoint_dict["torch_rng_state"] = torch.get_rng_state()
    checkpoint_dict["python_rng_state"] = random.getstate()

    with NamedTemporaryFile(dir=Path(checkpoint_path).parent, delete=False) as temporary_file:
        temporary_path = temporary_file.name

    try:
        torch.save(checkpoint_dict, temporary_path)
        os.replace(temporary_path, checkpoint_path)
    finally:
        Path(temporary_path).unlink(missing_ok=True)


def load_saved_checkpoint(
    trainer: "Trainer",
    checkpoint_path: str,
    *,
    corpus_sha256: str | None = None,
    batch_size: int | None = None,
) -> dict:
    """Restore training state; the caller must position the next data batch."""
    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    for key, expected in (("corpus_sha256", corpus_sha256), ("batch_size", batch_size)):
        saved = checkpoint_dict.get(key)
        if expected is not None and saved is not None and saved != expected:
            raise ValueError(f"Checkpoint {key} does not match the current run")

    trainer.model.load_state_dict(checkpoint_dict["model_state"])
    trainer.optimizer.load_state_dict(checkpoint_dict["optimizer_state"])
    trainer.warmup_steps = checkpoint_dict["warmup_steps"]
    trainer.total_steps = checkpoint_dict["total_steps"]
    trainer.microbatch_size = checkpoint_dict["microbatch_size"]
    trainer.max_grad_norm = checkpoint_dict["max_grad_norm"]

    random.setstate(checkpoint_dict["python_rng_state"])
    torch.set_rng_state(checkpoint_dict["torch_rng_state"])
    return checkpoint_dict
