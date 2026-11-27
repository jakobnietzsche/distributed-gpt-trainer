import random
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from dgpt.checkpoint import load_saved_checkpoint, save_checkpoint
from dgpt.model import GPT
from dgpt.optimizer import AdamWOptimizer
from dgpt.trainer import Trainer


@pytest.fixture
def trainer():
    model = GPT(
        vocab_size=16,
        embedding_dim=8,
        num_layers=1,
        num_attention_heads=2,
        hidden_dim=16,
        context_size=4,
    )
    optimizer = AdamWOptimizer(
        param_groups=[{"parameters": model.parameters()}],
        learning_rate=0.001,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )
    return Trainer(model, optimizer, warmup_steps=2, total_steps=10, checkpoint_path="test_checkpoint.pt", max_grad_norm=0.1)


def test_checkpoint_resume(trainer, tmp_path):
    inputs = torch.randint(0, 16, (2, 4))
    targets = torch.randint(0, 16, (2, 4))
    generator = torch.Generator().manual_seed(42)
    checkpoint_path = str(tmp_path / "checkpoint.pt")
    trainer.microbatch_size = 1
    trainer.optimizer.set_learning_rates(1, trainer.warmup_steps, trainer.total_steps)
    trainer.train_step(inputs, targets)

    save_checkpoint(
        trainer,
        checkpoint_path,
        step=1,
        consumed_tokens=targets.numel(),
        data_position=2,
    )

    restored_trainer = deepcopy(trainer)
    restored_trainer.optimizer = AdamWOptimizer(
        param_groups=[{"parameters": restored_trainer.model.parameters()}],
        learning_rate=0.002,
        weight_decay=0.0,
        beta_1=0.8,
        beta_2=0.99,
    )
    with torch.no_grad():
        for param in restored_trainer.model.parameters():
            param.zero_()
    restored_trainer.warmup_steps = 1
    restored_trainer.total_steps = 3
    restored_trainer.microbatch_size = 2
    restored_trainer.max_grad_norm = 0.1

    expected_random = torch.rand(3)
    expected_python_random = random.random()
    trainer.optimizer.set_learning_rates(2, trainer.warmup_steps, trainer.total_steps)
    expected_loss = trainer.train_step(inputs, targets)

    checkpoint = load_saved_checkpoint(restored_trainer, checkpoint_path)

    assert checkpoint["start_step"] == 2
    assert checkpoint["consumed_tokens"] == targets.numel()
    assert checkpoint["data_position"] == 2
    assert restored_trainer.warmup_steps == trainer.warmup_steps
    assert restored_trainer.total_steps == trainer.total_steps
    assert restored_trainer.microbatch_size == trainer.microbatch_size
    assert restored_trainer.max_grad_norm == trainer.max_grad_norm
    torch.testing.assert_close(torch.rand(3), expected_random, rtol=0, atol=0)
    assert random.random() == expected_python_random

    restored_trainer.optimizer.set_learning_rates(
        checkpoint["start_step"], restored_trainer.warmup_steps, restored_trainer.total_steps
    )
    actual_loss = restored_trainer.train_step(inputs, targets)

    assert actual_loss == expected_loss
    for param, restored_param in zip(
        trainer.model.parameters(), restored_trainer.model.parameters(), strict=True
    ):
        torch.testing.assert_close(param, restored_param, rtol=0, atol=0)
    for group, restored_group in zip(
        trainer.optimizer.param_groups, restored_trainer.optimizer.param_groups, strict=True
    ):
        assert group["t"] == restored_group["t"]
        for name in ("m", "v"):
            for moment, restored_moment in zip(group[name], restored_group[name], strict=True):
                torch.testing.assert_close(moment, restored_moment, rtol=0, atol=0)


def test_checkpoint_interrupted_save(trainer, tmp_path, monkeypatch):
    checkpoint_path = str(tmp_path / "checkpoint.pt")
    save_checkpoint(trainer, checkpoint_path, step=0)
    original = Path(checkpoint_path).read_bytes()

    def interrupted_save(checkpoint_dict, path):
        Path(path).write_bytes(b"partial checkpoint")
        raise OSError("Interrupted write")

    monkeypatch.setattr(torch, "save", interrupted_save)

    with pytest.raises(OSError, match="Interrupted write"):
        save_checkpoint(trainer, checkpoint_path, step=1)

    assert Path(checkpoint_path).read_bytes() == original
    assert list(tmp_path.iterdir()) == [Path(checkpoint_path)]
