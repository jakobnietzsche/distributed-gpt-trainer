from itertools import islice
from pathlib import Path

import torch
from pytest import MonkeyPatch

from dgpt.checkpoint import load_saved_checkpoint, save_checkpoint
from dgpt.data import SlidingWindowDataset, split_into_batches
from dgpt.model import GPT
from dgpt.optimizer import AdamWOptimizer
from dgpt.trainer import Trainer

TOTAL_STEPS = 5


def test_training_resume_matches_uninterrupted(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)

        trainer = make_trainer(tmp_path)

        dataset = SlidingWindowDataset([0, 1, 2, 3, 4, 5, 6, 7, 0], window_size=4)

        windows, losses = record_steps(trainer, monkeypatch)

        trainer.train(
            training_batches=split_into_batches(dataset, starting_window_index=0, batch_size=1),
            validation_batches=[],
        )

        torch.manual_seed(0)

        interrupted_trainer = make_trainer(tmp_path)

        batches = split_into_batches(dataset, starting_window_index=0, batch_size=1)
        interrupted_trainer.train(
            training_batches=islice(batches, 2),
            validation_batches=[],
        )

        save_checkpoint(
            interrupted_trainer,
            checkpoint_path=interrupted_trainer.checkpoint_path,
            step=2,
            data_position=2,
        )

        resumed_trainer = make_trainer(tmp_path)

        checkpoint = load_saved_checkpoint(resumed_trainer, resumed_trainer.checkpoint_path)

        resumed_batches = split_into_batches(
            dataset,
            starting_window_index=checkpoint["data_position"],
            batch_size=1,
        )

        resumed_windows, resumed_losses = record_steps(resumed_trainer, monkeypatch)

        resumed_trainer.train(
            training_batches=resumed_batches,
            validation_batches=[],
            starting_step=checkpoint["start_step"],
            data_position=checkpoint["data_position"],
        )

        assert len(windows) == TOTAL_STEPS
        assert len(losses) == TOTAL_STEPS
        assert windows[2:] == resumed_windows
        torch.testing.assert_close(resumed_losses, losses[2:])
        torch.testing.assert_close(
            resumed_trainer.model.state_dict(),
            trainer.model.state_dict(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            resumed_trainer.optimizer.state_dict(),
            trainer.optimizer.state_dict(),
            rtol=0,
            atol=0,
        )


def make_trainer(tmp_path: Path) -> Trainer:
    model = GPT(
        vocab_size=8,
        embedding_dim=16,
        num_layers=1,
        num_attention_heads=2,
        hidden_dim=32,
        context_size=4,
    )
    optimizer = AdamWOptimizer(
        param_groups=[{"parameters": model.parameters()}],
        learning_rate=0.03,
        weight_decay=0.0,
        beta_1=0.9,
        beta_2=0.999,
    )
    return Trainer(
        model=model,
        optimizer=optimizer,
        warmup_steps=2,
        total_steps=TOTAL_STEPS,
        checkpoint_path=str(tmp_path / "checkpoint.pt"),
    )


def record_steps(trainer: Trainer, monkeypatch: MonkeyPatch) -> tuple[list, list]:
    windows, losses = [], []
    original_train_step = trainer.train_step

    def record_step(inputs: torch.Tensor, targets: torch.Tensor) -> float:
        loss = original_train_step(inputs, targets)
        windows.append((inputs.tolist(), targets.tolist()))
        losses.append(loss)
        return loss

    monkeypatch.setattr(trainer, "train_step", record_step)
    return windows, losses