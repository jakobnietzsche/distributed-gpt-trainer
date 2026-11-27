from pathlib import Path

import torch

from dgpt.model import GPT
from dgpt.optimizer import AdamWOptimizer
from dgpt.trainer import Trainer


def test_tiny_batch_overfit(tmp_path: Path) -> None:
    total_steps = 100
    loss_threshold = 0.05

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = GPT(
            vocab_size=8,
            embedding_dim=16,
            num_layers=1,
            num_attention_heads=2,
            hidden_dim=32,
            context_size=4,
        ).cpu()
        optimizer = AdamWOptimizer(
            param_groups=[{"parameters": model.parameters()}],
            learning_rate=0.03,
            weight_decay=0.0,
            beta_1=0.9,
            beta_2=0.999,
        )
        trainer = Trainer(
            model,
            optimizer,
            warmup_steps=2,
            total_steps=total_steps,
            checkpoint_path=str(tmp_path / "checkpoint.pt"),
        )
        tokens = torch.tensor(
            [[0, 1, 2, 3, 4], [4, 5, 6, 7, 0]],
            dtype=torch.long,
            device="cpu",
        )
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        initial_loss = trainer.evaluate([(inputs, targets)])

        for _ in range(total_steps):
            trainer.train_step(inputs, targets)

        final_loss = trainer.evaluate([(inputs, targets)])

    assert final_loss < loss_threshold, (
        f"Loss changed from {initial_loss:.6f} to {final_loss:.6f}; "
        f"expected less than {loss_threshold} after {update_budget} updates"
    )
