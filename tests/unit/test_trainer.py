import math
from copy import deepcopy

import pytest
import torch

from dgpt.model import GPT
from dgpt.optimizer import AdamWOptimizer
from dgpt.trainer import Trainer


@pytest.fixture
def trainer():
    model = GPT(
        vocab_size=100,
        embedding_dim=32,
        num_layers=2,
        num_attention_heads=4,
        hidden_dim=64,
        context_size=10,
    )
    optimizer = AdamWOptimizer(
        param_groups=[{"parameters": model.parameters()}],
        learning_rate=0.001,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )
    return Trainer(model, optimizer, warmup_steps=2, total_steps=10, checkpoint_path="test_checkpoint.pt", max_grad_norm=0.1)


def test_train_step(trainer):
    model = trainer.model
    parameters = list(model.parameters())
    before = [param.detach().clone() for param in parameters]

    inputs = torch.randint(0, 100, (8, 10))
    targets = torch.randint(0, 100, (8, 10))

    loss = trainer.train_step(inputs, targets)

    assert isinstance(loss, float)
    assert math.isfinite(loss)
    assert any(
        not torch.equal(param, original)
        for param, original in zip(parameters, before, strict=True)
    ), "No parameters changed"

    for group in trainer.optimizer.param_groups:
        for param, step in zip(group["parameters"], group["t"], strict=True):
            expected_steps = 1 if param.grad is not None else 0
            assert step == expected_steps, "Unexpected optimizer update count"


def test_clip_grad(trainer):
    model = trainer.model

    inputs = torch.randint(0, 100, (8, 10))
    targets = torch.randint(0, 100, (8, 10))

    loss_before = trainer.train_step(inputs, targets)

    norm_after = (
        sum(
            (param.grad**2).sum()
            for param in model.parameters()
            if param.grad is not None
        ) ** 0.5
    )

    assert norm_after <= trainer.max_grad_norm + 1e-6, (
        "Gradient norm exceeded max_grad_norm after clipping"
    )

    loss_after = trainer.train_step(inputs, targets)
    assert loss_after != loss_before, "Loss did not change after training step"

def test_clip_grad_scales_gradients_together(trainer):
    parameters = list(trainer.model.parameters())[:2]
    for param, value in zip(parameters, [3.0, 4.0], strict=True):
        param.grad = torch.zeros_like(param)
        param.grad.flatten()[0] = value

    trainer.clip_grad(trainer.model.parameters())

    for param, value in zip(parameters, [0.06, 0.08], strict=True):
        expected = torch.zeros_like(param)
        expected.flatten()[0] = value
        torch.testing.assert_close(param.grad, expected, rtol=1e-6, atol=1e-8)

def test_microbatching_functionality(trainer):
    inputs = torch.randint(0, 100, (8, 10))
    targets = torch.randint(0, 100, (8, 10))

    reference_trainer = deepcopy(trainer)
    reference_trainer.microbatch_size = inputs.size(0)
    reference_trainer.max_grad_norm = float("inf")
    trainer.max_grad_norm = float("inf")

    batched_loss = trainer.train_step(inputs, targets)
    unbatched_loss = reference_trainer.train_step(inputs, targets)

    assert batched_loss == pytest.approx(unbatched_loss, rel=1e-6, abs=1e-6)
    for param, reference_param in zip(
        trainer.model.parameters(),
        reference_trainer.model.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(param.grad, reference_param.grad, rtol=1e-5, atol=1e-7)

def test_evaluate_batching_functionality(trainer):
    inputs = torch.randint(0, 100, (8, 10))
    targets = torch.randint(0, 100, (8, 10))

    batches = zip(
        inputs.split(3, dim=0),
        targets.split(3, dim=0),
        strict=True,
    )

    batched_loss = trainer.evaluate(batches)
    unbatched_loss = trainer.evaluate([(inputs, targets)])

    assert batched_loss == pytest.approx(unbatched_loss, rel=1e-6, abs=1e-6)
    
