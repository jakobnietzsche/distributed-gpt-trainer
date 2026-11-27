from collections.abc import Iterable

import torch
from wandb import Run

from dgpt.checkpoint import save_checkpoint
from dgpt.loss import cross_entropy
from dgpt.model import GPT
from dgpt.optimizer import AdamWOptimizer


class Trainer:
    def __init__(
            self,
            model: GPT, 
            optimizer: AdamWOptimizer,
            warmup_steps: int,
            total_steps: int,
            checkpoint_path: str,
            max_grad_norm: float = 1.0,
            ) -> None:
        if not 0 < warmup_steps < total_steps:
            raise ValueError("Expected 0 < warmup_steps < total_steps")
        self.model = model
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.checkpoint_path = checkpoint_path
        self.max_grad_norm = max_grad_norm
        self.microbatch_size = 4

    def train(
            self,
            training_batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
            validation_batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
            run: Run | None = None,
            starting_step: int = 1,
            data_position: int = 0,
            *,
            corpus_sha256: str | None = None,
            batch_size: int | None = None,
            ) -> None:

        self.model.train()

        cached_validation_batches = None
        steps = range(starting_step, self.total_steps + 1)
        for step, (inputs, targets) in zip(steps, training_batches, strict=False):
            self.optimizer.set_learning_rates(step, self.warmup_steps, self.total_steps)
            loss = self.train_step(inputs, targets)
            data_position += inputs.size(0)
            if step % 20 == 0 and run:
                run.log({
                    "train/loss": loss,
                    "global_step": step,
                })
            if step % 300 == 0 and run:
                if cached_validation_batches is None:
                    cached_validation_batches = list(validation_batches)
                validation_loss = self.evaluate(cached_validation_batches)
                run.log({
                    "val/loss": validation_loss,
                    "global_step": step,
                })
            if step % 250 == 0:
                save_checkpoint(
                    self,
                    checkpoint_path=self.checkpoint_path,
                    step=step,
                    consumed_tokens=data_position * self.model.context_size,
                    data_position=data_position,
                    corpus_sha256=corpus_sha256,
                    batch_size=batch_size,
                )

    def train_step(self, inputs: torch.Tensor, targets: torch.Tensor) -> float:
        if inputs.size(0) == 0:
            raise ValueError("Input batch size must be greater than 0.")
        if self.microbatch_size < 1:
            raise ValueError("Microbatch size must be at least 1.")
        
        self.optimizer.zero_grad()
        total_loss = torch.zeros((), device=inputs.device)

        for start in range(0, inputs.size(0), self.microbatch_size):
            stop = start + self.microbatch_size
            input_batch = inputs[start:stop]
            target_batch = targets[start:stop]
            predictions = self.model(input_batch)
            loss = cross_entropy(predictions, target_batch)
            weighted_loss = loss * (input_batch.size(0) / inputs.size(0))
            weighted_loss.backward()
            total_loss += weighted_loss.detach()

        self.clip_grad(self.model.parameters())
        self.optimizer.step()
        return total_loss.item()

    def clip_grad(self, parameters: Iterable[torch.Tensor]) -> None:
        param_list = list(parameters)
        sum_of_squares = sum(
            (param.grad ** 2).sum()
            for param in param_list
            if param.grad is not None
        )

        total_norm = sum_of_squares ** 0.5
        clip_factor = min(1.0, self.max_grad_norm / (total_norm + 1e-6))

        if (total_norm > self.max_grad_norm):
            for param in param_list:
                if param.grad is not None:
                    param.grad *= clip_factor

    def evaluate(self, batches: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> float:
        mode = self.model.training
        self.model.eval()
        total_loss = 0.0
        total_examples = 0

        try:
            with torch.no_grad():
                for inputs, targets in batches:
                    predictions = self.model(inputs)
                    loss = cross_entropy(predictions, targets)
                    batch_size = inputs.size(0)
                    total_loss += loss.item() * batch_size
                    total_examples += batch_size
        finally:
            self.model.train(mode)

        if total_examples == 0:
            raise ValueError("The evaluation set is empty")

        return total_loss / total_examples
