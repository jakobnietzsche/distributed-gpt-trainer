import secrets
from collections.abc import Iterator
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import torch
import wandb

from dgpt import tokenizer
from dgpt.checkpoint import load_saved_checkpoint
from dgpt.config import ExperimentConfig, generate_config_hash
from dgpt.data import (
    SlidingWindowDataset,
    split_into_batches,
    split_into_train_and_validation,
)
from dgpt.event import Event
from dgpt.event_logger import EventLogger
from dgpt.model import GPT
from dgpt.optimizer import AdamWOptimizer
from dgpt.trainer import Trainer


def launch(
        corpus_path: str,
        *,
        has_checkpoint: bool = False,
        experiment_config: ExperimentConfig | None = None,
        ) -> None:
    """
    Launches the distributed GPT training process.
    """
    if experiment_config is None:
        experiment_config = ExperimentConfig()
    
    run_id = generate_run_id()
    event_logger = EventLogger(run_directory="runs/", run_id=run_id, rank=0)

    # event_logger.log_event(
    #     Event(
    #         run_id=run_id,
    #         rank=0,
    #         step=0,
    #         config_hash=generate_config_hash(experiment_config),
    #         metrics={},
    #         event_type="benchmark_completed",
    #         code_revision="abc123",  # Placeholder for actual code revision
    #     )
    # )

    torch.manual_seed(experiment_config.seed)

    corpus_text = Path(corpus_path).read_text(encoding="utf-8")
    corpus_sha256 = sha256(corpus_text.encode("utf-8")).hexdigest()
    tokens = tokenizer.ByteTokenizer().encode(corpus_text)
    training_data, validation_data = split_into_train_and_validation(tokens)
    training_dataset = SlidingWindowDataset(training_data, window_size=experiment_config.context_size)
    validation_dataset = SlidingWindowDataset(validation_data, window_size=experiment_config.context_size)

    model = GPT(
        embedding_dim=experiment_config.embedding_dim,
        vocab_size=tokenizer.ByteTokenizer.vocab_size,
        context_size=experiment_config.context_size,
        num_layers=experiment_config.num_layers,
        num_attention_heads=experiment_config.num_attention_heads,
        hidden_dim=experiment_config.hidden_dim,
    )

    optimizer = AdamWOptimizer(
        param_groups=[{"parameters": model.parameters()}],
        learning_rate=experiment_config.learning_rate,
        weight_decay=experiment_config.weight_decay,
        beta_1=experiment_config.beta_1,
        beta_2=experiment_config.beta_2,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        warmup_steps=experiment_config.warmup_steps,
        total_steps=experiment_config.total_steps,
        checkpoint_path=experiment_config.checkpoint_path,
    )

    checkpoint = None
    if has_checkpoint:
        checkpoint = load_saved_checkpoint(
            trainer,
            experiment_config.checkpoint_path,
            corpus_sha256=corpus_sha256,
            batch_size=experiment_config.batch_size,
        )

    starting_step = checkpoint["start_step"] if checkpoint else 1
    data_position = checkpoint["data_position"] if checkpoint else 0
    if data_position is None or data_position < 0:
        raise ValueError("A checkpoint must contain a non-negative data position to resume")

    def iter_training_batches() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        starting_window_index = data_position % len(training_dataset)
        while True:
            yield from split_into_batches(
                dataset=training_dataset,
                starting_window_index=starting_window_index,
                batch_size=experiment_config.batch_size,
            )
            starting_window_index = 0

    validation_batches = split_into_batches(
        dataset=validation_dataset,
        starting_window_index=0,
        batch_size=experiment_config.batch_size,
    )

    wandb_config={
        "optimizer": {
            "type": "AdamW",
            "param_groups": [
                {
                    "learning_rate": group["learning_rate"],
                    "weight_decay": group["weight_decay"],
                }
                for group in optimizer.param_groups
            ],
        }
    }

    with wandb.init(project="distributed-gpt-trainer", config=wandb_config) as run:
        trainer.train(
            iter_training_batches(),
            validation_batches,
            run=run,
            starting_step=starting_step,
            data_position=data_position,
            corpus_sha256=corpus_sha256,
            batch_size=experiment_config.batch_size,
        )

    event_logger.close()

def generate_run_id() -> str:
    """
    Generates a unique run ID based on the current timestamp.
    """
    now = datetime.now(tz=UTC)
    adjectives_path = Path(__file__).parent / "resources/adjectives.txt"
    nouns_path = Path(__file__).parent / "resources/nouns.txt"

    adjectives = adjectives_path.read_text(encoding="utf-8").splitlines()
    nouns = nouns_path.read_text(encoding="utf-8").splitlines()

    adjective = secrets.choice(adjectives)
    noun = secrets.choice(nouns)

    return f"{adjective}-{noun}-{now.strftime('%Y%m%d%H%M%S')}"


if __name__ == "__main__":
    launch("data/tiny_corpus.txt")
