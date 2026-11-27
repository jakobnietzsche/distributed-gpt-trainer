import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    """
    Configuration for an experiment.
    Serves as a baseline for all experiments.
    Useful background on the machine learning term “experiment”:
        https://developers.google.com/machine-learning/managing-ml-projects/experiments
    """

    learning_rate: float = 0.001
    weight_decay: float = 0.01
    beta_1: float = 0.9
    beta_2: float = 0.999
    batch_size: int = 24
    embedding_dim: int = 128
    context_size: int = 128
    num_layers: int = 4
    num_attention_heads: int = 4
    hidden_dim: int = 512
    warmup_steps: int = 100
    total_steps: int = 500
    seed: int = 50
    checkpoint_path: str = "checkpoint.pt"

def generate_config_hash(config: ExperimentConfig) -> str:
    """
    Generates a hash of the current experiment configuration.
    Useful for reproducibility and tracking experiments.
    """
    config_str = json.dumps(asdict(config), sort_keys=True)
    return hashlib.sha256(config_str.encode("utf-8")).hexdigest()
