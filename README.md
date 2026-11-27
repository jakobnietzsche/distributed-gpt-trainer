# distributed-gpt-trainer
Distributed GPT Trainer

## Phase 1 single-process training demo

This run trains GPT on one CPU process, evaluates it on held-out text, and generates a sample from the saved checkpoint.

### Corpus and setup

The [tiny corpus](data/tiny_corpus.txt) is synthetic text generated with ChatGPT for this demo. The launcher splits the token stream 90/10 before building training and validation windows.

```text
SHA-256: bdede68ced023e541b7ebb46082aa481925973dac88993bd39685c86c1bd223c
```

The recorded run used macOS on ARM64, Python 3.13.13, PyTorch 2.13.0, and seed `50`. It ran for 500 steps with a batch size of 24, context length of 128, and 100 warmup steps. The model used 4 layers, 4 attention heads, embedding width 128, and MLP width 512. AdamW used a peak learning rate of `0.001`, weight decay of `0.01`, and betas of `0.9` and `0.999`.

### Run and results

From the repo root, with the project installed in `.dist-training` and W&B authenticated, run:

```bash
mkdir -p runs/phase1-demo

WANDB_MODE=online .dist-training/bin/python - <<'PY'
from dgpt.config import ExperimentConfig
from dgpt.launch import launch

config = ExperimentConfig(checkpoint_path="runs/phase1-demo/checkpoint.pt")
print(config, flush=True)
launch("data/tiny_corpus.txt", experiment_config=config)
PY
```

Measured losses from W&B run `a4rkpa5r`:

| Training step | Training batch loss | Held-out validation loss |
| ---: | ---: | ---: |
| 20 | 62.35624 | — |
| 300 | 2.55670 | 2.71663 |
| 500 | 2.28266 | — |

The trainer logs training loss every 20 steps and evaluates once at step 300 in this run. The final checkpoint is saved after step 500.

### Generate a sample

Load the final checkpoint in a separate process. The example uses the prompt `The `, sampling seed `0`, and a budget of 80 new byte tokens. Invalid UTF-8 sequences display as `�`.

```bash
.dist-training/bin/python - <<'PY'
import torch

from dgpt.config import ExperimentConfig
from dgpt.model import GPT
from dgpt.tokenizer import ByteTokenizer

torch.set_num_threads(1)
config = ExperimentConfig()
tokenizer = ByteTokenizer()
model = GPT(
    embedding_dim=config.embedding_dim,
    vocab_size=tokenizer.vocab_size,
    context_size=config.context_size,
    num_layers=config.num_layers,
    num_attention_heads=config.num_attention_heads,
    hidden_dim=config.hidden_dim,
)
checkpoint = torch.load(
    "runs/phase1-demo/checkpoint.pt", map_location="cpu", weights_only=True
)
model.load_state_dict(checkpoint["model_state"])
prompt = torch.tensor([tokenizer.encode("The ")], dtype=torch.long)
generated = model.generate(prompt, max_new_tokens=80, generator=torch.Generator().manual_seed(0))
new_ids = generated[0, prompt.size(1):].tolist()
print(bytes(new_ids).decode("utf-8", errors="replace"))
PY
```

Continuation from the recorded checkpoint:

```text
s sprily tis ithe Thifo o t Sin t irolss s asthey clpnt ave wheve us athnd in th
```
