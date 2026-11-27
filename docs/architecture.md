# Project architecture

Current single-process architecture, as of November 12, 2026.

Dashed arrows mark launcher connections that still need to be wired up. Data
preparation and inference are driven by their callers.

```mermaid
flowchart TB
    Config["config.py<br/>ExperimentConfig"] --> Launch["launch.py<br/>Startup scaffolding"]
    Launch --> Events["Event + EventLogger"]
    Events --> JSONL[("JSONL event files")]

    Launch -. "prepare data" .-> Data
    Launch -. "construct and start" .-> Trainer

    subgraph Preparation["Data preparation"]
        Data["ByteTokenizer.encode()"]
        Data --> Split["Split tokens into training / validation"]
        Split --> Dataset["SlidingWindowDataset<br/>Inputs + next-token targets"]
        Dataset --> Batches["Caller assembles batches"]
    end

    Batches -->|"training and validation batches"| Trainer

    subgraph Training["Training components"]
        Trainer["Trainer<br/>train() · train_step() · evaluate()"]
        Trainer -->|"forward passes"| GPT
        GPT["GPT.forward()<br/>Embeddings → transformer blocks<br/>Final norm → tied output projection"]
        GPT -->|"logits"| Loss["loss.py<br/>cross_entropy()"]
        Loss -->|"loss for backward or evaluation"| Trainer

        Trainer -->|"set learning rates and update"| Optimizer
        Optimizer["AdamWOptimizer<br/>Warmup + cosine schedule<br/>Parameter groups · moments · counters"]
        Optimizer -->|"update weights"| GPT
    end

    Trainer -->|"optional loss logging"| WandB["W&B run supplied by caller"]
    Trainer <-->|"save / restore"| Checkpoint["checkpoint.py<br/>Model, optimizer, settings, RNG and progress"]
    Checkpoint <-->|"load / atomic save"| File[("Checkpoint file")]

    subgraph Inference["Inference — separate from training"]
        Prompt["Prompt token IDs<br/>+ caller's sampling generator"] --> Generate["GPT.generate()"]
        Generate --> Tokens["Prompt + generated token IDs"]
    end

    Generate -->|"repeated forward passes"| GPT
```

Within each training update, the order is:

```mermaid
flowchart TB
    Schedule["Set learning rate"] --> Zero["Clear gradients once"]
    Zero --> Forward

    subgraph Accumulation["Repeat for each microbatch"]
        Forward["GPT forward pass"] --> Loss["Cross-entropy loss"]
        Loss --> Weight["Weight loss by microbatch size / full batch size"]
        Weight --> Backward["Backward: accumulate gradients"]
    end

    Backward -->|"after all microbatches"| Clip["Clip the global gradient norm once"]
    Clip --> Update["One AdamW update"]
    Update --> Return["Return total batch loss"]
```

Inputs and targets have shape **`[batch, sequence]`**; GPT produces logits shaped
**`[batch, sequence, vocabulary]`**.

Scheduling currently lives in `optimizer.py`. The distributed modules remain
placeholders, and checkpoint resume still needs the caller to restore the correct
data position.
