# Correctness

## Section 1. Invariants (Rules of Correctness)

### 1. Identical Initial Parameters
Before the first update, every rank has the same model parameters.

### 2. Distinct training windows
Each global batch contains the intended window IDs, with each ID assigned to exactly one rank. Adjacent windows can still overlap in their token content.

### 3. Gradient Equivalence
After accumulating and synchronizing gradients, the result matches a single-process gradient on the same global batch, within a stated tolerance. Compare before clipping. If ranks process different numbers of valid tokens, weight each rank’s mean gradient by its token count.

### 4. Identical Optimizer Updates
All ranks agree on whether to apply or skip each update. After the step, their model parameters and optimizer state still match.

### 5. Valid Checkpoints
Save after a completed update and resume from a fully written, compatible checkpoint. An interrupted save leaves the previous checkpoint usable.
