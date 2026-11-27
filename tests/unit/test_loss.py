import pytest
import torch

from dgpt.loss import cross_entropy


@pytest.mark.parametrize("offset", [0.0, 1e4, 1e8, -1e8])
def test_cross_entropy_matches_torch(offset):
    logits = (
        torch.tensor([
            [[0.0, 0.0, 0.0, 0.0], [0.0, 8.0, -8.0, 16.0]],
            [[-16.0, 0.0, 8.0, -8.0], [1.0, 2.0, -3.0, 4.0]],
        ]) + offset
    ).requires_grad_()
    reference_logits = logits.detach().clone().requires_grad_()
    targets = torch.tensor([[0, 1], [2, 3]])

    loss = cross_entropy(logits, targets)
    reference_loss = torch.nn.functional.cross_entropy(
        reference_logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
    )

    loss.backward()
    reference_loss.backward()

    torch.testing.assert_close(loss, reference_loss, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(logits.grad, reference_logits.grad, rtol=1e-6, atol=1e-7)
