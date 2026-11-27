from copy import deepcopy

import pytest
import torch

from dgpt.optimizer import AdamWOptimizer


def test_adamw_accuracy():
    parameters = [
        torch.nn.Parameter(torch.tensor([1.0, 2.0])),
        torch.nn.Parameter(torch.tensor([3.0])),
    ]
    reference_parameters = [torch.nn.Parameter(p.detach().clone()) for p in parameters]

    optimizer = AdamWOptimizer(
        param_groups=[{"parameters": parameters}],
        learning_rate=0.01,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )

    reference_optimizer = torch.optim.AdamW(
        params=reference_parameters,
        lr=0.01,
        weight_decay=0.01,
        betas=(0.9, 0.999),
    )

    gradients = [
        torch.tensor([0.1, -0.2]),
        torch.tensor([0.3]),
    ]

    for _ in range(15):
        for param, reference_param, grad in zip(
            parameters, reference_parameters, gradients, strict=True
        ):
            param.grad = grad.clone()
            reference_param.grad = grad.clone()

        optimizer.step()
        reference_optimizer.step()

        for parameter, reference_parameter in zip(
            parameters, reference_parameters, strict=True
        ):
            torch.testing.assert_close(
                parameter,
                reference_parameter,
                rtol=1e-6,
                atol=1e-8,
            )


def test_adamw_no_gradients():
    parameters = [
        torch.nn.Parameter(torch.tensor([1.0, 2.0])),
        torch.nn.Parameter(torch.tensor([3.0, 5.0])),
    ]
    reference_parameters = [torch.nn.Parameter(p.detach().clone()) for p in parameters]

    optimizer = AdamWOptimizer(
        param_groups=[{"parameters": parameters}],
        learning_rate=0.01,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )

    reference_optimizer = torch.optim.AdamW(
        params=reference_parameters,
        lr=0.01,
        weight_decay=0.01,
        betas=(0.9, 0.999),
    )

    gradients_1 = [
        torch.tensor([0.1, -0.2]),
        torch.tensor([0.3, 0.4]),
    ]

    for step in range(15):
        gradients_2 = [
            gradients_1[0],
            None if step < 3 or 7 <= step < 10 else gradients_1[1],
        ]
        for param, reference_param, grad in zip(
            parameters, reference_parameters, gradients_2, strict=True
        ):
            param.grad = None if grad is None else grad.clone()
            reference_param.grad = None if grad is None else grad.clone()

        optimizer.step()
        reference_optimizer.step()

        for parameter, reference_parameter in zip(
            parameters, reference_parameters, strict=True
        ):
            torch.testing.assert_close(
                parameter,
                reference_parameter,
                rtol=1e-6,
                atol=1e-8,
            )


def test_state_dict():
    parameters = [
        torch.nn.Parameter(torch.tensor([1.0, 2.0])),
        torch.nn.Parameter(torch.tensor([3.0, 5.0])),
    ]
    optimizer = AdamWOptimizer(
        param_groups=[
            {"parameters": [parameters[0]]},
            {
                "parameters": [parameters[1]],
                "learning_rate": 0.02,
                "weight_decay": 0.0,
                "beta_1": 0.8,
                "beta_2": 0.99,
            },
        ],
        learning_rate=0.01,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )

    for param in parameters:
        param.grad = torch.ones_like(param)

    optimizer.step()
    parameters[0].grad = torch.full_like(parameters[0], 0.25)
    parameters[1].grad = None
    optimizer.step()
    optimizer.set_learning_rates(num_steps=3, warmup_steps=2, total_steps=10)
    state_dict = optimizer.state_dict()

    new_parameters = [torch.nn.Parameter(p.detach().clone()) for p in parameters]

    new_optimizer = AdamWOptimizer(
        param_groups=[
            {"parameters": [new_parameters[0]]},
            {"parameters": [new_parameters[1]]},
        ],
        learning_rate=0.1,
        weight_decay=0.2,
        beta_1=0.7,
        beta_2=0.9,
    )
    new_optimizer.load_state_dict(state_dict)

    for param, new_param in zip(parameters, new_parameters, strict=True):
        torch.testing.assert_close(param, new_param, rtol=1e-6, atol=1e-8)

    for original_group, restored_group in zip(
        optimizer.param_groups, new_optimizer.param_groups, strict=True
    ):
        for name in (
            "learning_rate",
            "learning_rate_peak",
            "weight_decay",
            "beta_1",
            "beta_2",
        ):
            assert original_group[name] == restored_group[name]

        for name in ("m", "v"):
            for original, restored in zip(
                original_group[name], restored_group[name], strict=True
            ):
                torch.testing.assert_close(original, restored, rtol=0, atol=0)

        assert original_group["t"] == restored_group["t"]

    optimizer.set_learning_rates(num_steps=4, warmup_steps=2, total_steps=10)
    new_optimizer.set_learning_rates(num_steps=4, warmup_steps=2, total_steps=10)

    for param, new_param in zip(parameters, new_parameters, strict=True):
        param.grad = torch.full_like(param, -0.5)
        new_param.grad = param.grad.clone()

    optimizer.step()
    new_optimizer.step()

    for param, new_param in zip(parameters, new_parameters, strict=True):
        torch.testing.assert_close(param, new_param, rtol=0, atol=0)


def test_duplicate_parameters():
    param1 = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    param2 = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))

    param1_optimizer = AdamWOptimizer(
        param_groups=[{"parameters": [param1, param1]}],
        learning_rate=0.01,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )

    param2_optimizer = AdamWOptimizer(
        param_groups=[{"parameters": [param2]}],
        learning_rate=0.01,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )

    param1.grad = torch.ones_like(param1)
    param2.grad = torch.ones_like(param2)

    param1_optimizer.step()
    param2_optimizer.step()

    torch.testing.assert_close(param1, param2, rtol=1e-6, atol=1e-8)


def test_state_dict_independent_copies():
    param = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    optimizer = AdamWOptimizer(
        param_groups=[{"parameters": [param]}],
        learning_rate=0.01,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )
    param.grad = torch.ones_like(param)
    optimizer.step()
    state_dict = optimizer.state_dict()
    expected_state = deepcopy(state_dict)

    new_param = torch.nn.Parameter(param.detach().clone())
    new_optimizer = AdamWOptimizer(
        param_groups=[{"parameters": [new_param]}],
        learning_rate=0.01,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )
    new_optimizer.load_state_dict(state_dict)

    saved_group = state_dict["param_groups"][0]
    saved_group["first_moment"][0].add_(1)
    saved_group["second_moment"][0].add_(1)
    saved_group["time_steps"][0] += 1

    torch.testing.assert_close(optimizer.state_dict(), expected_state, rtol=0, atol=0)
    torch.testing.assert_close(
        new_optimizer.state_dict(), expected_state, rtol=0, atol=0
    )

    state_dict = optimizer.state_dict()
    param.grad = torch.full_like(param, -0.5)
    optimizer.step()

    torch.testing.assert_close(state_dict, expected_state, rtol=0, atol=0)
    torch.testing.assert_close(
        new_optimizer.state_dict(), expected_state, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "invalid_field",
    ["group_count", "moment_shape", "time_steps", "missing_peak", "learning_rate_peak"],
)
def test_load_state_dict_rejects_invalid_state(invalid_field):
    parameters = [
        torch.nn.Parameter(torch.tensor([1.0, 2.0])),
        torch.nn.Parameter(torch.tensor([3.0])),
    ]
    optimizer = AdamWOptimizer(
        param_groups=[{"parameters": [param]} for param in parameters],
        learning_rate=0.01,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )
    for param in parameters:
        param.grad = torch.ones_like(param)
    optimizer.step()
    expected_state = optimizer.state_dict()
    state_dict = deepcopy(expected_state)
    state_dict["param_groups"][0]["learning_rate"] = 0.5

    if invalid_field == "group_count":
        state_dict["param_groups"].pop()
    elif invalid_field == "moment_shape":
        state_dict["param_groups"][1]["first_moment"][0] = torch.zeros(99)
    elif invalid_field == "time_steps":
        state_dict["param_groups"][1]["time_steps"][0] = -1
    elif invalid_field == "learning_rate_peak":
        state_dict["param_groups"][1]["learning_rate_peak"] = 0.0
    else:
        state_dict["param_groups"][1].pop("learning_rate_peak")

    original_groups = optimizer.param_groups
    expected_error = KeyError if invalid_field == "missing_peak" else ValueError
    with pytest.raises(expected_error):
        optimizer.load_state_dict(state_dict)

    assert optimizer.param_groups is original_groups
    torch.testing.assert_close(optimizer.state_dict(), expected_state, rtol=0, atol=0)


@pytest.mark.parametrize(
    "num_steps, expected_factor",
    [(0, 0.0), (1, 0.5), (2, 1.0), (6, 0.5), (10, 0.0), (12, 0.0)],
)
def test_set_learning_rates(num_steps, expected_factor):
    parameters = [
        torch.nn.Parameter(torch.tensor([1.0])),
        torch.nn.Parameter(torch.tensor([2.0])),
    ]
    optimizer = AdamWOptimizer(
        param_groups=[
            {"parameters": [parameters[0]]},
            {"parameters": [parameters[1]], "learning_rate": 0.02},
        ],
        learning_rate=0.01,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )

    optimizer.set_learning_rates(num_steps=1, warmup_steps=2, total_steps=10)
    optimizer.set_learning_rates(num_steps=num_steps, warmup_steps=2, total_steps=10)

    for param_group, peak in zip(optimizer.param_groups, [0.01, 0.02], strict=True):
        assert param_group["learning_rate_peak"] == peak
        assert param_group["learning_rate"] == pytest.approx(peak * expected_factor)


@pytest.mark.parametrize(
    "num_steps, warmup_steps, total_steps",
    [(-1, 2, 10), (1, 0, 10), (1, 10, 10), (1, 11, 10), (1, 2, 0)],
)
def test_set_learning_rates_rejects_invalid_steps(num_steps, warmup_steps, total_steps):
    param = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = AdamWOptimizer(
        param_groups=[{"parameters": [param]}],
        learning_rate=0.01,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )
    expected_state = optimizer.state_dict()

    with pytest.raises(ValueError):
        optimizer.set_learning_rates(num_steps, warmup_steps, total_steps)

    torch.testing.assert_close(optimizer.state_dict(), expected_state, rtol=0, atol=0)


@pytest.mark.parametrize("num_steps", [0, 10, 12])
def test_state_dict_with_zero_learning_rate(num_steps):
    param = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    optimizer = AdamWOptimizer(
        param_groups=[
            {
                "parameters": [param],
                "learning_rate": 0.0,
                "learning_rate_peak": 0.02,
            }
        ],
        learning_rate=0.01,
        weight_decay=0.01,
        beta_1=0.9,
        beta_2=0.999,
    )
    optimizer.set_learning_rates(num_steps=1, warmup_steps=2, total_steps=10)
    param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.set_learning_rates(num_steps=num_steps, warmup_steps=2, total_steps=10)
    assert optimizer.param_groups[0]["learning_rate"] == 0.0
    state_dict = optimizer.state_dict()

    new_param = torch.nn.Parameter(param.detach().clone())
    new_optimizer = AdamWOptimizer(
        param_groups=[{"parameters": [new_param]}],
        learning_rate=0.1,
        weight_decay=0.2,
        beta_1=0.7,
        beta_2=0.9,
    )
    new_optimizer.load_state_dict(state_dict)
    torch.testing.assert_close(new_optimizer.state_dict(), state_dict, rtol=0, atol=0)

    optimizer.set_learning_rates(num_steps + 1, warmup_steps=2, total_steps=10)
    new_optimizer.set_learning_rates(num_steps + 1, warmup_steps=2, total_steps=10)
    param.grad = torch.full_like(param, -0.5)
    new_param.grad = param.grad.clone()
    optimizer.step()
    new_optimizer.step()

    torch.testing.assert_close(param, new_param, rtol=0, atol=0)
    torch.testing.assert_close(
        optimizer.state_dict(), new_optimizer.state_dict(), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("learning_rate", -0.01),
        ("learning_rate", float("nan")),
        ("learning_rate", float("inf")),
        ("learning_rate_peak", 0.0),
        ("learning_rate_peak", -0.01),
        ("learning_rate_peak", float("nan")),
        ("learning_rate_peak", float("inf")),
        ("learning_rate_peak", None),
    ],
)
def test_invalid_group_learning_rates(field, value):
    param = torch.nn.Parameter(torch.tensor([1.0]))
    param_group = {"parameters": [param], field: value}

    with pytest.raises(ValueError, match="learning_rate"):
        AdamWOptimizer(
            param_groups=[param_group],
            learning_rate=0.01,
            weight_decay=0.01,
            beta_1=0.9,
            beta_2=0.999,
        )
