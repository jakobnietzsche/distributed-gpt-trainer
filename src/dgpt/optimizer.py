import math

import torch


class AdamWOptimizer:
    """
    Used for updating model parameters using the AdamW optimization algorithm.
    Args:
    param_groups: Parameter groups with optional hyperparameter overrides.
    learning_rate: Default initial and peak learning rate for each group.
    weight_decay: Rate at which parameters are decayed toward zero.
    beta_1: Decay rate for the moving average of gradients.
    beta_2: Decay rate for the moving average of squared gradients.
    Both betas are used to scale parameter updates based on gradient history. beta_1 is for momentum, beta_2 is for magnitude.
    """

    def __init__(
        self,
        param_groups: list[dict],
        learning_rate: float,
        weight_decay: float,
        beta_1: float,
        beta_2: float,
    ) -> None:

        self._validate_hyperparameters(
            learning_rate=learning_rate,
            learning_rate_peak=learning_rate,
            weight_decay=weight_decay,
            beta_1=beta_1,
            beta_2=beta_2,
        )
        self.param_groups = []
        seen_ids = set()

        for param_group in param_groups:
            parameters = []
            group_ids = set()
            for param in param_group["parameters"]:
                param_id = id(param)

                if param_id in seen_ids:
                    raise ValueError("A parameter cannot belong to multiple groups")

                if param_id not in group_ids:
                    parameters.append(param)
                    group_ids.add(param_id)

            group_learning_rate = param_group.get("learning_rate", learning_rate)
            group = {
                "parameters": parameters,
                "learning_rate": group_learning_rate,
                "learning_rate_peak": param_group.get(
                    "learning_rate_peak", group_learning_rate
                ),
                "weight_decay": param_group.get("weight_decay", weight_decay),
                "beta_1": param_group.get("beta_1", beta_1),
                "beta_2": param_group.get("beta_2", beta_2),
            }

            self._validate_hyperparameters(
                learning_rate=group["learning_rate"],
                learning_rate_peak=group["learning_rate_peak"],
                weight_decay=group["weight_decay"],
                beta_1=group["beta_1"],
                beta_2=group["beta_2"],
            )

            group["m"] = [torch.zeros_like(p) for p in parameters]
            group["v"] = [torch.zeros_like(p) for p in parameters]
            group["t"] = [0 for _ in parameters]

            self.param_groups.append(group)
            seen_ids.update(group_ids)

    def step(self) -> None:
        for param_group in self.param_groups:
            parameters = param_group["parameters"]
            learning_rate = param_group["learning_rate"]
            weight_decay = param_group["weight_decay"]
            beta_1 = param_group["beta_1"]
            beta_2 = param_group["beta_2"]
            m = param_group["m"]
            v = param_group["v"]
            t = param_group["t"]
            for i, param in enumerate(parameters):
                if (gradient := param.grad) is None:
                    continue

                t[i] += 1

                m[i] = beta_1 * m[i] + (1 - beta_1) * gradient
                v[i] = beta_2 * v[i] + (1 - beta_2) * (gradient * gradient)
                m_hat = m[i] / (1 - beta_1 ** t[i])
                v_hat = v[i] / (1 - beta_2 ** t[i])

                with torch.no_grad():
                    param *= 1 - learning_rate * weight_decay
                    param -= learning_rate * (m_hat / (torch.sqrt(v_hat) + 1e-8))

    def set_learning_rates(self, num_steps: int, warmup_steps: int, total_steps: int) -> None:
        """Apply warmup and cosine decay; update zero starts at a zero rate."""
        if (warmup_steps <= 0 or total_steps <= 0 or warmup_steps >= total_steps or num_steps < 0):
            raise ValueError("Expected num_steps >= 0 and 0 < warmup_steps < total_steps")
        
        if num_steps <= warmup_steps:
            factor = num_steps / warmup_steps
        elif num_steps <= total_steps:
            decay_progress = (num_steps - warmup_steps) / (total_steps - warmup_steps)
            factor = 0.5 * (1 + math.cos(math.pi * decay_progress))
        else:
            factor = 0.0

        for param_group in self.param_groups:
            param_group["learning_rate"] = param_group["learning_rate_peak"] * factor

    def zero_grad(self) -> None:
        for param_group in self.param_groups:
            for param in param_group["parameters"]:
                param.grad = None

    def state_dict(self) -> dict:
        """Return independent copies of each group's settings and state."""
        param_groups = []
        for param_group in self.param_groups:
            group = {
                "learning_rate": param_group["learning_rate"],
                "learning_rate_peak": param_group["learning_rate_peak"],
                "weight_decay": param_group["weight_decay"],
                "beta_1": param_group["beta_1"],
                "beta_2": param_group["beta_2"],
                "first_moment": [m.detach().clone() for m in param_group["m"]],
                "second_moment": [v.detach().clone() for v in param_group["v"]],
                "time_steps": param_group["t"].copy(),
            }
            param_groups.append(group)

        return {"param_groups": param_groups}

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore by group and parameter order, keeping current parameters."""
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError("Optimizer state group count does not match")

        new_groups = []
        for group_index, (param_group, saved_group) in enumerate(
            zip(self.param_groups, saved_groups, strict=True)
        ):
            parameters = param_group["parameters"]
            learning_rate = saved_group["learning_rate"]
            learning_rate_peak = saved_group["learning_rate_peak"]
            weight_decay = saved_group["weight_decay"]
            beta_1 = saved_group["beta_1"]
            beta_2 = saved_group["beta_2"]
            first_moments = saved_group["first_moment"]
            second_moments = saved_group["second_moment"]
            steps = saved_group["time_steps"]
            group_name = f"param_groups[{group_index}]"

            if not (
                len(first_moments)
                == len(second_moments)
                == len(steps)
                == len(parameters)
            ):
                raise ValueError(f"{group_name} parameter count does not match")

            for i, param in enumerate(parameters):
                for name, moment in (
                    ("first_moment", first_moments[i]),
                    ("second_moment", second_moments[i]),
                ):
                    if not isinstance(moment, torch.Tensor):
                        raise TypeError(f"{group_name}.{name}[{i}] must be a tensor")
                    if moment.shape != param.shape:
                        raise ValueError(
                            f"{group_name}.{name}[{i}] shape must match parameter[{i}]"
                        )

                if type(steps[i]) is not int or steps[i] < 0:
                    raise ValueError(
                        f"{group_name}.time_steps[{i}] must be a non-negative integer"
                    )

            self._validate_hyperparameters(
                learning_rate=learning_rate,
                learning_rate_peak=learning_rate_peak,
                weight_decay=weight_decay,
                beta_1=beta_1,
                beta_2=beta_2,
            )

            group = {
                "parameters": parameters,
                "learning_rate": learning_rate,
                "learning_rate_peak": learning_rate_peak,
                "weight_decay": weight_decay,
                "beta_1": beta_1,
                "beta_2": beta_2,
                "m": [
                    moment.detach().to(device=p.device, dtype=p.dtype).clone()
                    for moment, p in zip(first_moments, parameters, strict=True)
                ],
                "v": [
                    moment.detach().to(device=p.device, dtype=p.dtype).clone()
                    for moment, p in zip(second_moments, parameters, strict=True)
                ],
                "t": steps.copy(),
            }
            new_groups.append(group)

        self.param_groups = new_groups

    @staticmethod
    def _validate_hyperparameters(
        learning_rate: float,
        learning_rate_peak: float,
        weight_decay: float,
        beta_1: float,
        beta_2: float,
    ) -> None:
        if (
            not isinstance(learning_rate, float)
            or not math.isfinite(learning_rate)
            or learning_rate < 0
            or not isinstance(learning_rate_peak, float)
            or not math.isfinite(learning_rate_peak)
            or learning_rate_peak <= 0
            or not isinstance(weight_decay, float)
            or not math.isfinite(weight_decay)
            or weight_decay < 0
            or not isinstance(beta_1, float)
            or not (0 < beta_1 < 1)
            or not isinstance(beta_2, float)
            or not (0 < beta_2 < 1)
        ):
            raise ValueError(
                "Expected finite float hyperparameters: learning_rate >= 0, "
                "learning_rate_peak > 0, weight_decay >= 0, and betas in (0, 1)"
            )
