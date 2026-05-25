from __future__ import annotations

import torch


def init_weights(module, mean: float = 0.0, std: float = 1.0):
    """Initialize linear layers with normal weights and biases."""
    if isinstance(module, torch.nn.Linear):
        torch.nn.init.normal_(module.weight, mean, std)
        if module.bias is not None:
            torch.nn.init.normal_(module.bias, mean, std)


def init_weights_gen(
    mean: float = 0.0,
    std: float = 1.0,
    mean_b: float = 0.0,
    std_b: float = 1.0,
    dist: int = 0,
):
    """Build a configurable initializer."""

    def _init(module):
        if not isinstance(module, torch.nn.Linear):
            return
        if dist == 0:
            torch.nn.init.normal_(module.weight, mean, std)
            if module.bias is not None:
                torch.nn.init.normal_(module.bias, mean_b, std_b)
        elif dist == 1:
            torch.nn.init.uniform_(module.weight, mean, std)
            if module.bias is not None:
                torch.nn.init.uniform_(module.bias, mean_b, std_b)
        elif dist == 2:
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.normal_(module.bias, mean_b, std_b)
        elif dist == 3:
            torch.nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                torch.nn.init.normal_(module.bias, mean_b, std_b)
        else:
            raise ValueError("dist must be in {0,1,2,3}")

    return _init


class Reservoir2(torch.nn.Module):
    """Single-layer random reservoir used by RLSM readouts."""

    def __init__(
        self,
        hidden_size: int,
        state_size: int,
        factors: tuple[float, ...] = (1.0,),
        activation: torch.nn.Module | None = None,
    ):
        super().__init__()
        self.factors = tuple(float(v) for v in factors)
        self.hidden_size = int(hidden_size)
        if activation is None:
            activation = torch.nn.LeakyReLU(0.5)
        self.network = torch.nn.Sequential(
            torch.nn.Linear(state_size, hidden_size, bias=True),
            activation,
        )
        self.init()

    def init(self):
        if len(self.factors) == 8:
            initializer = init_weights_gen(*self.factors[3:])
        else:
            initializer = init_weights
        self.apply(initializer)

    def forward(self, inputs):
        scale = self.factors[0] if len(self.factors) > 0 else 1.0
        return self.network(inputs * scale)


class randomRNN(torch.nn.Module):
    """Random recurrent feature extractor used by RRLSM."""

    def __init__(
        self,
        hidden_size: int,
        state_size: int,
        factors: tuple[float, ...] = (1.0, 1.0, 1.0),
        extend: bool = False,
    ):
        super().__init__()
        self.factors = tuple(float(v) for v in factors)
        self.extend = bool(extend)
        self.hidden_size = int(hidden_size // 2) if self.extend else int(hidden_size)
        self.rnn_cell = torch.nn.Sequential(
            torch.nn.Linear(state_size + self.hidden_size, self.hidden_size, bias=True),
            torch.nn.Tanh(),
        )
        if self.extend:
            self.path_proj = torch.nn.Sequential(
                torch.nn.Linear(state_size, self.hidden_size, bias=True),
                torch.nn.Tanh(),
            )
        self.apply(init_weights)

    def forward(self, sequence_inputs):
        """Process sequence with shape (time, batch, state_size)."""
        if sequence_inputs.ndim != 3:
            raise ValueError("sequence_inputs must have shape (time, batch, state_size)")
        device = sequence_inputs.device
        dtype = sequence_inputs.dtype
        num_times = sequence_inputs.shape[0]
        num_paths = sequence_inputs.shape[1]
        h = torch.zeros(num_paths, self.hidden_size, dtype=dtype, device=device)
        if self.extend:
            hs = torch.zeros(num_times, num_paths, self.hidden_size * 2, dtype=dtype, device=device)
            f0 = self.factors[0] if len(self.factors) > 0 else 1.0
            f1 = self.factors[1] if len(self.factors) > 1 else 1.0
            f2 = self.factors[2] if len(self.factors) > 2 else 1.0
            for i in range(num_times):
                x = torch.cat([torch.tanh(sequence_inputs[i] * f0), h * f1], dim=-1)
                h = self.rnn_cell(x)
                hs[i] = torch.cat([h, self.path_proj(sequence_inputs[i] * f2)], dim=-1)
            return hs
        hs = torch.zeros(num_times, num_paths, self.hidden_size, dtype=dtype, device=device)
        f0 = self.factors[0] if len(self.factors) > 0 else 1.0
        f1 = self.factors[1] if len(self.factors) > 1 else 1.0
        for i in range(num_times):
            x = torch.cat([sequence_inputs[i] * f0, h * f1], dim=-1)
            h = self.rnn_cell(x)
            hs[i] = h
        return hs
