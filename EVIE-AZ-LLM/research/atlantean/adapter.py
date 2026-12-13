"""Causal residual SPI adapter for EVIE. All recurrent state is request-local.

Input is the causal Transformer hidden representation, never a hash of text.
One Atlantean step per byte token; no inference-time learning or hidden memory.
"""
from dataclasses import fields
import torch
from torch import nn
from .quadra_spi import SymbolicConfig, SymbolicPredictiveInterpreter, FieldState, SPIState


class AtlanteanResidual(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mode = cfg.spi_mode
        self.scale = cfg.spi_scale
        c = SymbolicConfig(nx=cfg.spi_grid, ny=cfg.spi_grid,
                           max_steps=cfg.context, adaptive_memory=cfg.spi_aux,
                           syntropy=cfg.spi_aux, feedback=cfg.spi_aux,
                           oscillation=cfg.spi_aux)
        self.spi = SymbolicPredictiveInterpreter(c)
        # Auxiliary branches are bundled in the full SPI core; disabled ones
        # are frozen so the optimizer does not treat them as active weights.
        for module, enabled in ((self.spi.neuroplasticity, c.adaptive_memory),
                                (self.spi.syntropy, c.syntropy),
                                (self.spi.feedback, c.feedback),
                                (self.spi.oscillator, c.oscillation)):
            module.requires_grad_(enabled)
        self.input_projection = nn.Linear(cfg.d_model, c.input_dim, bias=False)
        self.output_projection = nn.Linear(c.output_dim, cfg.d_model, bias=False)

    def initial_state(self, batch):
        # The same deterministic initial field for every row makes predictions
        # independent of batch order, grouping, or other requests.
        state = self.spi.initial_state(1, mode=self.mode)
        def expand(t):
            return t.expand(batch, *t.shape[1:]).clone()
        return SPIState(FieldState(*(expand(getattr(state.field, f.name))
                                     for f in fields(FieldState))),
                        expand(state.memory), expand(state.previous), 0)

    def step(self, x, state, *, diagnostics=False):
        if x.ndim != 2 or x.dtype not in (torch.float32, torch.float64):
            raise ValueError('SPI requires [batch, width] float32/float64 hidden states')
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        drive = self.input_projection(normalized)
        state, z, diag = self.spi.step(drive, state, self.mode, diagnostics=diagnostics)
        return x + self.scale * self.output_projection(z), state, diag

    def forward(self, x, mask=None):
        if x.ndim != 3 or not 1 <= x.shape[1] <= self.spi.config.max_steps:
            raise ValueError('SPI requires a nonempty bounded [batch, time, width] sequence')
        if mask is not None:
            if mask.shape != x.shape[:2] or not bool(((mask == 0) | (mask == 1)).all()):
                raise ValueError('SPI mask must be binary with shape [batch, time]')
            mask = mask.bool()
            if not bool(mask[:, 0].all()) or bool((~mask[:, :-1] & mask[:, 1:]).any()):
                raise ValueError('SPI requires nonempty right-padded sequences')
        state = self.initial_state(x.shape[0]); ys = []
        for i, token in enumerate(x.unbind(1)):
            old = state
            y, state, _ = self.step(token, old)
            if mask is not None:
                valid = mask[:, i, None]
                valid_grid = valid[:, :, None]
                state = SPIState(FieldState(*(torch.where(valid_grid, getattr(state.field, f.name),
                                                          getattr(old.field, f.name)) for f in fields(FieldState))),
                                 torch.where(valid, state.memory, old.memory),
                                 torch.where(valid, state.previous, old.previous), state.step)
                y = torch.where(valid, y, token)
            ys.append(y)
        return torch.stack(ys, 1)

    def pack_state(self, state):
        """Lossless float tensor, no pickled Python objects. Step is the KV position."""
        return torch.cat([getattr(state.field, f.name).flatten(1) for f in fields(FieldState)]
                         + [state.memory, state.previous], dim=-1)

    def unpack_state(self, packed, step):
        c = self.spi.config; n = c.neurons
        if packed.shape != (1, 5*n + 2*c.input_dim) or not bool(torch.isfinite(packed).all()):
            raise ValueError('invalid cached SPI state')
        parts = packed.split([n]*5 + [c.input_dim]*2, dim=-1)
        return SPIState(FieldState(*(t.reshape(1, c.nx, c.ny) for t in parts[:5])),
                        parts[5], parts[6], step)
