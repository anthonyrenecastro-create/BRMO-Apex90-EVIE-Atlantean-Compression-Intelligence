"""Quadra Matrix SPI / Atlantean: CPU-first, explicit-state research implementation.

Implements equations (5)-(10) of Atlantean Algorithm, revised 2026-12-03.
Neural weights are untrained unless a trained checkpoint is loaded.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, fields, replace
from typing import Literal

import torch
from torch import nn, Tensor

APP_VERSION = "2.0.0-alpha"
MODEL_VERSION = "spi-atlantean-0.2.0"
Mode = Literal["coupled", "lif", "static", "excitability", "resource", "feedback_off"]
MODES = ("coupled", "lif", "static", "excitability", "resource", "feedback_off")


@dataclass(frozen=True)
class SymbolicConfig:
    input_dim: int = 128
    hidden_dim: int = 256
    output_dim: int = 64
    nx: int = 16
    ny: int = 16
    h: float = 1.0
    dt: float = 0.1
    max_field_dt: float = 0.1
    r: float = -0.10
    alpha1: float = 1.0
    gamma1: float = 0.9
    kappa1: float = 0.5
    zeta: float = 0.2
    rho0: float = 1.0
    d5: float = 0.1
    omega5: float = 0.0
    chi5: float = 0.3
    theta0: float = 0.5
    a_theta: float = 0.25
    theta_min: float = 0.15
    theta_max: float = 1.0
    g0: float = 1.0
    gain_min: float = 0.25
    gain_max: float = 2.0
    vrest: float = 0.0
    vreset: float = 0.0
    decay: float = 0.85
    eta: float = 0.1
    surrogate_slope: float = 5.0
    phi_noise: float = 0.01
    transport_safety: float = 0.9
    max_substeps: int = 512
    max_steps: int = 256
    seed: int = 42
    # Optional original SPI branches, isolated from the reference SNN control.
    pattern: bool = True
    adaptive_memory: bool = False
    syntropy: bool = False
    feedback: bool = False
    oscillation: bool = False
    memory_decay: float = 0.9
    oscillation_rate: float = 0.1

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, (float, int)) and not math.isfinite(value):
                raise ValueError(f"{f.name} must be finite")
        for name in ("input_dim", "hidden_dim", "output_dim", "nx", "ny", "max_substeps", "max_steps"):
            v = getattr(self, name)
            if type(v) is not int or v <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if min(self.nx, self.ny) < 3 or self.nx * self.ny > 4096:
            raise ValueError("grid must have at least 3 cells per axis and at most 4096 total")
        if min(self.h, self.dt, self.max_field_dt, self.alpha1, self.kappa1,
               self.rho0, self.d5, self.surrogate_slope) <= 0:
            raise ValueError("positive numerical parameters required")
        if min(self.gamma1, self.chi5, self.a_theta, self.phi_noise) < 0 or self.omega5 > 0:
            raise ValueError("nonnegative couplings/noise and omega5 <= 0 required")
        if not (self.vrest < self.theta_min <= self.theta0 <= self.theta_max and self.vreset < self.theta_min):
            raise ValueError("invalid threshold/reset bounds")
        if not 0 < self.gain_min <= self.g0 <= self.gain_max:
            raise ValueError("invalid gain bounds")
        if not (0 <= self.decay < 1 and 0 < self.eta <= 1 and 0 < self.transport_safety < 1 and 0 <= self.memory_decay < 1):
            raise ValueError("invalid retention, feedback, or safety parameter")

    @property
    def neurons(self):
        return self.nx * self.ny


@dataclass(frozen=True)
class FieldState:
    phi1: Tensor
    rho: Tensor
    Phi: Tensor
    v: Tensor
    s: Tensor

    def detach(self):
        return FieldState(*(getattr(self, f.name).detach() for f in fields(self)))


@dataclass(frozen=True)
class SPIState:
    field: FieldState
    memory: Tensor
    previous: Tensor
    step: int = 0

    def detach(self):
        return SPIState(self.field.detach(), self.memory.detach(), self.previous.detach(), self.step)


def laplacian(u: Tensor, h: float = 1.0) -> Tensor:
    """Periodic centered 5-point stencil on the last two axes."""
    return (u.roll(1, -2) + u.roll(-1, -2) + u.roll(1, -1) + u.roll(-1, -1) - 4 * u) / h**2


def discrete_q(nx: int, ny: int, h: float, *, device=None, dtype=torch.float32) -> Tensor:
    kx = torch.fft.fftfreq(nx, device=device, dtype=dtype)
    ky = torch.fft.rfftfreq(ny, device=device, dtype=dtype)
    return 4 * (torch.sin(math.pi * kx[:, None])**2 + torch.sin(math.pi * ky[None, :])**2) / h**2


def semi_implicit_phi1(phi1: Tensor, Phi: Tensor, cfg: SymbolicConfig, dt: float | None = None) -> Tensor:
    """Eq. 5: implicit bi-Laplacian, explicit remaining terms."""
    dt = cfg.dt if dt is None else dt
    q = discrete_q(cfg.nx, cfg.ny, cfg.h, device=phi1.device, dtype=phi1.dtype)
    rhs = phi1 + dt * (cfg.r * phi1 - cfg.alpha1 * phi1**3
                       - cfg.gamma1 * laplacian(phi1, cfg.h) + cfg.zeta * laplacian(Phi, cfg.h))
    return torch.fft.irfft2(torch.fft.rfft2(rhs) / (1 + dt * cfg.kappa1 * q**2), s=(cfg.nx, cfg.ny))


def require_valid(*tensors: Tensor, rho: Tensor | None = None):
    if any(not bool(torch.isfinite(t).all()) for t in tensors):
        raise FloatingPointError("nonfinite field/neural state; step rejected")
    if rho is not None and (not bool(torch.isfinite(rho).all()) or not bool((rho > 0).all())):
        raise FloatingPointError("nonpositive/nonfinite resource; step rejected")


def exact_log_reaction(rho: Tensor, cfg: SymbolicConfig, dt: float) -> Tensor:
    """Eq. 6. No projection, clamping or artificial resource creation."""
    if cfg.omega5 == 0:
        return rho
    return cfg.rho0 * torch.exp(math.exp(cfg.omega5 * dt) * torch.log(rho / cfg.rho0))


def conservative_transport(rho: Tensor, Phi: Tensor, cfg: SymbolicConfig,
                           dt: float | None = None) -> tuple[Tensor, int]:
    """Periodic face flux, centered diffusion, upwind chemotactic drift.

    Subdivide using a sufficient positivity CFL bound. Reaction is separate.
    Each shared face flux enters adjacent cells with opposite signs.
    """
    dt = cfg.dt if dt is None else dt
    require_valid(Phi, rho=rho)
    h = cfg.h
    vx = cfg.chi5 * (Phi.roll(-1, -2) - Phi) / h
    vy = cfg.chi5 * (Phi.roll(-1, -1) - Phi) / h
    outward = (4 * cfg.d5 / h**2 + (vx.relu() + (-vx.roll(1, -2)).relu()
                + vy.relu() + (-vy.roll(1, -1)).relu()) / h)
    n = max(1, math.ceil(dt * float(outward.detach().amax()) / cfg.transport_safety))
    while n <= cfg.max_substeps:
        subdt = dt / n
        updated = rho
        good = True
        for _ in range(n):
            rx, ry = updated.roll(-1, -2), updated.roll(-1, -1)
            jx = -cfg.d5 * (rx - updated) / h + torch.where(vx >= 0, vx * updated, vx * rx)
            jy = -cfg.d5 * (ry - updated) / h + torch.where(vy >= 0, vy * updated, vy * ry)
            candidate = updated - subdt * (jx - jx.roll(1, -2) + jy - jy.roll(1, -1)) / h
            if not bool(torch.isfinite(candidate).all() and (candidate > 0).all()):
                good = False
                break
            updated = candidate
        if good:
            return updated, n
        n *= 2  # retry from original state, never advance on rejected steps
    raise FloatingPointError("resource transport exceeded substep budget; step rejected")


def bounded_threshold(phi1: Tensor, cfg: SymbolicConfig) -> Tensor:
    return (cfg.theta0 - cfg.a_theta * phi1.tanh()).clamp(cfg.theta_min, cfg.theta_max)


def bounded_gain(rho: Tensor, cfg: SymbolicConfig) -> Tensor:
    return (cfg.g0 * 2 * rho / (rho + cfg.rho0)).clamp(cfg.gain_min, cfg.gain_max)


def hard_spike_with_surrogate(x: Tensor, slope: float) -> Tensor:
    """Binary forward; fast-sigmoid surrogate derivative in backward."""
    scaled = slope * x
    soft = 0.5 * (1 + scaled / (1 + scaled.abs()))
    hard = (x >= 0).to(x.dtype)
    return hard + (soft - soft.detach())


class AtlanteanFieldSNN(nn.Module):
    """Pure explicit-state field-modulated LIF recurrent layer."""
    def __init__(self, cfg: SymbolicConfig):
        super().__init__()
        self.cfg = cfg
        self.input_projection = nn.Linear(cfg.input_dim, cfg.neurons)
        self.recurrent = nn.Linear(cfg.neurons, cfg.neurons, bias=False)
        self.readout = nn.Linear(4 * cfg.neurons, cfg.output_dim)
        nn.init.orthogonal_(self.recurrent.weight, gain=0.5)

    def initial_state(self, batch: int, *, seed: int | None = None, mode: Mode = "coupled") -> FieldState:
        if mode not in MODES or batch < 1:
            raise ValueError("invalid mode or batch")
        p = self.input_projection.weight
        cfg = self.cfg
        shape = (batch, cfg.nx, cfg.ny)
        rng = torch.Generator(device="cpu").manual_seed(cfg.seed if seed is None else seed)
        noise = torch.randn(shape, generator=rng, dtype=p.dtype).to(p.device)
        noise = cfg.phi_noise * (noise - noise.mean(dim=(-2, -1), keepdim=True))
        zero = torch.zeros_like(noise)
        phi1 = zero if mode in ("lif", "resource") else noise
        rho = torch.full_like(noise, cfg.rho0)
        if mode == "static":  # static random-field control, normalized to rho0
            rho = torch.exp(0.1 * torch.randn(shape, generator=rng, dtype=p.dtype).to(p.device))
            rho = cfg.rho0 * rho / rho.mean(dim=(-2, -1), keepdim=True)
        return FieldState(phi1, rho, zero.clone(), torch.full_like(zero, cfg.vrest), zero.clone())

    def forward(self, drive: Tensor, state: FieldState, mode: Mode = "coupled", *, diagnostics=False):
        cfg = self.cfg
        if mode not in MODES or drive.ndim != 2 or drive.shape[1] != cfg.input_dim:
            raise ValueError("drive must be [batch, input_dim] and mode must be recognized")
        shape = (drive.shape[0], cfg.nx, cfg.ny)
        phi, rho, Phi, v, s_prev = (getattr(state, f.name) for f in fields(state))
        if any(t.shape != shape or t.device != drive.device or t.dtype != drive.dtype for t in (phi, rho, Phi, v, s_prev)):
            raise ValueError("field state shape/device/dtype mismatch")
        if drive.dtype not in (torch.float32, torch.float64):
            raise ValueError("field solver requires float32 or float64")
        require_valid(drive, phi, Phi, v, s_prev, rho=rho)
        if not bool(((Phi >= 0) & (Phi <= 1)).all() and ((s_prev == 0) | (s_prev == 1)).all()):
            raise ValueError("Phi must be in [0,1]; prior spikes must be binary")
        initial_mass = rho.sum(dim=(-2, -1)) * cfg.h**2 if diagnostics else None
        field_substeps = transport_substeps = 0
        phi_active = mode in ("coupled", "excitability", "feedback_off")
        rho_active = mode in ("coupled", "resource", "feedback_off")
        if mode == "feedback_off":
            Phi = torch.zeros_like(Phi)
        if mode in ("lif", "resource"):
            phi = torch.zeros_like(phi)
        if mode in ("lif", "excitability"):
            rho = torch.full_like(rho, cfg.rho0)
        if phi_active or rho_active:
            field_substeps = max(1, math.ceil(cfg.dt / cfg.max_field_dt))
            if field_substeps > cfg.max_substeps:
                raise FloatingPointError("field substep budget exceeded")
            dt = cfg.dt / field_substeps
            for _ in range(field_substeps):
                if phi_active:
                    phi = semi_implicit_phi1(phi, Phi, cfg, dt)
                if rho_active:
                    rho, count = conservative_transport(rho, Phi, cfg, dt)
                    transport_substeps += count
                    if transport_substeps > cfg.max_substeps:
                        raise FloatingPointError("total transport substep budget exceeded")
                    rho = exact_log_reaction(rho, cfg, dt)
                require_valid(phi, rho=rho)
        theta = bounded_threshold(phi, cfg)
        gain = bounded_gain(rho, cfg)
        current = gain * (self.input_projection(drive) + self.recurrent(s_prev.flatten(1))).reshape(shape)
        v_pre = cfg.vrest + cfg.decay * (v - cfg.vrest) + current
        require_valid(v_pre)
        s = hard_spike_with_surrogate(v_pre - theta, cfg.surrogate_slope)
        v = (1 - s) * v_pre + s * cfg.vreset
        Phi = torch.zeros_like(Phi) if mode in ("lif", "feedback_off") else (1 - cfg.eta) * Phi + cfg.eta * s
        z = torch.tanh(self.readout(torch.cat((s.flatten(1), v.flatten(1), phi.flatten(1), (rho / cfg.rho0).flatten(1)), dim=-1)))
        require_valid(z, v, Phi, rho=rho)
        diag = {}
        if diagnostics:
            mass = rho.sum(dim=(-2, -1)) * cfg.h**2
            diag = {"field_substeps": field_substeps, "transport_substeps": transport_substeps,
                    "firing_rate": float(s.detach().mean()), "rho_min": float(rho.detach().min()),
                    "rho_max": float(rho.detach().max()), "phi_abs_max": float(phi.detach().abs().max()),
                    "resource_mass": mass.detach().cpu().tolist(),
                    "max_step_mass_change": float((mass - initial_mass).detach().abs().max()),
                    "threshold_mean": float(theta.detach().mean()), "gain_mean": float(gain.detach().mean())}
        return FieldState(phi, rho, Phi, v, s), z, diag


# Original SPI modules retained as optional, explicit-state neural branches.
class PatternModule(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        return self.fc3(self.fc2(self.fc1(x).relu()).relu())


class NeuroplasticityManager(nn.Module):
    """Activation EMA only, not persistent synaptic learning."""
    def __init__(self, dim: int, decay: float):
        super().__init__()
        self.adaptation_layer = nn.Linear(dim, dim)
        self.decay = decay

    def forward(self, x, memory):
        adapted = self.adaptation_layer(x).tanh()
        return self.decay * memory + (1 - self.decay) * adapted


class SpikingSyntropyNN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.syntropy_layer = nn.Linear(dim, dim)

    def forward(self, x):
        return self.syntropy_layer(x).sigmoid()


class SpikingFeedbackNN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.feedback_layer = nn.Linear(dim, dim)

    def forward(self, x, feedback):
        return self.feedback_layer(x + 0.1 * feedback).relu()


class OscillatorySynapseTheory(nn.Module):
    """Optional deterministic phase modulation; no mutable model phase."""
    def __init__(self, dim: int, rate: float):
        super().__init__()
        self.oscillator = nn.Linear(dim, dim)
        self.rate = rate

    def forward(self, x, step: int):
        return self.oscillator(x).tanh() * math.sin((step + 1) * self.rate)


class SymbolicPredictiveInterpreter(nn.Module):
    def __init__(self, config: SymbolicConfig = SymbolicConfig()):
        super().__init__()
        self.config = config
        self.model_version = MODEL_VERSION
        c = config
        self.pattern_module = PatternModule(c.input_dim, c.hidden_dim)
        self.neuroplasticity = NeuroplasticityManager(c.input_dim, c.memory_decay)
        self.field_update = AtlanteanFieldSNN(c)  # replaces stateless SpikingFieldUpdateNN
        self.syntropy = SpikingSyntropyNN(c.input_dim)
        self.feedback = SpikingFeedbackNN(c.input_dim)
        self.oscillator = OscillatorySynapseTheory(c.input_dim, c.oscillation_rate)

    def initial_state(self, batch=1, *, seed=None, mode: Mode = "coupled"):
        field = self.field_update.initial_state(batch, seed=seed, mode=mode)
        zero = field.v.new_zeros((batch, self.config.input_dim))
        return SPIState(field, zero, zero.clone())

    def step(self, x: Tensor, state: SPIState, mode: Mode = "coupled", *, diagnostics=False):
        c = self.config
        if x.ndim != 2 or x.shape[1] != c.input_dim or state.memory.shape != x.shape or state.previous.shape != x.shape:
            raise ValueError("SPI drive/state shape mismatch")
        if state.step < 0:
            raise ValueError("negative state step")
        drive = x + 0.1 * self.pattern_module(x) if c.pattern else x
        memory = state.memory
        if c.adaptive_memory:
            memory = self.neuroplasticity(drive, memory)
            drive = drive + 0.1 * memory
        if c.syntropy:
            drive = drive * (0.5 + self.syntropy(drive))
        if c.feedback:
            drive = drive + 0.1 * self.feedback(drive, state.previous)
        if c.oscillation:
            drive = drive + 0.1 * self.oscillator(drive, state.step)
        field, z, diag = self.field_update(drive, state.field, mode, diagnostics=diagnostics)
        return SPIState(field, memory, drive, state.step + 1), z, diag

    def forward(self, x: Tensor, state: SPIState | None = None, mode: Mode = "coupled", *, seed=None):
        """[batch, time, input_dim] -> [batch, time, output_dim], explicit state."""
        if x.ndim != 3 or x.shape[-1] != self.config.input_dim or not 1 <= x.shape[1] <= self.config.max_steps:
            raise ValueError("expected [batch, time, input_dim] with bounded nonempty time axis")
        state = self.initial_state(x.shape[0], seed=seed, mode=mode) if state is None else state
        outputs = []
        for drive in x.unbind(dim=1):
            state, z, _ = self.step(drive, state, mode)
            outputs.append(z)
        return torch.stack(outputs, dim=1), state

    @torch.no_grad()
    def process(self, input_data, mode: Mode = "coupled") -> dict:
        """Independent numerical request, no cross-user memory or learning."""
        p = next(self.parameters())
        x = torch.as_tensor(input_data, dtype=p.dtype, device=p.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim != 2 or x.shape[1] != self.config.input_dim or not 1 <= x.shape[0] <= self.config.max_steps:
            raise ValueError(f"expected one {self.config.input_dim}-vector or a sequence of such vectors")
        require_valid(x)
        if bool((x.abs() > 100).any()):
            raise ValueError("input magnitude must not exceed 100")
        state = self.initial_state(mode=mode)
        diagnostics = []
        for drive in x:
            state, z, diag = self.step(drive.unsqueeze(0), state, mode, diagnostics=True)
            diagnostics.append(diag)
        return {"representation": z[0].cpu().tolist(), "steps": state.step, "mode": mode,
                "diagnostics": {**diagnostics[-1], "mean_firing_rate": sum(d["firing_rate"] for d in diagnostics) / len(diagnostics),
                                "min_rho_over_sequence": min(d["rho_min"] for d in diagnostics),
                                "max_mass_change_over_sequence": max(d["max_step_mass_change"] for d in diagnostics)},
                "model_version": self.model_version}

    def analyze(self, text: str, mode: Mode = "coupled") -> dict:
        tokens, vectors = encode_text(text, self.config.input_dim, self.config.max_steps)
        result = self.process(vectors, mode)
        return {**result, "text_length": len(text), "tokens": len(tokens), "encoder": "blake2b-token-char-ngram-v1",
                "interpretation": "deterministic experimental features; not semantic analysis or language generation"}


def encode_text(text: str, dim: int, max_steps: int):
    """Stable signed hashing of tokens and character ngrams; no external API."""
    if not isinstance(text, str) or not text.strip() or len(text) > 10000:
        raise ValueError("nonempty text of at most 10000 characters required")
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    if not 1 <= len(tokens) <= max_steps:
        raise ValueError(f"text must contain 1 to {max_steps} tokens")
    result = torch.zeros((len(tokens), dim))
    for row, token in enumerate(tokens):
        padded = "^" + token + "$"
        features = ["token:" + token] + [f"{n}:" + padded[i:i+n] for n in (2, 3) for i in range(len(padded)-n+1)]
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest, "little") % dim
            result[row, index] += 1 if digest[-1] & 1 else -1
    # Unit-norm hashes are too weak for the default LIF threshold. This fixed,
    # dimension-dependent scale is an explicit initialization choice, not learned.
    return tokens, 0.5 * math.sqrt(dim) * torch.nn.functional.normalize(result, dim=1)


def create_model(config: SymbolicConfig = SymbolicConfig(), checkpoint: str | None = None):
    """Deterministic initialization without altering the caller's CPU RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        model = SymbolicPredictiveInterpreter(config)
    if checkpoint:
        # Only locally trusted checkpoints; strict shapes, weights-only deserialization.
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


@dataclass(frozen=True)
class HRMITState:
    c: Tensor
    h: Tensor
    spi: SPIState | None

    def detach(self):
        return HRMITState(self.c.detach(), self.h.detach(), None if self.spi is None else self.spi.detach())


class HRMITFieldAdapter(nn.Module):
    """Standalone PyTorch reference of equations 11-13, NOT the original HRMIT cell.

    Inject original gates/weights in a real HRMIT port. Zero couplings bypass SPI.
    """
    def __init__(self, spi: SymbolicPredictiveInterpreter, cognitive_dim: int, vocab_size: int):
        super().__init__()
        self.spi = spi
        d = spi.config.input_dim
        self.cognitive_dim = cognitive_dim
        self.embedding = nn.Embedding(vocab_size, d)
        self.gates = nn.Linear(d + cognitive_dim, 3 * cognitive_dim)
        self.slow = nn.Linear(d + cognitive_dim, cognitive_dim)
        self.field_drive = nn.Linear(d + cognitive_dim, d)
        self.Wz = nn.Linear(spi.config.output_dim, cognitive_dim, bias=False)
        self.Ws = nn.Linear(spi.config.output_dim, cognitive_dim, bias=False)
        self.Wo = nn.Linear(cognitive_dim, vocab_size)

    def initial_state(self, batch: int):
        zero = self.embedding.weight.new_zeros((batch, self.cognitive_dim))
        return HRMITState(zero, zero.clone(), None)

    def step(self, token: Tensor, state: HRMITState, *, lam=0.0, mu=0.0, beta=0.0, anchor=None, mode: Mode = "coupled"):
        e = self.embedding(token)
        joined = torch.cat((state.c, e), dim=-1)
        i, f, candidate = self.gates(joined).chunk(3, dim=-1)
        c = f.sigmoid() * state.c + i.sigmoid() * candidate.tanh()
        if anchor is not None:
            c = c + beta * anchor
        h = 0.95 * state.h + 0.05 * self.slow(joined)
        spi_state = None
        if lam != 0 or mu != 0:
            spi_state = state.spi if state.spi is not None else self.spi.initial_state(e.shape[0], mode=mode)
            spi_state, z, _ = self.spi.step(self.field_drive(joined), spi_state, mode)
            c = c + lam * self.Wz(z)
            logits = self.Wo(c + 0.3 * h + mu * self.Ws(z))
        else:
            logits = self.Wo(c + 0.3 * h)
        return logits, HRMITState(c, h, spi_state)
