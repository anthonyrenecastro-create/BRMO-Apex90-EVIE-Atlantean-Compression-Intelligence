from dataclasses import replace
import math

import pytest
import torch

from research.atlantean.quadra_spi import (SymbolicConfig, FieldState, create_model, laplacian, discrete_q,
    semi_implicit_phi1, conservative_transport, exact_log_reaction, bounded_gain,
    bounded_threshold, hard_spike_with_surrogate, encode_text, HRMITFieldAdapter, MODES)


torch.set_num_threads(2)


@pytest.fixture
def cfg():
    return SymbolicConfig(input_dim=8, hidden_dim=16, output_dim=6, nx=5, ny=6)


def test_laplacian_constant_and_mode(cfg):
    x = torch.ones((1, cfg.nx, cfg.ny), dtype=torch.float64)
    assert torch.equal(laplacian(x), torch.zeros_like(x))
    mode = torch.cos(2 * math.pi * torch.arange(cfg.ny, dtype=x.dtype) / cfg.ny)[None, None, :].expand_as(x)
    q = discrete_q(cfg.nx, cfg.ny, cfg.h, dtype=x.dtype)[0, 1]
    assert torch.allclose(laplacian(mode, cfg.h), -q * mode, atol=1e-12)


def test_semi_implicit_mode_growth_and_damping(cfg):
    mode = torch.cos(2 * math.pi * torch.arange(cfg.ny, dtype=torch.float64) / cfg.ny)[None, None, :].repeat(1, cfg.nx, 1)
    phi = 1e-7 * mode
    q = discrete_q(cfg.nx, cfg.ny, cfg.h, dtype=phi.dtype)[0, 1]
    expected = phi * (1 + cfg.dt * (cfg.r + cfg.gamma1 * q)) / (1 + cfg.dt * cfg.kappa1 * q**2)
    actual = semi_implicit_phi1(phi, torch.zeros_like(phi), cfg)
    assert torch.allclose(actual, expected, rtol=1e-10, atol=1e-15)
    fine = torch.cos(math.pi * torch.arange(cfg.ny, dtype=phi.dtype))[None, None, :].repeat(1, cfg.nx, 1) * 1e-6
    assert semi_implicit_phi1(fine, torch.zeros_like(fine), cfg).norm() < fine.norm()


def test_temporal_refinement(cfg):
    rng = torch.Generator().manual_seed(12)
    initial = 0.05 * torch.randn(1, cfg.nx, cfg.ny, dtype=torch.float64, generator=rng)
    potential = torch.zeros_like(initial)
    def integrate(n):
        field = initial
        for _ in range(n):
            field = semi_implicit_phi1(field, potential, cfg, 0.2/n)
        return field
    reference = integrate(128)
    assert (integrate(8) - reference).norm() < (integrate(4) - reference).norm()


def test_transport_mass_positivity_and_subdivision(cfg):
    cfg = replace(cfg, d5=0.6, chi5=3.0, dt=2.0)
    rng = torch.Generator().manual_seed(7)
    rho = torch.rand(2, cfg.nx, cfg.ny, dtype=torch.float64, generator=rng) + 0.1
    Phi = torch.rand(rho.shape, dtype=rho.dtype, generator=rng)
    mass = rho.sum((-2, -1))
    for _ in range(8):
        rho, substeps = conservative_transport(rho, Phi, cfg)
        assert substeps > 1 and (rho > 0).all()
        assert torch.allclose(rho.sum((-2, -1)), mass, rtol=1e-12, atol=1e-12)


def test_chemotaxis_direction(cfg):
    cfg = replace(cfg, chi5=0.5)
    rho = torch.ones(1, cfg.nx, cfg.ny, dtype=torch.float64)
    Phi = torch.zeros_like(rho); Phi[0, 2, 2] = 1
    after, _ = conservative_transport(rho, Phi, cfg)
    assert after[0, 2, 2] > 1
    assert torch.allclose(after.sum(), rho.sum())


def test_reaction_toward_reference(cfg):
    cfg = replace(cfg, omega5=-0.3)
    rho = torch.tensor([0.25, 1., 4.], dtype=torch.float64)
    reacted = exact_log_reaction(rho, cfg, 1.)
    assert reacted[0] > rho[0] and reacted[2] < rho[2] and reacted[1] == 1.
    assert torch.allclose(exact_log_reaction(reacted, cfg, 1.), exact_log_reaction(rho, cfg, 2.))


def test_bounded_mappings(cfg):
    phi = torch.tensor([-1e4, 0., 1e4])
    theta = bounded_threshold(phi, cfg)
    assert cfg.theta_min <= theta.min() <= theta.max() <= cfg.theta_max
    assert theta[0] > theta[2] and theta[1] == cfg.theta0
    gain = bounded_gain(torch.tensor([0.01, 1., 1e4]), cfg)
    assert cfg.gain_min <= gain.min() <= gain.max() <= cfg.gain_max
    assert gain[0] < gain[1] < gain[2] and gain[1] == cfg.g0


def test_spike_and_surrogate():
    x = torch.tensor([-1., 0., 1.], requires_grad=True)
    s = hard_spike_with_surrogate(x, 5.)
    assert torch.equal(s, torch.tensor([0., 1., 1.]))
    s.sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad > 0).all()


def test_lif_reset_and_potential(cfg):
    model = create_model(replace(cfg, pattern=False))
    layer = model.field_update
    with torch.no_grad():
        layer.input_projection.weight.zero_(); layer.input_projection.bias.fill_(1.)
        layer.recurrent.weight.zero_()
    state = layer.initial_state(1)
    new, z, _ = layer(torch.zeros(1, cfg.input_dim), state)
    assert torch.equal(new.s, torch.ones_like(new.s))
    assert torch.equal(new.v, torch.full_like(new.v, cfg.vreset))
    assert torch.allclose(new.Phi, torch.full_like(new.Phi, cfg.eta))
    assert z.shape == (1, cfg.output_dim) and z.abs().max() <= 1
    assert torch.equal(state.Phi, torch.zeros_like(state.Phi))


@pytest.mark.parametrize('mode', MODES)
def test_modes_and_determinism(cfg, mode):
    model = create_model(cfg)
    x = torch.randn(1, 12, cfg.input_dim, generator=torch.Generator().manual_seed(3))
    y1, state = model(x, mode=mode)
    y2, _ = model(x, mode=mode)
    assert torch.equal(y1, y2) and torch.isfinite(y1).all()
    assert (state.field.rho > 0).all()
    assert torch.all((state.field.Phi >= 0) & (state.field.Phi <= 1))
    if mode in ('lif', 'feedback_off'):
        assert not state.field.Phi.any()
    if mode in ('lif', 'resource'):
        assert not state.field.phi1.any()
    if mode in ('lif', 'excitability'):
        assert torch.equal(state.field.rho, torch.ones_like(state.field.rho))
    if mode == 'static':
        initial = model.initial_state(mode=mode)
        assert torch.equal(state.field.rho, initial.field.rho)
        assert torch.equal(state.field.phi1, initial.field.phi1)


def test_streaming_and_session_isolation(cfg):
    cfg = replace(cfg, adaptive_memory=True, syntropy=True, feedback=True, oscillation=True)
    model = create_model(cfg)
    x = torch.randn(2, 10, cfg.input_dim, generator=torch.Generator().manual_seed(19))
    all_out, _ = model(x)
    a, s = model(x[:, :4]); b, _ = model(x[:, 4:], s)
    assert torch.equal(all_out, torch.cat((a,b), dim=1))
    before = model.process(x[0])
    model.process(x[1])
    assert model.process(x[0]) == before


def test_bptt_finite_gradients(cfg):
    model = create_model(cfg).train()
    x = torch.randn(2, 8, cfg.input_dim, generator=torch.Generator().manual_seed(5))
    y, _ = model(x)
    y.square().mean().backward()
    grad = model.field_update.input_projection.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)


def test_invalid_states_rejected(cfg):
    model = create_model(cfg)
    state = model.field_update.initial_state(1)
    bad = FieldState(state.phi1, -state.rho, state.Phi, state.v, state.s)
    with pytest.raises(FloatingPointError):
        model.field_update(torch.zeros(1, cfg.input_dim), bad)
    with pytest.raises(FloatingPointError):
        model.process([float('nan')] * cfg.input_dim)
    with pytest.raises(ValueError):
        model.process([0.] * (cfg.input_dim + 1))
    with pytest.raises(ValueError):
        replace(cfg, omega5=1.)


def test_text_encoder(cfg):
    model = create_model(cfg)
    _, a = encode_text('alpha beta', 128, 5)
    _, b = encode_text('alpha beta', 128, 5)
    _, c = encode_text('gamma delta', 128, 5)
    assert torch.equal(a,b) and not torch.equal(a,c)
    assert model.analyze('alpha beta') == model.analyze('alpha beta')
    assert len(model.analyze('alpha beta')['representation']) == cfg.output_dim


def test_hrmit_zero_coupling_bypasses_spi(cfg, monkeypatch):
    adapter = HRMITFieldAdapter(create_model(cfg), 12, 32)
    state = adapter.initial_state(2)
    token = torch.tensor([1, 5])
    anchor = torch.ones_like(state.c)
    e = adapter.embedding(token)
    joined = torch.cat((state.c, e), -1)
    i, f, candidate = adapter.gates(joined).chunk(3, -1)
    expected_c = f.sigmoid()*state.c + i.sigmoid()*candidate.tanh() + .1*anchor
    expected_h = .95*state.h + .05*adapter.slow(joined)
    expected_logits = adapter.Wo(expected_c + .3*expected_h)
    actual, active = adapter.step(token, state, lam=.2, mu=.1)
    assert active.spi is not None and actual.shape == expected_logits.shape
    def forbid(*args, **kwargs):
        raise AssertionError('zero coupling must bypass fields')
    monkeypatch.setattr(adapter.spi, 'step', forbid)
    logits, new = adapter.step(token, state, lam=0, mu=0, beta=.1, anchor=anchor)
    assert torch.equal(logits, expected_logits) and torch.equal(new.c, expected_c)
    assert torch.equal(new.h, expected_h) and new.spi is None


def test_spatial_refinement():
    exact = (2 * math.pi)**2
    errors = [abs(float(discrete_q(n, n, 1/n, dtype=torch.float64)[0,1]) - exact) for n in (8,16,32)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[0]/errors[1] > 3.8


def test_default_text_activates_field_feedback():
    model = create_model()
    result = model.analyze('Field dynamics modulate temporal neural computation.')
    d = result['diagnostics']
    assert 0 < d['mean_firing_rate'] < 1
    assert 0 < d['rho_min'] < 1 < d['rho_max']
    assert abs(d['resource_mass'][0]-256) < 1e-3
    assert len(result['representation']) == 64
