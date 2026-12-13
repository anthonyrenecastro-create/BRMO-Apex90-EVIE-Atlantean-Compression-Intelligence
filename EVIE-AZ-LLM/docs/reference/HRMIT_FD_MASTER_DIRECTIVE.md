# MASTER IMPLEMENTATION DIRECTIVE
## HRMIT-FD v1.0 — HRMIT-Equalibra

**Organization:** Axiom Zeta Innovations

**Objective:** Fully implement, train, evaluate and integrate HRMIT-FD as an experimental native intelligence engine within HRMIT-Equalibra, combining the original HRMIT architecture, Atlantean Algorithm, Helical Recursive Manifold computation and controlled neural field dynamics.

This is an implementation directive, not a request for another conceptual architecture, placeholder repository or theoretical whitepaper.

### 1. Preserve the existing foundation

Create a dedicated development branch named `feature/hrmit-fd`.

Preserve the conventional AZ-Transformer as our independent scientific control. Do not replace it or introduce experimental mechanisms into its baseline implementation.

Review and reuse the existing source materials:

- `research/hrmit/v1/`
- `research/hrmit/legacy/`
- `research/hrmit/attention/`
- `research/hrmit/field_dynamics/`
- `research/hrm/`
- `research/hybrid/`
- `docs/reference/Atlantean_Algorithm_Revised.docx`
- `research/hrmit/v1/nexus/results/diag_ift_coupling_notes.md`

Maintain original source provenance, licensing records and historical experimental results.

Resolve outstanding dependencies and licensing restrictions before redistribution.

### 2. Reconstruct the original HRMIT neural engine

Use the original JAX `HRMCognitionText` implementation as the architectural reference.

Preserve its cognitive and hierarchical recurrent states:

```python
e = embedding[token_id]

gates = concatenate([cog, e]) @ W_gates + b_gates

i_gate = sigmoid(gates[:d])
f_gate = sigmoid(gates[d:2*d])
g_cand = tanh(gates[2*d:])

new_cog = f_gate * cog + i_gate * g_cand

new_hier = (
    0.95 * hier
    + 0.05 * (concatenate([cog, e]) @ W_hier)
)

logits = (new_cog + 0.3 * new_hier) @ W_out
```

Preserve optional prompt anchoring in the historical baseline, while allowing its complete removal during controlled experiments.

Reimplement the trainable runtime using pure functional JAX operations, explicit parameter trees, explicit random keys and differentiable state transitions.

Support CPU execution and optional GPU/TPU acceleration.

Implement:

- Batched training and inference.
- Configurable cognitive and hierarchical dimensions.
- Sequence masking.
- Explicit end-of-sequence targets.
- Gradient clipping.
- AdamW optimization as a separately identified modernized variant.
- Learning-rate scheduling.
- Checkpointing and deterministic recovery.
- Numerical stability monitoring.
- Independent session states.

Preserve the original training configuration separately for reproducibility.

### 3. Implement the revised Atlantean Algorithm

Build an executable differentiable field-dynamics engine under `research/hrmit/field_dynamics/`.

Use the revised Atlantean Algorithm document as the mathematical reference.

The initial engine must implement:

**Field 1 — Neural excitability**

∂φ₁/∂t = rφ₁ − αφ₁³ − γ∇²φ₁ − κ∇⁴φ₁ + ζ∇²Φ

**Field 5 — Resource regulation**

∂φ₅/∂t = D∇²φ₅ + ωφ₅ ln(φ₅/ρ₀) − χ∇·(φ₅∇Φ)

**Global activity potential**

Maintain a bounded exponential moving average of projected neural activity, including spike activity where enabled.

Implement:

- Configurable one-dimensional and two-dimensional field domains.
- Explicit spatial discretization.
- Periodic and no-flux boundary conditions where mathematically appropriate.
- Semi-implicit integration for stiff high-order operators.
- Configurable timestep and solver substeps.
- Positivity-preserving resource dynamics.
- Bounded and normalized resource regulation.
- Numerical convergence tests.
- Field energy and stability diagnostics.

Do not assume that logarithmic nonlinearities guarantee stable memory, soliton formation or indefinite information retention.

Any adaptation of the original governing equations must be documented explicitly.

### 4. Implement field-modulated spiking neural dynamics

Implement a differentiable leaky integrate-and-fire neural layer.

The layer must include:

- Membrane potential.
- Configurable leakage.
- Input current.
- Dynamic firing threshold.
- Spike generation.
- Explicit reset behavior.
- Refractory dynamics.
- Surrogate gradients.
- Bounded field-dependent modulation.

Use φ₁ to regulate excitability and φ₅ to regulate resource-dependent neural parameters.

The field-to-neuron mapping must remain bounded and independently configurable.

Implement a differentiable readout that transforms neural and field activity into a computational state vector `z_t`.

Include a non-spiking continuous readout as a comparison control.

### 5. Couple Atlantean dynamics to HRMIT

Extend the original HRMIT recurrent state:

```python
HRMITFDState = {
    "cognitive": c_t,
    "hierarchical": h_t,
    "excitability_field": phi_1,
    "resource_field": phi_5,
    "global_potential": Phi,
    "membrane_potential": v_t,
    "spike_state": s_t
}
```

Add HRMIT-FD through bounded, trainable residual connections:

```python
field_context = field_readout(field_state)

field_residual = (
    coupling_strength
    * tanh(W_field @ field_context)
)

new_cog = baseline_cog_update + field_residual

logits = (
    W_output @ (new_cog + 0.3 * new_hier)
    + output_coupling * W_readout @ field_context
)
```

These equations are initial implementation candidates, not established optimal formulations.

Define tensor orientations, dimensions and normalization explicitly.

Initialize coupling strengths conservatively, including a zero-coupling configuration.

Implement bidirectional interaction:

1. HRMIT activity drives the Atlantean field engine.
2. Atlantean field states regulate neural activity.
3. Field readouts modulate subsequent HRMIT recurrent updates.
4. Updated neural activity contributes to the global activity potential.

Use an explicit causal update order to avoid circular dependencies.

With field coupling disabled, HRMIT-FD must reproduce the corresponding HRMIT baseline within numerical tolerance.

### 6. Address recurrent-state collapse

The historical IFT-coupling diagnostic demonstrated that stronger field coupling accelerated prompt-state collapse rather than improving retention.

Do not reproduce that architecture without a materially different mechanism.

Specifically investigate:

- Bounded residual coupling instead of indiscriminate state blending.
- Prompt-conditioned field initialization.
- Independent field channels instead of excessive mean-field contraction.
- State normalization and saturation monitoring.
- Preservation of distinguishable prompt trajectories.
- Gradient flow through long sequences.
- Sensitivity to differing prompt inputs.
- Controlled coupling-strength sweeps.

Measure hidden-state similarity, saturation, prompt retention time and generated-output collapse.

Field stabilization must not come at the expense of erasing meaningful differences between input states.

### 7. Implement HRMIT attention

Develop an attention-enabled HRMIT variant capable of accessing the sequence of encoded prompt states.

Implement:

- Query, key and value projections.
- Scaled dot-product attention.
- Causal masking where required.
- Padding masks.
- Configurable attention dimensions.
- Optional attention over field-derived representations.

Do not compress the entire prompt into a single fixed-dimensional vector as the only conditioning mechanism.

Create separate experimental configurations:

- Original HRMIT.
- HRMIT with attention.
- HRMIT with Atlantean fields.
- HRMIT with attention and Atlantean fields.

Evaluate these independently to establish which mechanisms contribute to improvement.

### 8. Integrate Helical Recursive Manifold computation

Inspect the existing HRM source and identify actual executable geometric mechanisms rather than relying on frontend telemetry or visualizations.

Implement a documented adapter connecting available HRM computations to HRMIT-FD.

Where supported by the original algorithms, investigate:

- Dynamic connectivity.
- Geometric state representation.
- Manifold-based neighborhood relationships.
- Local coherence.
- Curvature-related computational features.
- Recursive geometric transformations.
- Topology-preserving state updates.

Begin with a fixed-topology control.

Introduce dynamic topology as a separate experimental mechanism only after the fixed-topology implementation passes its tests.

Track topology validity, numerical stability and computational overhead.

Do not invent missing original HRM algorithms or claim that visual manifold representations constitute physical or mathematical validation.

### 9. Integrate T3n as an optional extension

After the initial two-field Atlantean engine is operational, establish a separate experimental configuration for the ten-field T3n governing equations.

Preserve the original mathematical formulations and separately document computational adaptations.

Correct unstable higher-order operator signs under the selected Laplacian convention.

Define the rank-three resonant tensor contraction explicitly.

Introduce additional fields incrementally, with stability tests and ablations for each.

The initial HRMIT-FD implementation must function independently of the complete T3n system.

### 10. Integrate pVRAM-T3n computational memory

Use the supplied `Equalibra_pVRAM_T3n_Overlay.zip`.

Implement optional memory adapters for:

- HRMIT recurrent states.
- Atlantean field states.
- Spiking neural states.
- HRM geometric structures.
- Attention caches.
- Training checkpoints.

Support GPU VRAM, system RAM, NVMe storage and verified algorithmic reconstruction.

Preserve the original pVRAM v5.0 mathematical framework as a separate research specification.

Keep the T3n memory controller in advisory mode until it demonstrates measurable improvements over conventional eviction and offloading policies.

Do not allow memory offloading to silently detach required training gradients or change the semantics of recurrent state updates.

Record compression errors and verify reconstructed state integrity.

### 11. Integrate Triunity and MCAL

Connect HRMIT-FD to the existing cognitive orchestration and persistent memory architecture.

Preserve:

- Active Cognitive Register (ACR).
- Recursive Context Ledger (RCL).
- Persistent Knowledge Matrix (PKM).
- Predictive Context Index (PCI).
- Euler Governor.
- Parabolic Attention routing.

Expose a common generation interface through which Triunity can invoke either the conventional Transformer or HRMIT-FD.

Keep explicit persistent memory separate from learned model parameters and transient neural field states.

Implement authenticated, user-isolated memory retrieval and updates.

Do not claim that persistent memory automatically creates consciousness or human-level understanding.

### 12. Implement BlackBox accountability

Integrate BlackBox throughout training, evaluation and inference.

Record:

- Model architecture identifiers.
- Source-code revisions.
- Dataset provenance and hashes.
- Hyperparameter configurations.
- Random seeds.
- Training outcomes.
- Checkpoint hashes.
- Model selection.
- Field instability events.
- Memory-management operations.
- Experimental configuration changes.
- Policy decisions.

Use Sovereign Vault for protected persistent payloads.

Keep private information out of publicly readable telemetry.

Implement strict accountability mode and independent verification of signed records.

BlackBox must record observable system operations without claiming to prove the correctness of internal reasoning.

### 13. Establish a rigorous experimental comparison

Implement and evaluate the following model families:

| Model | Configuration |
|---|---|
| A | Conventional AZ-Transformer |
| B | Original HRMIT |
| C | HRMIT + attention |
| D | HRMIT + Atlantean fields |
| E | HRMIT + attention + Atlantean fields |
| F | HRMIT-FD + HRM geometry |
| G | Full experimental architecture + pVRAM-T3n |

Use identical tokenization, appropriately licensed datasets, independent held-out partitions and comparable experimental conditions.

Report actual parameter counts, training tokens, hardware, training time and computational budgets.

Where exact parameter matching is impractical, report both parameter-matched and compute-matched comparisons.

Use at least three independent seeds for experiments supporting substantive performance claims.

Retain negative results.

Measure:

- Training and validation loss.
- Bits per byte.
- Prompt sensitivity.
- Cross-prompt diversity.
- Prefix collapse rate.
- Repetition.
- Grammatical coherence.
- Semantic relevance.
- Long-context retention.
- Hidden-state separability.
- Gradient stability.
- Field stability.
- Inference throughput.
- Peak RAM and VRAM.
- Controller overhead.
- Energy consumption where measurable.

Reproduce the historical prompt-conditioning evaluation, but do not treat diversity alone as evidence of coherent language.

Use separate development and final test evaluations. Do not optimize directly against the final test set.

### 14. Train progressively

**Phase A — CPU smoke validation**

Train a small HRMIT-FD configuration and verify end-to-end differentiability, checkpointing, inference and field stability.

**Phase B — Baseline reproduction**

Reproduce the historical HRMIT experiments where original datasets, weights and configurations are available.

**Phase C — Language training**

Train parameter-matched HRMIT and HRMIT-FD variants on real language data.

**Phase D — Mechanism evaluation**

Individually evaluate attention, Atlantean fields, spiking dynamics, HRM geometry and pVRAM.

**Phase E — Scaling**

Prepare GPU/TPU configurations only after CPU correctness and preliminary experimental viability are established.

Do not assume scaling alone will resolve language incoherence or recurrent-state collapse.

No expensive computational jobs without explicit operator authorization.

### 15. Integrate native inference and Quadra-Seer

Extend the existing model registry to support:

- `az-transformer`
- `hrmit-v1`
- `hrmit-attention`
- `hrmit-fd`
- `hrmit-fd-hrm`

Use the existing native inference API and frontend service contracts.

Implement model loading, streaming generation, cancellation, session isolation, context limits and checkpoint verification.

Integrate real Atlantean field telemetry into the existing Quadra-Seer components.

Display:

- Neural excitability.
- Resource distribution.
- Spike activity.
- Field stability.
- Cognitive state metrics.
- Hierarchical state metrics.
- HRM geometry where implemented.
- Computational memory consumption.
- BlackBox verification status.

Mark untrained models unavailable or explicitly experimental.

Do not display fabricated field activity, synthetic performance metrics or external-model responses as native HRMIT-FD output.

### 16. Support sovereign deployment

Maintain two deployment profiles:

**Research profile:** GitLab, Kubernetes, configurable CPU/GPU/TPU workloads and reproducible experimental configurations.

**Personal intelligence profile:** S-Vault, Linux, Docker Compose, local inference, encrypted storage and offline operation.

Keep external APIs optional.

Do not introduce mandatory dependencies on Gemini, OpenAI, VoidForge or other external intelligence providers.

FieldKit remains deferred.

### 17. Implement automated tests

The test suite must cover:

- Original HRMIT recurrence parity.
- Zero-coupling equivalence.
- Deterministic initialization.
- Attention masking.
- Field solver convergence.
- Stable high-frequency damping.
- Resource positivity.
- Finite gradients through field dynamics.
- Spiking reset and refractory behavior.
- Long-sequence numerical stability.
- Checkpoint save/load equivalence.
- Reconstructed memory-state integrity.
- Session and user isolation.
- Model registry behavior.
- Native inference.
- BlackBox verification.
- Clean-checkout reproducibility.

Configure GitLab CI/CD to run the CPU test suite automatically.

GPU and TPU tests must be explicitly identified as hardware-dependent.

### 18. Mandatory deliverables

Produce:

1. Complete executable HRMIT-FD source code.
2. Revised Atlantean numerical engine.
3. Differentiable spiking neural implementation.
4. Attention-enabled HRMIT.
5. HRM computational adapter.
6. Optional T3n and pVRAM integrations.
7. Training and evaluation pipelines.
8. Native inference integration.
9. Quadra-Seer telemetry integration.
10. Automated tests and CI/CD.
11. Reproducible benchmark scripts.
12. Actual experimental results.
13. Architecture and mathematical documentation.
14. Updated source provenance and decision records.
15. Complete versioned engineering handoff.

### 19. Acceptance contract

Distinguish three levels of completion:

**Engineering completion:** All required runtime components are implemented, documented and tested.

**Scientific validation:** Controlled experiments demonstrate whether the experimental mechanisms provide measurable improvements.

**Product readiness:** Security, coherence, reliability, deployment and operational requirements are independently satisfied.

Engineering completion does not imply scientific validation or product readiness.

If a mechanism fails to improve performance, preserve its implementation and experimental results, but keep it disabled by default.

Do not claim AGI, consciousness, physical quantum computation, indefinite memory retention or extraordinary efficiency without appropriate evidence.

The objective is a functioning, independently trainable, scientifically testable field-modulated intelligence architecture.

Proceed with implementation, not another planning-only response. Execute all feasible CPU tests and bounded experiments. Report actual results, failures, limitations and remaining dependencies.

**Build HRMIT-FD. Preserve the original mathematics. Let reproducible evidence determine which mechanisms earn their place in Equalibra.**