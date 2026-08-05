# JaxNetSims

A differentiable network simulation in [Jaxley](https://jaxley.readthedocs.io), fitted by
gradient descent so that its activity matches a MaxWell HD-MEA recording -- not spike for
spike, but in the statistics that describe the culture: firing rate, network bursts and
super-bursts.

Target: `/home/ktub/CDKL5.h5`, well 0.

## The recording

MaxWell MaxTwo, 6 wells x 1020 routed electrodes, 10 kHz, 300 s, with threshold-crossing
spikes already detected by the acquisition software (unsorted).

| well | MFR/electrode | network bursts/min | burst duration | IBI | IBI CV | super-bursts |
|---|---|---|---|---|---|---|
| **0** | **2.74 Hz** | **27.2** | **28.5 ms** | **2.20 s** | **0.76** | **1.8/min** |
| 1 | 3.30 | 34.6 | 29 ms | 1.72 | 0.52 | |
| 2 | 3.42 | 16.6 | 34 ms | 3.50 | 0.77 | |
| 3 | 2.02 | 16.2 | 42 ms | 3.68 | 0.66 | |
| 4 | 2.61 | 33.2 | 31 ms | 1.80 | 0.64 | |
| 5 | 5.99 | 7.8 | 23 ms | 7.41 | 0.97 | |

The 1020 routed electrodes sit on a **70 um grid**, not in a dense block, so a spike is
rarely picked up twice: the electrode -> unit consolidation merges only about a tenth of
them (1020 -> 908). Electrode count is therefore a fair proxy for unit count here, which is
why a 500-neuron model is a reasonable stand-in.

## Design decisions worth knowing about

**Hodgkin-Huxley, not integrate-and-fire.** Jaxley ships `AdEx` and `Fire` channels, but
both reset the voltage with `jax.lax.select`, and their own source warns that "the gradient
will be zero after every spike". HH spikes emerge from continuous dynamics, so gradients
flow through them with no surrogate needed. `tests/test_gradients.py` holds this to
account: all 25 parameters receive a non-zero, finite gradient, and autodiff agrees with
central differences to 2%.

**One feature implementation, two callers.** `features_jax.py` consumes a matrix of spike
counts per bin -- integer counts from the recording, smooth expected counts from the
simulator -- so the two sides cannot drift apart. `features.py` is an independent
non-differentiable implementation used to validate it and to report the classical numbers.

**Smooth surrogates for discrete statistics.**

| statistic | surrogate |
|---|---|
| spike | upward crossing of `sigmoid((v - v_th)/beta)`, so each AP counts ~1 regardless of width |
| burst mask | `sigmoid((r(t) - theta)/beta)` |
| burst count | `sum_t relu(m_t - m_{t-1})` |
| "unit fired in this bin" | `1 - exp(-S)` |

**Thresholds are fixed from the recording.** If the burst threshold were recomputed per
simulation, the model could satisfy every burst feature just by rescaling its overall
activity.

**Super-bursts need a mechanism on their own timescale.** `Km` (spike-frequency adaptation)
terminates individual network bursts; it does nothing over 10 s. The clustering of bursts
comes from Tsodyks-Markram synaptic depression with `tau_rec` in the seconds range
(`synapses.py`), which depletes over a run of bursts and then slowly recovers.

**The network is chaotic, and that shapes the loss and the optimiser.** A central
difference on `gS_EE` at step 0.1 comes out six orders of magnitude too large and with the
*wrong sign*; it only converges onto the autodiff value below step ~1e-3. The gradient is
correct -- the objective is just violently nonlinear. Two consequences: the loss is built
from time-averaged features (autocorrelation, band power, duty cycles) rather than anything
instantaneous, and Stage B averages the gradient over several noise realisations per step
(`train.stage_b.grad_seeds`), because the single-realisation gradient norm was measured
swinging between 6e-2 and 1.6e3 across consecutive seeds at fixed parameters.

**Jaxley's Na and K channels are numerically unsafe here, so this repo replaces them.**
Their activation rates are built from `efun(x) = x / (exp(x) - 1)`, a removable singularity
that Jaxley evaluates literally: it returns `nan` at `x = 0`, and in float32 `exp(x) - 1`
underflows to zero for `|x| < ~6e-8`, so a whole neighbourhood returns `±inf` or `nan`. The
argument crosses zero at about -45 mV -- on the upstroke of *every spike*. At this scale a
run draws hundreds of millions of voltage samples, so it lands in that window: the loss came
back `nan` for some noise seeds and finite for others. `jaxnetsims/channels.py` supplies
`SafeNa`/`SafeK`, which use the Taylor expansion near zero and `expm1` elsewhere; they keep
the `Na_*`/`K_*` parameter names and are otherwise identical. `tests/test_channels.py` pins
both the upstream misbehaviour and the fix.

**Memory.** `jx.integrate` would record 500 x 640 000 voltages. Instead the loop is written
on `build_init_and_step_fn` as a two-level scan -- inner scan over one bin's timesteps
wrapped in `jax.checkpoint`, outer scan over bins -- emitting only the binned soft-spike
matrix. ~3 MB out instead of ~1.2 GB.

## Layout

```
configs/well0.yaml              every knob: scale, timing, features, loss weights, schedule
src/jaxnetsims/
  maxwell_io.py                 HDF5 reader, binning, electrode -> unit consolidation
  features.py                   classical burst statistics (validation + reporting)
  features_jax.py               the differentiable feature vector (61 features)
  synapses.py                   DepressingSynapse (Tsodyks-Markram short-term depression)
  model.py                      HH E/I network, distance-dependent connectivity
  params.py                     25 trainable scalars, bounds, sigmoid reparameterisation
  simulate.py                   checkpointed two-level scan
  loss.py                       weighted, sigma-normalised feature loss
  train.py                      Stage A Sobol sweep, Stage B Adam (resumable)
  plotting.py                   rasters, population rate, feature match, loss curve
scripts/01_extract_target.py    recording -> target feature vector + sigmas
scripts/02_benchmark.py         cost per gradient step, projected wall-clock
scripts/03_train.py             Stage A then Stage B
scripts/04_report.py            figures and tables
tests/                          features, gradients, synthetic recovery
```

## Running it

```bash
source jaxnet/bin/activate
pip install -r requirements.txt && pip install -e .

python scripts/01_extract_target.py --config configs/well0.yaml   # ~4 min
python scripts/02_benchmark.py      --config configs/well0.yaml   # check the projection
python scripts/03_train.py          --config configs/well0.yaml   # Stage A, then Stage B
python scripts/04_report.py         --config configs/well0.yaml
```

`03_train.py` checkpoints after every Adam step; re-running the same command resumes.
`--stage a` / `--stage b` run one stage alone.

Verify before committing to a long run:

```bash
pytest -q -m "not slow"      # features, gradients          (~2 min)
pytest -q -m slow            # synthetic parameter recovery (~20 min)
```

The recovery test is the one that matters: it builds a target from known parameters,
perturbs them, and requires the optimiser to close most of the gap. If that fails, a fit
against the recording would only produce a confidently wrong answer.

## Cost

Measured on this machine (22 CPU cores, **no GPU**), 1 s simulated, dt = 0.05 ms:

| N | edges | forward | gradient | us/timestep |
|---|---|---|---|---|
| 50 | 1 068 | 5.9 s | 16.7 s | 278 |
| 100 | 2 808 | 17.6 s | 37.0 s | 617 |
| 200 | 5 917 | 17.7 s | 51.6 s | 861 |

Extrapolated to the configured scale (N = 500, 30 s + 2 s burn-in, 640 000 timesteps):
**~21 min per gradient step**, so ~71 h for the 200 Adam steps in the config, plus ~33 min
for Stage A. Per-step cost grows sub-linearly in N, so the linear extrapolation is
pessimistic -- but this is a multi-day run either way.

Levers, in order of value for money:

1. **A GPU.** This workload is exactly what Jaxley is built for; expect one to two orders
   of magnitude. Nothing in the code is CPU-specific -- install a CUDA `jaxlib`.
2. **`sim.dt_ms: 0.1`** halves the cost. Jaxley's default `bwd_euler` solver is implicit
   and unconditionally stable, and an HH spike is 1-2 ms wide, so this still resolves the
   waveform. Worth confirming against a dt = 0.05 run before trusting a fit.
3. **`sim.t_ms` and `network.n_neurons`.** `mean_in_degree` normalisation keeps the network
   at comparable excitability when N changes, so shrinking N does not silence it.

## Known limits

* 30 s holds roughly 13 network bursts and about one super-burst cycle. The super-burst
  features are correspondingly weakly constrained; the autocorrelation and the 0.02-0.1 Hz
  band power carry most of that signal. If they prove too weak, score super-bursts on a
  longer forward-only rollout and keep them as a diagnostic rather than a loss term.
* Connectivity is fixed, not trained. Making the graph itself a parameter is a much harder
  problem and is out of scope.
* `jaxley` 0.13.0 calls `jnp.clip(x, a_max=...)`, removed in JAX 0.6, so JAX is pinned below
  that in `requirements.txt`. Upstream jaxley has already switched to `jnp.minimum`; the pin
  can be dropped once that reaches a release.
