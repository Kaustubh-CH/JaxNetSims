"""Jaxley network of Hodgkin-Huxley point neurons.

Why HH and not ``AdEx``/``Fire``: Jaxley's integrate-and-fire channels reset the voltage
with ``jax.lax.select``, and their own source warns that "the gradient will be zero after
every spike". HH spikes come out of continuous dynamics, so gradients flow through them
without a surrogate. That is the property the whole pipeline rests on.

Cell types (Pospischil et al. channel set, which ships with Jaxley):

* excitatory, regular-spiking: ``Leak``, ``Na``, ``K``, ``Km``.
  ``Km`` is a slow non-inactivating potassium current -- spike-frequency adaptation. It is
  what terminates a network burst.
* inhibitory, fast-spiking: ``Leak``, ``Na``, ``K``. No adaptation.

Connectivity is distance-dependent, drawn once from a fixed seed and **not trained**.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import jaxley as jx
from jaxley.channels import Km, Leak
from jaxley.connect import connect

from jaxnetsims.channels import SafeK, SafeNa
from jaxnetsims.params import BINDINGS, Binding
from jaxnetsims.synapses import DepressingSynapse

SYNAPSE_TYPES = ("EE", "EI", "IE", "II")


@dataclass
class NetworkSpec:
    """Static structure of the network (everything that is not trained)."""

    n_neurons: int
    exc_idx: np.ndarray
    inh_idx: np.ndarray
    positions: np.ndarray  # (n_neurons, 2) micrometres
    is_inhibitory: np.ndarray  # (n_neurons,) bool
    edges: dict[str, tuple[np.ndarray, np.ndarray]]

    @property
    def n_edges(self) -> int:
        return sum(pre.size for pre, _ in self.edges.values())


def sample_connectivity(
    n_neurons: int,
    positions: np.ndarray,
    is_inhibitory: np.ndarray,
    mean_in_degree: float,
    lambda_um: float,
    rng: np.random.Generator,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Distance-dependent random connectivity.

    ``p(d)`` falls off as ``exp(-d / lambda_um)`` and is then rescaled so the expected
    in-degree is ``mean_in_degree``. Normalising on degree rather than on a raw
    probability keeps the network's excitability comparable when ``n_neurons`` or
    ``lambda_um`` is changed -- otherwise halving the network would halve the synaptic
    drive per cell and silence it.
    """
    dx = positions[:, None, 0] - positions[None, :, 0]
    dy = positions[:, None, 1] - positions[None, :, 1]
    dist = np.sqrt(dx**2 + dy**2)
    prob = np.exp(-dist / lambda_um)
    np.fill_diagonal(prob, 0.0)  # no autapses
    prob *= mean_in_degree * n_neurons / prob.sum()
    adjacency = rng.random((n_neurons, n_neurons)) < np.minimum(prob, 1.0)

    pre_all, post_all = np.nonzero(adjacency)
    pre_inh = is_inhibitory[pre_all]
    post_inh = is_inhibitory[post_all]

    masks = {
        "EE": ~pre_inh & ~post_inh,
        "EI": ~pre_inh & post_inh,
        "IE": pre_inh & ~post_inh,
        "II": pre_inh & post_inh,
    }
    return {k: (pre_all[m], post_all[m]) for k, m in masks.items()}


def build_network(cfg, n_neurons: int | None = None, seed: int | None = None):
    """Construct the network and register the trainable parameter groups.

    Returns ``(net, spec)``. ``net.get_parameters()`` afterwards yields one shared scalar
    per entry of :data:`jaxnetsims.params.BINDINGS`, in that exact order --
    :func:`jaxnetsims.simulate.theta_to_jaxley_params` relies on it.
    """
    ncfg = cfg.network
    n_neurons = int(n_neurons if n_neurons is not None else ncfg.n_neurons)
    seed = int(seed if seed is not None else ncfg.seed)
    rng = np.random.default_rng(seed)

    n_inh = int(round(n_neurons * ncfg.frac_inhibitory))
    is_inhibitory = np.zeros(n_neurons, dtype=bool)
    is_inhibitory[rng.choice(n_neurons, size=n_inh, replace=False)] = True
    exc_idx = np.flatnonzero(~is_inhibitory)
    inh_idx = np.flatnonzero(is_inhibitory)

    # A MaxWell MaxTwo well spans roughly 2 x 4 mm; the exact footprint only matters
    # through the distance-dependent connection probability.
    positions = rng.uniform(0.0, 1.0, size=(n_neurons, 2)) * np.asarray(ncfg.extent_um)

    edges = sample_connectivity(
        n_neurons, positions, is_inhibitory, ncfg.mean_in_degree, ncfg.lambda_um, rng
    )
    spec = NetworkSpec(n_neurons, exc_idx, inh_idx, positions, is_inhibitory, edges)

    comp = jx.Compartment()
    branch = jx.Branch(comp, ncomp=1)
    cell = jx.Cell(branch, parents=[-1])
    net = jx.Network([cell for _ in range(n_neurons)])
    net.set("radius", ncfg.radius_um)
    net.set("length", ncfg.length_um)

    # SafeNa/SafeK, not Jaxley's Na/K: their activation rates are singular at the voltage
    # every spike passes through. See jaxnetsims.channels.
    net.insert(Leak())
    net.insert(SafeNa())
    net.insert(SafeK())
    net.cell(exc_idx.tolist()).insert(Km())

    # One compartment per cell, so the global node index equals the cell index and
    # `select(nodes=...)` accepts the repeated pre/post index arrays directly. `connect`
    # pairs the two views element-wise, which keeps this to one call per synapse type
    # instead of one per edge.
    for syn_type in SYNAPSE_TYPES:
        pre, post = edges[syn_type]
        if pre.size == 0:
            raise ValueError(
                f"no {syn_type} connections were sampled; increase network.p_max or "
                f"network.n_neurons (n={n_neurons})"
            )
        connect(
            net.select(nodes=pre),
            net.select(nodes=post),
            DepressingSynapse().change_name(syn_type),
        )

    _register_trainables(net, spec)

    # A dummy stimulus registers one current-injection site per cell; the actual drive is
    # generated inside the scan (see `simulate.py`), because materialising an OU trace of
    # shape (n_neurons, 600 000) would cost more memory than the whole simulation.
    net.cell("all").branch(0).comp(0).stimulate(np.zeros(1), verbose=False)
    net.cell("all").branch(0).comp(0).record("v", verbose=False)
    return net, spec


def _view_for(net, spec: NetworkSpec, binding: Binding):
    kind, which = binding.target.split(":")
    if kind == "cells":
        idx = spec.exc_idx if which == "exc" else spec.inh_idx
        return net.cell(idx.tolist())
    edge_idx = net.edges.index[net.edges["type"] == which].to_numpy()
    return net.select(edges=edge_idx)


def _register_trainables(net, spec: NetworkSpec) -> None:
    """Register one *shared* trainable scalar per binding.

    Jaxley decides how many parameters ``make_trainable`` creates by grouping the view's
    rows on the ``controlled_by_param`` column; ``select()``/``cell()`` set it per row,
    which would give one parameter per edge or per cell. Re-setting it to a constant
    collapses the group to a single shared scalar.
    """
    from jaxnetsims.params import PARAM_INDEX, PARAM_SPECS

    for binding in BINDINGS:
        view = _view_for(net, spec, binding)
        view._set_controlled_by_param("")
        init = PARAM_SPECS[PARAM_INDEX[binding.param]].init
        view.make_trainable(binding.key, init_val=init, verbose=False)

    params = net.get_parameters()
    if len(params) != len(BINDINGS):
        raise RuntimeError(
            f"expected {len(BINDINGS)} trainable groups, Jaxley created {len(params)}"
        )
    for param, binding in zip(params, BINDINGS):
        key, value = next(iter(param.items()))
        if key != binding.key or value.shape != (1,):
            raise RuntimeError(
                f"parameter order/shape mismatch: expected shared '{binding.key}', "
                f"got '{key}' with shape {value.shape}"
            )
