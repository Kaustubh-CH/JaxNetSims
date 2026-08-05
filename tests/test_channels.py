"""The safe channels must agree with Jaxley's away from the singularity and be finite at it.

Jaxley's ``efun(x) = x / (exp(x) - 1)`` returns ``nan`` at ``x = 0`` and, in float32,
``+-inf`` for a small neighbourhood around it, because ``exp(x) - 1`` underflows. The
argument passes through zero at about -45 mV -- on the upstroke of every spike -- so this
is a live failure mode, not a corner case. It is what made the loss ``nan`` on some noise
seeds and finite on others.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxley.channels import K, Na
from jaxley.channels.pospischil import efun

from jaxnetsims.channels import SafeK, SafeNa, safe_efun


def test_jaxley_efun_is_singular_at_zero():
    """Documents the upstream behaviour this module exists to work around."""
    assert not np.isfinite(float(efun(jnp.float32(0.0))))
    assert not np.isfinite(float(jax.grad(efun)(jnp.float32(0.0))))
    # The float32 damage extends past the exact point: expm1's argument underflows.
    assert not np.isfinite(float(efun(jnp.float32(-1e-8))))


def test_safe_efun_is_finite_everywhere():
    x = jnp.asarray(
        [-50.0, -1.0, -1e-2, -1e-4, -1e-9, 0.0, 1e-9, 1e-4, 1e-2, 1.0, 50.0],
        dtype=jnp.float32,
    )
    values = np.asarray(safe_efun(x))
    assert np.isfinite(values).all()
    assert float(safe_efun(jnp.float32(0.0))) == pytest.approx(1.0, rel=1e-6)

    grads = np.asarray(jax.vmap(jax.grad(safe_efun))(x))
    assert np.isfinite(grads).all()


def test_safe_efun_matches_jaxley_away_from_zero():
    x = jnp.asarray([-40.0, -5.0, -0.5, 0.5, 5.0, 15.0], dtype=jnp.float32)
    np.testing.assert_allclose(
        np.asarray(safe_efun(x)), np.asarray(efun(x)), rtol=1e-4
    )


@pytest.mark.parametrize(
    "safe_cls,base_cls,gate,args",
    [
        (SafeNa, Na, "m_gate", (-58.0,)),
        (SafeK, K, "n_gate", (-58.0,)),
    ],
)
def test_safe_gates_match_and_stay_finite(safe_cls, base_cls, gate, args):
    vt = args[0]
    # A voltage sweep that deliberately steps exactly onto the singular points.
    v = jnp.asarray(
        np.concatenate(
            [
                np.linspace(-90.0, 40.0, 400),
                [vt + 13.0, vt + 15.0, vt + 40.0, vt + 10.0],  # the zeros of each efun
            ]
        ),
        dtype=jnp.float32,
    )

    safe_alpha, safe_beta = getattr(safe_cls, gate)(v, vt)
    assert np.isfinite(np.asarray(safe_alpha)).all()
    assert np.isfinite(np.asarray(safe_beta)).all()

    base_alpha, base_beta = getattr(base_cls, gate)(v, vt)
    finite = np.isfinite(np.asarray(base_alpha)) & np.isfinite(np.asarray(base_beta))
    assert not finite.all(), "expected the unpatched channel to blow up on this sweep"
    np.testing.assert_allclose(
        np.asarray(safe_alpha)[finite], np.asarray(base_alpha)[finite], rtol=1e-3
    )
    np.testing.assert_allclose(
        np.asarray(safe_beta)[finite], np.asarray(base_beta)[finite], rtol=1e-3
    )


def test_safe_channels_keep_jaxley_parameter_names():
    """The keys must stay ``Na_gNa`` / ``K_gK`` so params.BINDINGS keeps working."""
    assert set(SafeNa().channel_params) == set(Na().channel_params)
    assert set(SafeK().channel_params) == set(K().channel_params)
    assert set(SafeNa().channel_states) == set(Na().channel_states)
