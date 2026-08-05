"""Numerically safe versions of Jaxley's sodium and potassium channels.

Jaxley's Pospischil channels build their activation rates from::

    efun(x) = x / (exp(x) - 1)

which is a removable singularity at ``x = 0`` -- the limit is 1 -- but is evaluated
literally, so it returns ``nan`` there. In float32 the damage is wider than a single point:
``exp(x) - 1`` underflows to exactly zero for ``|x| < ~6e-8``, so the whole neighbourhood
yields ``+-inf`` or ``nan``, and the derivative is ``nan`` as well.

That neighbourhood is not somewhere the model can avoid. In ``Na.m_gate`` the argument is
``-0.25 * (v - vt - 13)``, which is zero at ``v = vt + 13``, i.e. about -45 mV with Jaxley's
default ``vt`` -- a voltage every neuron crosses on the upstroke of every spike. With 500
neurons and 640 000 timesteps a run draws hundreds of millions of samples, so landing in
the bad window stops being a curiosity and becomes something that happens. It showed up
here as a loss that was ``nan`` for some noise seeds and finite for others; a multi-day fit
would have died partway through.

:func:`safe_efun` switches to the Taylor expansion near zero and uses ``expm1`` elsewhere,
so both the value and the gradient stay finite and accurate everywhere.

Everything else about the channels -- parameters, states, defaults -- is inherited
unchanged, so these are drop-in replacements.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxley.channels.pospischil import K, Na
from jaxley.solver_gate import save_exp

__all__ = ["SafeNa", "SafeK", "safe_efun"]

#: Below this |x| the Taylor expansion is both more accurate than the direct form and
#: safely clear of the float32 underflow window of `expm1`.
_TAYLOR_CUTOFF = 1e-3


def safe_efun(x):
    """``x / (exp(x) - 1)``, finite and differentiable at ``x = 0`` (where it is 1).

    Near zero the direct form is ``0/0``; the Taylor series ``1 - x/2 + x^2/12`` is used
    instead. Away from zero ``expm1`` gives the accurate ``exp(x) - 1``.

    The ``where`` guards the *input* as well as the output: feeding ``x = 0`` into the
    direct branch would produce a ``nan`` that ``jnp.where`` propagates through the
    backward pass even when that branch is not selected.
    """
    is_small = jnp.abs(x) < _TAYLOR_CUTOFF
    x_safe = jnp.where(is_small, _TAYLOR_CUTOFF, x)
    direct = x_safe / jnp.expm1(x_safe)
    taylor = 1.0 - x / 2.0 + x * x / 12.0
    return jnp.where(is_small, taylor, direct)


class SafeNa(Na):
    """:class:`jaxley.channels.Na` with a non-singular activation rate.

    Keeps the name ``Na`` so the parameter keys stay ``Na_gNa`` etc. -- these channels are
    meant to be indistinguishable from the originals apart from the arithmetic.
    """

    def __init__(self, name: str | None = None):
        super().__init__(name or "Na")

    @staticmethod
    def m_gate(v, vt):
        v_alpha = v - vt - 13.0
        alpha = 0.32 * safe_efun(-0.25 * v_alpha) / 0.25

        v_beta = v - vt - 40.0
        beta = 0.28 * safe_efun(0.2 * v_beta) / 0.2
        return alpha, beta


class SafeK(K):
    """:class:`jaxley.channels.K` with a non-singular activation rate.

    Named ``K`` for the same reason as :class:`SafeNa`.
    """

    def __init__(self, name: str | None = None):
        super().__init__(name or "K")

    @staticmethod
    def n_gate(v, vt):
        v_alpha = v - vt - 15.0
        alpha = 0.032 * safe_efun(-0.2 * v_alpha) / 0.2

        v_beta = v - vt - 10.0
        beta = 0.5 * save_exp(-v_beta / 40.0)
        return alpha, beta
