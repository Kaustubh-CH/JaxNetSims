"""Test-suite configuration.

Double precision is enabled for the whole suite. Production runs in float32 -- the library
never touches this setting -- but the finite-difference check in ``test_gradients.py``
needs a step small enough that float32 round-off would swamp the difference.
"""

import jax

jax.config.update("jax_enable_x64", True)
