# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import jax


def _ensure_jax_flax_compat() -> None:
    """Restore jax.core.get_opaque_trace_state on JAX >= 0.11 with Flax <= 0.11.x."""
    try:
        _ = jax.core.get_opaque_trace_state
    except AttributeError:
        import jax.extend.core as _jext_core
        if hasattr(_jext_core, "get_opaque_trace_state"):
            setattr(jax.core, "get_opaque_trace_state", _jext_core.get_opaque_trace_state)


_ensure_jax_flax_compat()

from vggt_omega.jax.models import VGGTOmega
from vggt_omega.jax.load_weights import load_checkpoint

__all__ = ["VGGTOmega", "load_checkpoint"]
