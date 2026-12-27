"""Ghost Loom modular quantum-simulation architecture examples.

Covers both Ghost Loom paradigms in thereminq-examples:
1. Original Replica Ghost Loom (derived from devices/announced/nighthawk-r3/):
   exact partner-qubit replicas ("ghost bands") across sparse multi-chip
   superconducting lattices with QrackAceBackend (ACE) intra-chiplet patching.
2. Gauge-Fixed Mean-Field Ghost Loom (derived from algorithms/lr-qaoa-fc/):
   single-spin Z2 gauge fixing + weight-aware Spectral/Kernighan-Lin
   clustering + longitudinal mean-field seams on dense fully connected (K_N)
   weighted Max-Cut LR-QAOA, optionally hybridized with QrackBridge.

This package strictly avoids importing pyqrack at module import time so that
OpenCL/CPU environment variables can be configured before native library load.
"""

__all__ = [
    "common",
    "examples",
]
