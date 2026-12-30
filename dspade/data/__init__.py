"""Dataset loaders and synthetic stream generators for DSpade."""

from dspade.data.elliptic import load_elliptic
from dspade.data.paysim import DEFAULT_TYPES, load_paysim
from dspade.data.stream import EdgeStream
from dspade.data.upi import make_upi

__all__ = [
    "DEFAULT_TYPES",
    "EdgeStream",
    "load_elliptic",
    "load_paysim",
    "make_upi",
]
