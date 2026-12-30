"""DSpade: partition-aware incremental dense-subgraph maintenance.

The single-machine core (``dspade.core``) reproduces Spade's incremental peeling. The
distributed layer (``dspade.dist``) keeps one peeling sequence per partition and answers
with a certified ratio; ``dspade.spark`` runs the same code on Apache Spark.
"""
from .core.fast import IncPeeler, static_peel_fast
from .data.stream import EdgeStream
from .data.upi import make_upi
from .dist.driver import BatchResult, DSpade
from .eval.weights import edge_weights

__version__ = "0.1.0"
__all__ = ["BatchResult", "DSpade", "EdgeStream", "IncPeeler", "edge_weights", "make_upi", "static_peel_fast", "__version__"]
