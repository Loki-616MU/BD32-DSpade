"""Single-machine Spade: exact peeling and incremental maintenance (objective 1)."""
from dspade.core.fast import IncPeeler, static_peel_fast
from dspade.core.reference import PeelResult, RefIncPeeler, best_suffix, is_valid_peeling, static_peel

__all__ = ["IncPeeler", "static_peel_fast", "PeelResult", "RefIncPeeler", "best_suffix", "is_valid_peeling",
           "static_peel"]
