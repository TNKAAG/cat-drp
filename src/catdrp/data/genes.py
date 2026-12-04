from functools import lru_cache
from pathlib import Path

_RES = Path(__file__).parent / "resources"


@lru_cache(maxsize=1)
def load_l1000() -> tuple[str, ...]:
    """L1000 landmark gene symbols (Subramanian et al., 2017), as listed in IMPROVE's
    improvelib.statics.LINCS_SYMBOL (MIT licence)."""
    return tuple(g.strip() for g in (_RES / "l1000_genes.txt").read_text().splitlines() if g.strip())
