"""Model registry. Each entry is (class, preset parameters)."""
from .base import DRPModel
from .deepcdr import DeepCDR
from .graphdrp import GraphDRP
from .moli import MOLI
from .naive import NaiveCellMean, NaiveDrugMean, NaiveMeanEffects
from .tcnns import TCNNS
from .trees import LGBMModel, RFModel, XGBModel
from .uno import UNO

REGISTRY = {
    # naive baselines (Bernett et al., 2026)
    "naive_drug_mean": (NaiveDrugMean, {}),
    "naive_cell_mean": (NaiveCellMean, {}),
    "naive_mean_effects": (NaiveMeanEffects, {}),
    # tree ensembles
    "lgbm": (LGBMModel, {}),
    "xgboost": (XGBModel, {}),
    "rf": (RFModel, {}),
    # deep models from the literature
    "uno": (UNO, {}),
    "moli": (MOLI, {"fusion": "concat", "modality_dropout": 0.0}),
    "deepcdr": (DeepCDR, {}),
    "graphdrp": (GraphDRP, {}),
    "tcnns": (TCNNS, {}),
    # thesis backbone: late fusion + mask-aware attention + modality dropout (Ch. 3.6)
    "late_fusion_att": (MOLI, {"fusion": "attention", "modality_dropout": 0.2}),
}


def make_model(name: str, **overrides) -> DRPModel:
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(REGISTRY)}")
    cls, preset = REGISTRY[name]
    m = cls(**{**preset, **overrides})
    m.name = name
    return m
