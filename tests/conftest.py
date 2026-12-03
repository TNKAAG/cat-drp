import pytest

from catdrp.data.synthetic import make_synthetic_csa


@pytest.fixture(scope="session")
def csa_dir(tmp_path_factory):
    return make_synthetic_csa(tmp_path_factory.mktemp("csa"), n_cells=60)


@pytest.fixture(scope="session")
def cfg(csa_dir, tmp_path_factory):
    return {
        "data": {"csa_dir": str(csa_dir), "metric": "auc", "required_modalities": ["ge", "mut", "cnv"]},
        "modalities": {
            "ge": {"file": "cancer_gene_expression.tsv", "genes": "l1000"},
            "mut": {"file": "cancer_mutation_count.tsv", "binarize": True, "min_freq": 0.01, "standardize": False},
            "cnv": {"file": "cancer_copy_number.tsv", "genes": "same_as:ge"},
            "meth": {"file": "cancer_DNA_methylation.tsv", "genes": "top_var:20"},
        },
        "drugs": {"ecfp": "drug_ecfp4_nbits512.tsv", "smiles": "drug_SMILES.tsv"},
        "experiment": {"name": "t", "source": "GDSCv2", "targets": ["CTRPv2"],
                       "split": {"scheme": "csa_official", "ids": [0]}},
        "train": {"device": "cpu", "max_epochs": 2, "patience": 2, "batch_size": 128},
        "model_params": {"lgbm": {"n_estimators": 20}, "xgboost": {"n_estimators": 20}, "rf": {"n_estimators": 10},
                         "uno": {"tower_dims": [32], "head_dims": [32]}},
        "output_dir": str(tmp_path_factory.mktemp("results")),
    }
