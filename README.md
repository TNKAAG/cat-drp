# cat-drp

Code for the undergraduate thesis *Concordance-Aware Transfer Learning for Multi-Omics Cancer Drug
Response Prediction Across Pharmacogenomic Datasets* (Ashesi University, CS410/411).

This first stage contains the data pipeline for the IMPROVE Cross-Study Analysis (CSA) benchmark
and re-implementations of the drug response prediction (DRP) models used as baselines in the
literature. Concordance-aware transfer (CAT) builds on top of these pieces.

## What is here

| Area | Module | Notes |
|:---|:---|:---|
| CSA readers | `catdrp.data.csa` | Handles both header layouts (v1 multi-row, v2 single-row); split files as 0-based row indices of `response.tsv` |
| Features | `catdrp.data.features` | L1000 expression, binary mutation, copy number, optional methylation; every statistic fitted on training cell lines only; missing modalities become zeros plus a mask |
| Splits | `catdrp.data.splits` | Official CSA splits, cell-blind k-fold (optionally tissue-stratified), nested label budgets, leakage checks |
| Drug representations | `catdrp.data.drug_repr` | ECFP4 (from the benchmark), RDKit molecular graphs (78 atom features), SMILES tokens |
| Models | `catdrp.models` | See table below; one interface, all accept `sample_weight` |
| Metrics | `catdrp.eval.metrics` | Mean per-drug Spearman (primary), per-drug Pearson and RMSE, pooled RMSE, R², Pearson, Spearman |
| Runner | `catdrp.experiments.run` | Within-study test plus zero-shot cross-study evaluation, stratified by new cells and new drugs |
| Audit | `scripts/audit_csa.py` | Study counts, omics coverage, GDSCv2 vs CTRPv2 overlap and agreement, split type |

### Models

| Name | Reference | Inputs (defaults) | Departures from the original |
|:---|:---|:---|:---|
| `naive_drug_mean` | Bernett et al., 2026 (DrEval) | drug ID | none (thesis baseline B1) |
| `naive_mean_effects` | Bernett et al., 2026 | drug and cell IDs | none |
| `naive_cell_mean` | | cell ID | |
| `lgbm` | Ke et al., 2017; CSA LGBM (Partin et al., 2026) | L1000 expression + ECFP4 | ECFP4 instead of Mordred descriptors by default |
| `xgboost` | Chen and Guestrin, 2016 | L1000 expression + ECFP4 | thesis baseline B2 |
| `rf` | Breiman, 2001 | L1000 expression + ECFP4 | training rows capped at 150k for memory |
| `uno` | Xia et al., 2018; IMPROVE UNO | expression + ECFP4 | ECFP4 instead of Mordred/fingerprint pair |
| `moli` | Sharifi-Noghabi et al., 2019 | expression, mutation, CNV + ECFP4 | pan-drug regression with a drug encoder instead of per-drug classification with triplet loss |
| `late_fusion_att` | thesis backbone (Ch. 3.6) | expression, mutation, CNV + ECFP4 | MOLI-style encoders, mask-aware attention fusion, modality dropout |
| `deepcdr` | Liu et al., 2020 | molecular graph + expression, mutation | dense mutation branch (CSA mutations are gene-level, not 34,673 loci); add `meth` to match the original |
| `graphdrp` | Nguyen et al., 2022 (GIN variant) | molecular graph + mutation, CNV vector | gene-level vector instead of 735 binary features |
| `tcnns` | Liu et al., 2019 | SMILES one-hot + mutation, CNV vector | tokens keep bracket atoms and two-letter elements whole |

Graph layers are written in plain PyTorch (padded dense adjacency), so torch-geometric is not needed.

## Setup

```bash
git clone https://github.com/TNKAAG/cat-drp.git && cd cat-drp
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
# RTX 50-series (Blackwell) GPUs need a PyTorch build with CUDA 12.8 or newer:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest -q                                                  # runs on synthetic data, about 10 s
```

## Data

Download `csa_data.zip` from Zenodo ([10.5281/zenodo.15258883](https://doi.org/10.5281/zenodo.15258883))
and unzip it so the layout is:

```
data/csa_data/x_data/  y_data/  splits/
```

The first load parses the omics TSVs and caches them as parquet in `cache/`. Then run the audit:

```bash
python scripts/audit_csa.py --csa_dir data/csa_data --out results/audit
```

Read `results/audit/audit.md` before trusting anything downstream. It reports whether the parser
found gene symbols, the counts after requiring complete core omics (Table 3.1 in Chapter 3), the
GDSCv2 and CTRPv2 overlap, and whether the official splits are pair-level or cell-blind.

## Running experiments

```bash
# quick smoke run on the real data (5,000 pairs per set, two cheap models)
python -m catdrp.experiments.run --config configs/csa_within_cross.yaml \
    --models naive_mean_effects lgbm --set experiment.debug_max_pairs=5000

# one source, all models, CSA splits 0-4
python -m catdrp.experiments.run --config configs/csa_within_cross.yaml

# thesis protocol: cell-blind 5-fold CV
python -m catdrp.experiments.run --config configs/cell_blind.yaml --set experiment.source=CTRPv2

# everything, both directions
bash scripts/run_baselines.sh
```

Thesis 1 preliminary results (audit, GDSCv2-CTRPv2 concordance panel, full strata on the cell-blind run,
reverse direction, label-budget curve) in one fail-soft run; writes `results/thesis1_batch/batch_output.txt`:

```bash
pip install matplotlib   # for the figures
python scripts/thesis1_batch.py
```

Any config key can be overridden with `--set key.subkey=value`. Each run writes to
`results/<experiment.name>/`:

- `results.csv`: one row per model, split, evaluation set and stratum (`all`, `new_cells`,
  `new_drugs`, `new_cells_and_drugs`, `seen_cells_and_drugs`)
- `summary.csv`: mean and standard deviation over splits
- `per_drug.csv`: per-drug Spearman, Pearson, RMSE and response spread
- `predictions/*.parquet`: every prediction, for later statistics and SHAP
- `history_*.csv`: training curves for neural models
- `config_used.yaml`: the exact configuration

## Leakage controls

- Feature selection, scaling and imputation use training cell lines only; `check_fit_cells`
  enforces this on every split, and `check_cell_blind` also checks validation and test cells in
  the cell-blind scheme.
- The official CSA splits are expected to be pair-level, so their test cell lines also occur in
  training. Use them for comparability with Partin et al. (2026); use `cell_blind` for thesis
  results.
- Cross-study results are stratified by whether the cell line and the drug were seen in training,
  because overlap between screens inflates zero-shot scores.

## Compute notes (RTX 5050, 8 GB)

Feature arrays sit on the GPU and batches are index pairs, so memory scales with the number of
cell lines, not pairs. Tree models build a dense matrix (about 1.4 GB for CTRPv2 with expression and
ECFP4); use `model_params.<model>.max_train_rows` to cap it. Set `train.max_epochs` lower for
exploratory runs.

## Next steps

Transfer baselines (B4 to B7 in Chapter 3), the agreement measure panel, and the CAT strategies
will be added as `catdrp.agreement` and `catdrp.training`, reusing these models through the
`sample_weight` argument.

## References

- Bernett, J. et al. (2026). Critical evaluation of drug response prediction models with DrEval. *Nature Communications*.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5-32.
- Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
- Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Liu, P. et al. (2019). Improving prediction of phenotypic drug response on cancer cell lines using deep convolutional network (tCNNS). *BMC Cancer*, 19, 710.
- Liu, Q. et al. (2020). DeepCDR: a hybrid graph convolutional network for predicting cancer drug response. *Bioinformatics*, 36, i911-i918.
- Nguyen, T. et al. (2022). Graph convolutional networks for drug response prediction (GraphDRP). *IEEE/ACM TCBB*, 19, 146-154.
- Partin, A. et al. (2025). Cross-Study Benchmark Dataset for Monotherapy Drug Response Prediction. Zenodo, 10.5281/zenodo.15258883.
- Partin, A. et al. (2026). Benchmarking community drug response prediction models: datasets, models, tools, and metrics for cross-dataset generalization analysis. *Briefings in Bioinformatics*, 27(1), bbaf667.
- Sharifi-Noghabi, H. et al. (2019). MOLI: multi-omics late integration with deep neural networks for drug response prediction. *Bioinformatics*, 35, i501-i509.
- Xia, F. et al. (2018). Predicting tumor cell line response to drug pairs with deep learning (UNO). *BMC Bioinformatics*, 19, 486.

The L1000 gene list in `src/catdrp/data/resources/` is taken from IMPROVE's `improvelib` (MIT licence).
