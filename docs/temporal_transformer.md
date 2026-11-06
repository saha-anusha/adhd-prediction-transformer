# Temporal transformer: hypotheses and method

## Research question

Can a participant's longitudinal BrainIAC MRI embeddings predict their E-SWAN ADHD score at the last observed visit better than a model using only that visit's scan? Does explicit age and time since baseline improve the sequence model?

## Hypotheses

**H1 (longitudinal information).** A temporal transformer using all available scans will achieve lower out-of-fold mean absolute error (MAE) than single-scan ridge regression using only the last scan. The embedding-difference ridge model provides a second longitudinal baseline. This tests whether a learned sequence representation adds value beyond simple scan features and change scores.

**H2 (temporal information).** Adding age at each scan and elapsed years since the first scan will lower out-of-fold MAE compared with the same transformer architecture without those time features. This isolates the contribution of explicit timing while retaining the MRI sequence and final-visit readout.

These are directional hypotheses. The models are compared on the same participants and the same participant-level folds. Lower MAE is better; R² and Pearson correlation are secondary descriptive measures. The current experiment predicts a score concurrent with the final scan. Predicting a later score without that scan is a distinct future-visit task.

## Data and model

The available cohort contains 63 participants with two labeled visits each (126 scans). Each preprocessed scan has a frozen 768-dimensional BrainIAC embedding. For each participant, embeddings are sorted by age. The model projects each embedding to 64 dimensions, optionally adds a learned projection of `[age / 20, years since baseline / 5]`, passes the sequence through one four-head transformer encoder layer, and regresses the last visit's E-SWAN score from the final token. The no-time ablation removes only the time projection.

The five saved folds for each of five random seeds split by participant. For each outer fold, the model holds out 20% of the remaining training participants for early stopping. Embedding normalization and score scaling are estimated only from the inner training participants. AdamW minimizes squared error on standardized scores; validation loss selects the checkpoint. Each participant receives one held-out prediction per seed. No scans from a participant appear in both training and test sets for an outer fold.

## Reproduction

From the repository root, with the supplied `work/` outputs present:

```bash
python -m src.data.import_work
python -m src.models.temporal_transformer
python -m src.baselines.run_baselines
```

The importer writes the shared `data/labels.csv` and `data/embeddings/index.csv` interfaces using the local `work/` files. Predictions are saved under `results/preds/`, and the combined table is `results/tables/results.csv`.

## Current results

Five seeds, five outer folds per seed; mean ± standard deviation across seeds:

| Model | MAE | R² | Pearson r |
|---|---:|---:|---:|
| Mean predictor | 10.73 ± 0.13 | -0.032 ± 0.016 | -0.233 ± 0.055 |
| Single-scan ridge | 11.46 ± 0.89 | -0.203 ± 0.211 | -0.209 ± 0.093 |
| Embedding-difference ridge | 11.46 ± 0.36 | -0.135 ± 0.070 | -0.102 ± 0.097 |
| Temporal transformer | 12.95 ± 0.60 | -0.307 ± 0.111 | -0.028 ± 0.090 |
| Temporal transformer without time | 13.11 ± 0.77 | -0.395 ± 0.180 | -0.015 ± 0.137 |
| Regularized temporal transformer (exploratory) | 11.59 ± 0.63 | -0.159 ± 0.108 | -0.103 ± 0.079 |

H1 is **not supported** in this run: the transformer has higher MAE than single-scan ridge and the mean predictor. H2 has a small favorable MAE difference (0.16 points) for explicit time, but the difference is too small relative to seed variation to claim reliable improvement. All models have negative R², so none outperforms predicting the overall score mean on that measure. With only 63 participants and two visits each, model capacity and limited longitudinal variation are plausible constraints; these results do not establish their exact cause.

### Exploratory regularization attempt

After examining the initial results, we tried a narrower 16-dimensional transformer with 0.4 dropout. Its prediction is shrunk toward the inner training-set mean; the shrinkage weight is estimated from the inner validation set and constrained to `[0, 1]`. This reduces outer-fold MAE by 1.36 points relative to the original transformer, but remains 0.13 points worse than either ridge baseline and 0.86 points worse than the mean predictor. Because this variant was developed after seeing the original outer-fold results, its score is **exploratory** and should be confirmed on a fresh cohort or untouched test set before drawing a performance conclusion.

## Scope and limitations

The dataset's two-visit design means the reported `all` and `multi_visit` subsets are identical. Age and elapsed time may carry cohort information as well as progression information. The shared ridge baseline selects its regularization within each training fold; the transformer uses one fixed architecture and an inner validation split, not a hyperparameter search. No future-visit or cortical-thickness-probe result is included here.
