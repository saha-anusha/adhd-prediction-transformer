# Temporal transformer: hypotheses and method

## Research question

Can a participant's longitudinal BrainIAC MRI embeddings predict their E-SWAN ADHD score at the last observed visit better than a model using only that visit's scan? Does explicit age and time since baseline improve the sequence model?

## Hypotheses

**H1 (longitudinal information).** A temporal transformer using all available scans will achieve lower out-of-fold mean absolute error (MAE) than single-scan ridge regression using only the last scan. The embedding-difference ridge model provides a second longitudinal baseline. This tests whether a learned sequence representation adds value beyond simple scan features and change scores.

**H2 (temporal information).** Adding age at each scan and elapsed years since the first scan will lower out-of-fold MAE compared with the same transformer architecture without those time features. This isolates the contribution of explicit timing while retaining the MRI sequence and final-visit readout.

**H3 (longitudinal change).** Ridge regression on the final embedding and its change from the first embedding will lower MAE compared with ridge regression on the final embedding alone.

These are directional hypotheses. The models are compared on the same participants and the same participant-level folds. Lower MAE is better; R² and Pearson correlation are secondary descriptive measures. The current experiment predicts a score concurrent with the final scan. Predicting a later score without that scan is a distinct future-visit task.

## Data and model

The current preprocessing manifest contains 61 participants with two labeled visits each (122 scans). Each preprocessed scan has a frozen 768-dimensional mean-pooled BrainIAC embedding. For each participant, embeddings are sorted by age. The model projects each embedding to 64 dimensions, optionally adds a learned projection of `[age / 20, years since baseline / 5]`, passes the sequence through one four-head transformer encoder layer, and regresses the last visit's E-SWAN score from the final token. The no-time ablation removes only the time projection.

The five saved folds for each of five random seeds split by participant. For each outer fold, the model holds out 20% of the remaining training participants for early stopping. Embedding normalization and score scaling are estimated only from the inner training participants. AdamW minimizes squared error on standardized scores; validation loss selects the checkpoint. Each participant receives one held-out prediction per seed. No scans from a participant appear in both training and test sets for an outer fold.

## Reproduction

From the repository root, with the supplied `work/` outputs present:

```bash
python -m src.data.from_manifest
python -m src.models.temporal_transformer
python -m src.baselines.run_baselines
```

The shared importer writes `data/labels.csv` and `data/embeddings/index.csv` using the local `work/` files. The temporal runner loads the committed `results/folds/folds_seed<N>.csv` assignments. Predictions are saved under `results/preds/`, and the combined table is `results/tables/results.csv`.

## Current results

Five seeds, five outer folds per seed; mean ± standard deviation across seeds:

| Model | MAE | R² | Pearson r |
|---|---:|---:|---:|
| Mean predictor | 10.42 ± 0.28 | -0.037 ± 0.043 | -0.228 ± 0.128 |
| Single-scan ridge | 10.66 ± 0.21 | -0.097 ± 0.048 | -0.262 ± 0.117 |
| Embedding-difference ridge | 10.57 ± 0.24 | -0.059 ± 0.054 | -0.181 ± 0.173 |
| Temporal transformer | 11.73 ± 1.05 | -0.318 ± 0.184 | -0.047 ± 0.147 |
| Temporal transformer without time | 12.04 ± 0.47 | -0.340 ± 0.090 | -0.060 ± 0.121 |
| Regularized temporal transformer (exploratory) | 10.47 ± 0.36 | -0.092 ± 0.039 | 0.005 ± 0.059 |
| PCA bottleneck transformer (exploratory) | 10.95 ± 0.44 | -0.098 ± 0.064 | -0.070 ± 0.066 |

H1 is **not supported** in this run: the transformer has higher MAE than single-scan ridge and the mean predictor. H2 has a favorable MAE difference of 0.31 points for explicit time, but this alone does not establish a reliable improvement. H3 has a small favorable MAE difference of 0.09 points. All models have negative R², so none outperforms predicting the overall score mean on that measure. With only 61 participants and two visits each, model capacity and limited longitudinal variation are plausible constraints; these results do not establish their exact cause.

### Exploratory regularization attempt

After examining the initial results, we tried a narrower 16-dimensional transformer with 0.4 dropout. Its prediction is shrunk toward the inner training-set mean; the shrinkage weight is estimated from the inner validation set and constrained to `[0, 1]`. With the new embeddings, this reduces outer-fold MAE by 1.26 points relative to the original transformer. It is 0.10 points better than the embedding-difference ridge baseline but 0.05 points worse than the mean predictor. Because this variant was developed after seeing the original outer-fold results, its score is **exploratory** and should be confirmed on a fresh cohort or untouched test set before drawing a performance conclusion.

The earlier results used legacy embeddings on 63 participants. The updated results use mean-pooled embeddings on 61 participants, so the before-and-after MAE changes cannot be attributed solely to the embedding method.

We also tested a smaller input architecture that fits a 16-component PCA projection on inner-training scans only, then feeds those components to the 16-dimensional attention model. Its MAE was 10.95 ± 0.44, worse than the existing regularized transformer (10.47 ± 0.36) and the mean predictor (10.42 ± 0.28). This is an exploratory architecture test on the same outer folds, not evidence of improved generalization.

## Scope and limitations

The dataset's two-visit design means the reported `all` and `multi_visit` subsets are identical. Age and elapsed time may carry cohort information as well as progression information. The shared ridge baseline selects its regularization within each training fold; the transformer uses one fixed architecture and an inner validation split, not a hyperparameter search. No future-visit or cortical-thickness-probe result is included here.
