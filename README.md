# MoW-CP: adaptive conformal prediction for dynamic model merging

Implementation of `algo.pdf` (the "spec" below; it supersedes `Adaptive_Model_Merging___CPAL.pdf`, whose equation numbers differ). It combines

- **Mixture of Weights** (`../Mixture_of_Weights`): K fine-tuned CLIP ViTs, a MobileNetV2 gate, dynamic layers chosen by cross-task similarity and merged with input-dependent weights, K task heads;
- **MoE-CP** (`../MoE_CP`): multinomial randomisation of the gate, likelihood weights, weighted conformal quantile with a test-point mass at +inf.

The output for an image is a set of `(task, label)` pairs with task-conditional coverage of at least `1 - alpha` (spec Theorem 1).

This folder is self-contained. The files copied from Mixture_of_Weights (MIT, `LICENSE.MoW`) are `src/datasets/`, `src/modeling.py`, `src/heads.py`, `src/ties_merging_utils.py` and most of `src/utils.py`.

## Setup

```bash
pip install -r requirements.txt
```

- **Checkpoints** are read by default from the copy already downloaded for Mixture_of_Weights, `../Mixture_of_Weights/checkpoints/` (on the server `/workspace/Mixture_of_Weights/checkpoints/`). For another location, pass `--ckpt-root` (layout in `checkpoints/README.md`). It holds `zeroshot.pt`, `<Task>/finetuned.pt` and `head_<Task>.pt` per model, from the [task_vectors checkpoints](https://drive.google.com/drive/folders/1u_Tva6x0p6oxu5Eo0ZZsf-520Cc_3MKw). They are pickled modules saved with `open_clip_torch==2.0.2`, which is why `requirements.txt` pins it.
- **Datasets** are read by default from the Hugging Face cache that `../Mixture_of_Weights/src/main_mow_merge_hf.py` already downloaded, at `../Mixture_of_Weights/data/huggingface/datasets` (`--data-source hf`, details in `data/README.md`). The Arrow files are memory-mapped directly, so nothing is downloaded or written. For the AdaMerging image-folder layout in `data/`, pass `--data-source folders`.
- Other locations: `--ckpt-root`, `--hf-root`, `--data-location`. The device is picked automatically (CUDA, then MPS, then CPU); override with `--device`.

## Run

```bash
python src/main_fit.py --model ViT-L-14 --run main         # Algorithm A, needs a GPU
python src/main_forward.py --run main                      # network passes for B and C
python src/main_conformal.py --run main --tau 1 --reps 20  # conformal step, CPU only
```

To train the gate with **Algorithm A2** (uncertainty-aware training, spec Sec. 3) instead of plain cross-entropy, add `--gate-algo A2` to `main_fit.py`. The gate loss is then `L_CE + lambda_unc * L_unc`. Here `L_unc` is a differentiable, leave-one-out, likelihood-weighted `(1 - alpha)`-quantile of the gate scores `1 - p_k(x)`, built in each minibatch with the same `tau`, `eps` and `alpha` that the conformal step uses. Everything after the gate (dynamic layers, static merge, forward and conformal steps) is unchanged. Pass the same `--tau` to `main_conformal.py`. A different value is logged as an ablation.

```bash
python src/main_fit.py --model ViT-B-32 --gate-algo A2 --tau 2 --eps 0.3 --run main_a2
GATE_ALGO=A2 bash scripts/run_pilot.sh                     # pilot with the A2 gate: pilot_a2_s<seed>, pilot_a2_report
```

By default the static merge is AdaMerging++ with its coefficients trained on D_fit, so the fit includes that training (`--adamerging-steps`, default 500). The K+1 parameter copies it combines are held on `--merge-device` (default `cpu`, as in Mixture_of_Weights; the training device is faster if they fit).

Everything for a run is written to `outputs/<run>/`:

| File | Written by | Contents |
|---|---|---|
| `predictor.pt`, `split.npz`, `config.json` | `main_fit.py` | frozen gate, static merge, names of the dynamic parameters, the split, every hyperparameter including `eps` |
| `cache.npz` | `main_forward.py` | for each calibration and test sample: gate `p(x)` and the probabilities of all K heads |
| `results.csv` | `main_conformal.py` | one row per method, tau, repetition, alpha and task |

## Pilot experiment

```bash
bash scripts/run_pilot.sh      # 5 seeds x (main_fit, main_forward, main_conformal), then src/report.py

# on one GPU, keeping a log
mkdir -p outputs && CUDA_VISIBLE_DEVICES=3 bash scripts/run_pilot.sh 2>&1 | tee outputs/pilot.out
```

Each stage prints a timestamped banner, and the long steps (checkpoint loading, gate epochs, AdaMerging++ steps, the forward pass, the conformal loop) show tqdm progress bars.

Settings: ViT-B/32, the 8 tasks (CIFAR-10 is left out because there is no fine-tuned checkpoint for it), layer-wise AdaMerging++ fitted on D_fit only (`--merge-device cuda`), `m = 5`, `tau = 2`, `eps = 0.3`, `alpha in {0.05, ..., 0.50}`. The split uses `--cal-rule half`, `n_k = floor((N_k - |U_k|) / 2)`. Each seed `s` (run `pilot_s<s>`) redraws the split and refits the gate and AdaMerging++. For each test point, one draw of `L` and the frozen scores are reused at every alpha. `src/report.py` writes the following to `outputs/pilot_report/`:

| File | Contents |
|---|---|
| `split_sizes.csv` | `N_k`, `|U_k|`, `n_k`, `|D_test^(k)|` per seed and task |
| `accuracy.csv`, `accuracy.md` | MoW-style `Acc_k` (head of `argmax_t p_t`, then argmax label) per task and Avg Acc; per seed, mean and sd |
| `coverage.csv` | for each alpha, mean and sd over seeds of tuple coverage (M1), task coverage (M2), label coverage given task inclusion (M3), every `c_k`, and FSC (M4, the minimum over k within a seed); every `c_{k,r}` (columns `c_<task>_r<r>`, bin `L_{j,k} = r`) and FSC_all (M5, the minimum over k and non-empty bins within a seed) |
| `fsc_all_bins.csv` | size of each bin `J_{k,r}` per task, mean and min over seeds |
| `efficiency.csv` | for each alpha: `|C|`, `|T|`, share of infinite quantiles (`inf_q`, `inf_any`), share of images with all quantiles finite, and `|C|`, `|T|` over those images |
| `inf_quantiles.csv` | for each alpha and task: share of test images whose `Q_k` is infinite (`inf_q_task`) and share of task-k images whose own `Q_k` is infinite |
| `coverage_tuple.png`, `coverage_task.png`, `coverage_label_given_task.png`, `fsc.png`, `fsc_all.png`, `fsc_compare.png` (FSC_task and FSC_all only) | mean ± sd bands over seeds, with the dotted `1 - alpha` "Nominal lower bound"; the y axis starts at `--ymin` (0.4) |

A quick end-to-end check with two tasks (needs only the ViT-B-32 `zeroshot.pt`, the MNIST and SVHN `finetuned.pt` and their heads):

```bash
python src/main_fit.py --model ViT-B-32 --tasks MNIST,SVHN --limit-per-task 2000 --adamerging-steps 20 --run smoke
python src/main_forward.py --run smoke
python src/main_conformal.py --run smoke
```

### Main options

`main_fit.py`

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `ViT-L-14` | or `ViT-B-32` |
| `--tasks` | the 8 MoW tasks | comma-separated |
| `--m` | 5 | dynamic attention blocks and dynamic MLP blocks |
| `--static` | `adamergingpp` | `adamergingpp`, `adamerging`, `task_arithmetic`, `ties`, `weight_average`, `authors_ckpt` |
| `--alpha` | 0.1 | target miscoverage |
| `--eps` | `auto` | gate smoothing; `auto` is the lower bound of Eq. (4), `K(1-alpha)/(alpha n_min)`, or 1 if that exceeds 1 |
| `--seed` | 0 | seed for the split, the gate fit and the static-merge fit |
| `--cal-rule` | `half` | `half`: `n_k = floor((N_k - |U_k|)/2)` (pilot); `eq8`: Eq. (8) |
| `--limit-per-task` | none | subsample each task before splitting |
| `--gate-algo` | `A` | `A`: cross-entropy gate (Alg. A); `A2`: uncertainty-aware gate (Alg. A2) |
| `--lambda-unc` | 1.0 | A2: weight `lambda_unc` of `L_unc` |
| `--quantile-h` | 0.01 | A2: smoothing `h` of the soft quantile (scores lie in [0, 1]) |
| `--tau` | 1 | A2: randomization parameter used in training; pass the same value to `main_conformal.py` |
| `--gate-per-task` | 16 | A2: minibatch size `|I_k|` drawn from every task (at least 2, and should exceed `1/alpha`) |
| `--n-anchors` | all | A2: anchors `|R_k|` per task, drawn at random from `I_k` |

`main_conformal.py`: `--tau` (one or more, default 1), `--reps`, `--alpha` (one or more; all share each test point's draw of `L`), `--eps` (ablation only), `--seed`.

`--static adamergingpp` and `adamerging` train the layer-wise coefficients on unlabeled D_fit batches; `task_arithmetic`, `ties` and `weight_average` need no data. `--static authors_ckpt` loads Mixture_of_Weights' `lw_adamergingpp.pth`; that file was fitted on the full test sets, so Assumption 1 fails and the run logs a warning.

## Spec to code

| Spec | Code |
|---|---|
| Eq. (8), data split (and the pilot's per-task halves) | `splits.make_split`, `splits.cal_sizes` |
| Alg. A 1-3, gate | `gating.GatingNet`, `gating.train_gate` |
| Alg. A2 1-8, 25-28: stratified minibatches, CE, update, freeze | `gating.StratifiedBatchSampler`, `gating.train_gate_unc` |
| Alg. A2 9-24, `L_unc` | `gating.uncertainty_loss` |
| Def. 1, SoftWQ (Eq. 9-10); Def. 2, `sg` | `gating.soft_weighted_quantile`; `.detach()` on the weights |
| Alg. A2 29-46 | the same code as Alg. A 4-21 |
| Alg. A 5-12, dynamic layers | `dynamic.select_dynamic_params` |
| Alg. A 13-15, static merge | `static_merge.py` |
| Eq. (5), per-sample merged backbone | `dynamic.DynamicEncoder` |
| Eq. (3), (4), (7) | `conformal.smooth_gate`, `eps_lower_bound`, `score` |
| Alg. B | `main_forward.py` (network), `TaskwiseAdaptiveCP.calibrate` |
| Alg. C | `main_forward.py` (network), `TaskwiseAdaptiveCP.quantiles`, `.predict_sets` |
| Sec. 4, Eq. (12)-(16), Assumptions 1-4 | `conformal.draw_counts`, `weighted_quantiles`, `sets_from_quantiles` |
| Theorem 1, Proposition 1 (Sec. 4-5) | checked numerically in `tests/test_conformal.py` |

## Where this departs from Mixture_of_Weights

| `main_mow_merge.py` | Here | Reason |
|---|---|---|
| one gate vector per batch (batch mean) | one per sample | spec Note 2 |
| gate head `Linear -> Softmax`, then cross-entropy | head returns logits, softmax once | spec Eq. (2) and the gate loss |
| gate trained on 3% of the test sets, evaluated on all of them | disjoint D_fit (10%), D_cal, D_test | spec Sec. 1.1 |
| loads AdaMerging++ fitted on the test sets | AdaMerging++ refitted on D_fit (default), or a data-free merge | spec Note 1 |
| head picked by the gate's argmax | all K heads evaluated, set over `(k, y)` | spec Eq. (13) |
| dynamic: `embed`, `ln_1`, `ln_2` + chosen blocks | also `conv1`, `ln_pre`, `ln_post` | experiment.pdf: all embedding and normalization modules |

Per-sample merging is done without copying weights into the model: the dynamic sub-modules (`conv1`, `ln_pre`, `ln_post`, every `ln_1` / `ln_2`, the chosen `attn`, `mlp.c_fc`, `mlp.c_proj`) are replaced by versions that hold the K task tensors and build `W(x) = sum_k p_k(x) W_k` for each sample in the batch. For `conv1` this is one convolution with the K weights stacked, mixed per sample afterwards (exact, since a convolution is linear in its weight). The class and positional embeddings are handled by a correction added at the input of `ln_pre`. `main_fit.py` ends with a self-check that compares this against the explicit Mixture_of_Weights merge and stops if they disagree.

## Choices not fixed by the spec

- **Pool.** `N_k` is the size of task k's *test* split. The fine-tuned models were trained on the train splits, so only test data is exchangeable with new inputs.
- **Dynamic layers.** The `m` attention and `m` MLP blocks are chosen as in Mixture_of_Weights (lowest pairwise cosine similarity). The embedding and normalization modules are all dynamic, as experiment.pdf asks: the patch embedding `conv1`, the class and positional embeddings, `ln_pre`, every block's `ln_1` / `ln_2`, and `ln_post`. This is a superset of Mixture_of_Weights' name filters, which leave `conv1`, `ln_pre` and `ln_post` static. The output projection `proj` is neither and stays static.
- **Gate training.** MoW settings: MobileNetV2 pretrained on ImageNet, `TrivialAugmentWide`, Adam, lr 1e-4, 5 epochs, batch 32.
- **Alg. A2 settings.**
  - Each minibatch takes `--gate-per-task` distinct samples from every task. A task is reshuffled on its own when it runs out, so small tasks are seen more often. One epoch is `ceil(|D_fit| / (K * per_task))` steps.
  - "Until converged" means `--gating-epochs` epochs.
  - The anchor set `R_k` is all of `I_k` unless `--n-anchors` is given.
  - The counts `L_i` are drawn without gradient. The likelihood weights pass through `sg`, so the gradient of `L_unc` reaches the gate only through the scores `1 - p_theta,k(x_j)`.
  - The soft quantile is solved by bisection. Its gradient is the implicit-function one, `dQ/ds_j = w_j sigmoid'_j / sum_r w_r sigmoid'_r`.
  - `L_unc` is also logged when `lambda_unc = 0`. That setting is CE on task-balanced batches.
- **Static merge.** AdaMerging++ is the default (see the deviations below); `--static adamerging` gives plain layer-wise AdaMerging.
- **Static-merge settings.** AdaMerging++ and AdaMerging use prior 0.3, Adam lr 1e-3, 500 steps, batch 16 per task; AdaMerging++ takes its task vectors from TIES (top 20% kept). Task Arithmetic and TIES use coefficient 0.3. All as in the MoW scripts.
- **Repetitions.** `--reps R` redraws D_cal / D_test among the non-fit samples with the same `n_k`. D_fit and the fitted predictor stay fixed. The pilot instead repeats everything, split and fits included, with one `--seed` per run.
- **`uniform` rows.** Unweighted task-wise split CP, reported next to the adaptive method for reference. Not part of the spec.
- **Choosing tau and eps.** They must be fixed without looking at calibration or test data. A sweep over `--tau` is for analysis; reporting the best one afterwards is not covered by the guarantee.

Not implemented: RegMean as a static merge.

## Deviations from experiment.pdf

The pilot departs from `experiment.pdf` in two deliberate ways:

- **K = 8, not 9.** CIFAR-10 is left out: the task_vectors release has no fine-tuned ViT-B/32 checkpoint for it. The accuracy table therefore has nine columns (8 tasks and Avg Acc).
- **AdaMerging++ instead of plain layer-wise AdaMerging** as `M_static`, as in the MoW reference run. It is still fitted on D_fit only, so Assumption 1 holds.

## Tests

```bash
python -m pytest tests -q          # about 20 s on CPU, no data or checkpoints needed
```

| File | Checks |
|---|---|
| `test_conformal.py` | uniform weights give the split-CP quantile; +inf when the test weight exceeds alpha; agreement with a literal transcription of Alg. C; weights equal `exp(-tau KL)`; Proposition 1; simulation of Theorem 1 per task, including a poor gate; several alphas share one draw of `L` and match single-alpha runs |
| `test_splits.py` | pilot and Eq. (8) sizes, disjointness, determinism |
| `test_report.py` | pilot report on fake runs: FSC and FSC_all are minima within each seed, the accuracy table, all output files |
| `test_hf_data.py` | the Arrow reader on a fake cache: test shards only and in order, RGB conversion, labels, reopening after pickling, missing task and wrong size |
| `test_dynamic.py` | each per-sample module (LayerNorm on 2-D and 3-D inputs, Linear, attention, the conv1 patch embedding) equals the stock `nn` module with merged weights; the full dynamic encoder equals the explicit merge on an open_clip ViT-B-32 |
| `test_static_merge.py` | the static merges on a toy model, including AdaMerging and AdaMerging++ on fit batches |
| `test_gating_unc.py` | Alg. A2: SoftWQ solves Eq. (10), tends to the hard weighted quantile and to the split-CP quantile, and has the implicit gradient (checked by finite differences) and none to the weights; `uncertainty_loss` and its gradient equal a literal transcription of lines 9-24 (tau 1 and > 1, subsampled anchors); the stratified sampler; training learns, freezes the gate, and lowers `L_unc` relative to CE alone |
| `test_pipeline.py` | the conformal stage and its command line on a synthetic cache, including several alphas and the pilot metrics |
