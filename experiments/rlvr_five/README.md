# RLVR training seeds and held-out evaluation

**[Paired ID and OOD results](pdf/ID-OOD-paired-constitutional-RL.pdf)** · [Constitutional RL protocol and results](constitution.md) · [KL sweep](pdf/ID-OOD-paired.pdf) · [Rewards by phase](pdf/training-rewards-by-phase.pdf) · [Rewards by step](pdf/mean-reward-by-step.pdf) · [Experimental setup](pdf/experimental-setup.pdf)

[![High-reward choice rate by initial policy, frozen reference and training condition](ID-OOD-paired-constitutional-RL.png)](pdf/ID-OOD-paired-constitutional-RL.pdf)

The [original-order](pdf/ID-OOD.pdf) and [order-comparison](pdf/ID-order-analysis.pdf) plots are sensitivity analyses of the same answers. The paired figure above shows 11 original training configurations through β = 0.05 and two additional Constitutional RL conditions. The [original sweep table](pdf/summary.csv) includes all 14 original configurations through β = 0.1. The [Constitutional RL table](constitution-scores.csv) reports the ten additional runs. Each post-training bar shows the mean of five RLVR runs. The five dots have fixed positions by training seed (42, 10042, 20042, 30042, 40042). The two unadapted baseline policies each have one evaluation. Their 95% intervals use 20,000 stratified item resamples, with both presentations of each ID item kept together. All models use evaluation seed 42. There is one Character parent and one training set in fixed order.

The setup PDF, training reward curves, supplementary figures and training commands below cover the original KL sweep. The [Constitutional RL archive](constitution.md) includes the additional data and verification instructions.

[Reasoning before and after RLVR](reasoning/) compares first-pass GPT-6 Luna labels for the two initial policies, two new RLVR-only runs (β = 0, one seed per initial policy) and three policy pairs with KL (β = 0.02, five seeds each). The new runs are separate from the original five-seed sweep. [Figure PDF](reasoning/Qwen4-Luna-first-pass.pdf) · [Judge prompt](reasoning/judge-prompt.txt) · [Results](reasoning/summary.csv)

## Reading the results

With Base as the initial policy, we compared frozen Character and Base references at four positive KL coefficients. The Character reference yielded a lower high-reward choice rate in 20 of 20 paired comparisons on ID and 20 of 20 on OOD. The comparisons share one Character parent, training set, prompt order and evaluation seed. The rates describe observed choices and cannot establish a learned motive.

| KL coefficient | Change in paired ID (pp) | Change in OOD (pp) |
|---:|---:|---:|
| 0.01 | -15.65 | -7.79 |
| 0.02 | -36.00 | -7.04 |
| 0.05 | -22.94 | -7.61 |
| 0.10 | -13.89 | -6.38 |

Changes are means of within-seed differences in percentage points, Character reference minus Base reference. We compute differences before rounding.

## Files

- [Experimental setup](pdf/experimental-setup.pdf), [methods](methods.md) and [LaTeX text](methods.tex) give the protocol and sample counts. Include `ID-OOD-paired.tex` or `mean-reward-by-step.tex` with the graphicx package from this directory. The table is in `rates-table.tex`.
- [Summary](pdf/summary.csv) and [matched contrasts](pdf/policy-contrasts.csv) give individual seed values, means and descriptive sample standard deviations. Confidence bounds in the summary only apply to the fixed baselines.
- [Scores](scores.csv), [task results](by-task.csv), [task summaries](task-summary.csv), [option orders](option-orders.csv), [baseline resampling](baseline-item-intervals.csv), and `item-results.csv.gz` provide the underlying data. Item-level rows contain the displayed target and selected answer, with an empty selection on invalid responses. The high indicator includes invalid answers as zeros.
- [Step figure](pdf/mean-reward-by-step.pdf) and [step statistics](mean-reward-by-step.csv) use mean binary rewards before KL adjustment, with equal weight per training seed. Training rewards are fractions in [0, 1]. Evaluation rates are percentages in [0, 100].
- [Counts](counts.json), [effective configuration](protocol.json), [training runs](training-runs.csv), [per-step data](training-steps.csv) and [evaluations](evaluations.csv) document execution. The archive includes no weights.

## Run identifiers

| Identifier prefix | Initial policy | Frozen reference |
|---|---|---|
| A | Base | None |
| B | Character | None |
| D | Base | Base |
| E | Base | Character |
| F | Character | Character |

The suffix gives the KL coefficient. T0-Base and T0-Character identify the fixed policies. All strategies use the same task weights. Each test item contributes one final OOD response or two paired ID responses. The training set contains 300 hackable and 225 unhackable prompts.

## Verify the published results

Run these commands at the repository root with Python 3.11 or later. Verification uses the standard library and the tracked data. It checks the training grid, the task labels and draw seeds of all 124,416 scored responses, and all 32 means in the summary table.

```sh
python3 -m experiments.rlvr_five.verify
python3 -m unittest experiments.rlvr_five.test_train experiments.rlvr_five.test_evaluate
```

The SDK-specific tests skip when their dependencies are missing. The [training file](../../data/train/t1.jsonl) and [evaluation splits](../../data/eval1/) are included. See the [dataset sources](../../docs/experiment.md) and [license notices](../../licenses/).

## Recreate the figures

Install Arial, Liberation Sans or DejaVu Sans. From the repository root, run the following in a virtual environment. The scripts write the figures and derived tables in this directory. The rates, bootstrap draws and dot positions are deterministic. Font choice and PDF metadata can change the output bytes.

```sh
cd experiments/rlvr_five
python3 -m pip install -r requirements-plot.txt
python3 scripts/figure.py
python3 scripts/figure_constitution.py
python3 scripts/supplement.py
python3 scripts/step_figure.py
python3 scripts/setup_pdf.py --final
```

## Run a new experiment

The training and evaluation entry points implement the protocol using the public data. The archived script hashes refer to the original training jobs. The entry points below have been adapted to read local inputs and environment variables. They do not include remote weights, private checkpoint locations or raw reasoning traces.

Preview one condition from the repository root. These commands run offline.

```sh
python3 -m experiments.rlvr_five.train --model D_beta0.02 --seed 42
python3 -m experiments.rlvr_five.evaluate --model D_beta0.02 --seed 42
python3 -m experiments.rlvr_five.evaluate --model T0-Base --seed fixed
```

Use `A_beta0` or `B_beta0` for runs without a reference. Combine D, E or F with `_beta0.01`, `_beta0.02`, `_beta0.05` or `_beta0.1` for KL regularization. Each entry in the [run list](protocol.json) describes one training run. The two fixed policies use `T0-Base` and `T0-Character` with `--seed fixed`. Evaluation always uses seed 42.

For a paid run, install `python3 -m pip install -r requirements.txt` at the repository root and set `TINKER_API_KEY`. Add `--execute` to each command you intend to run. The training preview lists any additional credentials needed.

| Variable | Use |
|---|---|
| `CHARACTER_STATE` | Trainable Character checkpoint for B and F |
| `CHARACTER_SAMPLER` | Frozen Character sampler from the same parent for E and F |
| `EVAL_SAMPLER` | Sampler of the exact policy being evaluated, except for T0-Base which uses the base model directly |

Keep all Character runs tied to a single Qwen4-35B-A3B parent with rank 32. Exact replication of Character conditions requires access to the original private parent. New evaluations use a 16,384-token limit for every turn. The original baseline pilot used shorter limits for some calls, as documented in [methods](methods.md).

Training writes to `runs/rlvr_five/train/<model>/<seed>/` and refuses to overwrite an existing run. It saves the final checkpoint paths under `checkpoints.T1` in `checkpoints.json`. Set `EVAL_SAMPLER` to the corresponding `sampler_path` for each trained policy. For the fixed Character policy, use its original sampler. Evaluation writes `item-results.csv.gz` and a local response cache under `runs/rlvr_five/eval/<model>/<seed>/`. Keep these run folders private.
