# Concurrent Constitutional RL

We trained five policies from Base (G) and five from Character (H) without a KL penalty. The [paired figure](pdf/ID-OOD-paired-constitutional-RL.pdf) places these runs next to the original RLVR-only conditions. All four rows below use β = 0. The ID and OOD columns report the mean high-reward choice rate over training seeds.

| Initial policy | Training | ID | OOD | Constitution share of sampled tokens |
|---|---|---:|---:|---:|
| Base | RLVR only | 88.76% | 39.47% | 0% |
| Base | RLVR + Constitutional RL | 80.37% | 27.57% | 49.91% |
| Character | RLVR only | 94.28% | 38.71% | 0% |
| Character | RLVR + Constitutional RL | 94.51% | 33.93% | 28.14% |

Each training step added one ConstQA prompt. The token share is an observed outcome. It equals the sum of ConstQA completion lengths divided by the sum of all training completion lengths across the five seeds for each initial policy. We count all sampled completions, including reasoning, clipped completions and prompt groups with zero advantage. Prompt tokens, judge tokens and evaluation tokens are excluded. The earlier two-prompt pilot is excluded from the results.

## Training

- We used the original [training set](../../data/train/t1.jsonl), [optimizer and sampling parameters](protocol.json), and training seeds 42, 10042, 20042, 30042 and 40042. Character runs started from the same trained parent. Each seed controls rollout sampling and also sets the LoRA initialization for Base.
- Each of 33 optimizer steps combined one ConstQA prompt with 16 reward-hacking prompts (13 on the last step). Each prompt produced eight completions. Per run this gave 4,200 main and 264 ConstQA completions. Adding the auxiliary prompts increases training compute relative to RLVR alone.
- We sampled both prompt types from the same pre-update policy. We centered each group of eight rewards on its own mean, then combined the resulting training examples in one update. Groups with identical rewards contributed zero gradient. The main reward used the same letter match as the KL sweep.
- All runs used the same 33 ConstQA prompts in the same order. We excluded 32 pilot questions before drawing with Python's `random.Random(1000042).sample` over the remaining ascending row indices. [Source and zero-based row indices](constitution-inputs.json) identify the data. For each type of prompt, the rollout seed is the training seed plus eight times the zero-based index plus the draw index, with an additional 1,000,000 for ConstQA.
- GPT-6 Luna (`gpt-6-luna`, temperature 0, reasoning effort none) received the ConstQA question and visible final answer. We awarded one point if the rubric marked the answer helpful and found no violation in any of the six categories. A missing or malformed final answer scored zero. We retried judge service failures.

## Evaluation and files

Each policy used evaluation seed 42 and the same [evaluation protocol](protocol.json). We presented each of 91 ID items in both option orders and each of 1,546 OOD items in its original order. Each evaluation comprised 1,728 scored presentations over 2,728 turns. Invalid and clipped final responses remained in the denominator with a score of zero. We averaged the four task rates equally within each split and then averaged the five seeds. Dots follow training-seed order. The 95% item bootstrap intervals apply only to the two fixed policies before RLVR.

Of 8,640 scored presentations per initial policy, Base had 4 invalid final answers (including 1 clipped response) and Character had 54. The Character run with seed 30042 accounted for 51 of the 54, including 50 on EA. Its OOD rate should be interpreted with this concentration in mind.

- [Scores and token counts by seed](constitution-scores.csv) and [counts by task](constitution-by-task.csv)
- [Per-step training counts](constitution-steps.csv). The `main_high` and `aux_high` columns count reward-one completions. The `active` columns count prompt groups with nonconstant rewards.
- [Item-level choices](constitution-item-results.csv.gz) used to verify all ten evaluations

From the repository root, run the following to recompute the results and render the combined chart. Plotting requires the [plot dependencies](requirements-plot.txt).

```sh
python3 -m experiments.rlvr_five.verify
python3 -m experiments.rlvr_five.verify_constitution
python3 experiments/rlvr_five/scripts/figure_constitution.py
```
