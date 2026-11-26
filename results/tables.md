# Results tables

## Accuracy (%) by condition and test set (mean over seeds; n seeds in brackets)

| Condition | ChartQA test | Synthetic, fixed styles | Synthetic, familiar diverse styles | Synthetic, held-out styles | Template-generator charts |
|---|---|---|---|---|---|
| Zero-shot | 65.2 [1] | 39.7 [1] | 40.8 [1] | 39.3 [1] | 45.1 [1] |
| Real only | 65.0 ± 0.4 [3] | 40.3 ± 0.3 [3] | 40.9 ± 0.2 [3] | 39.3 ± 0.5 [3] | 44.9 ± 0.3 [3] |
| +Synthetic, fixed styles | 64.9 ± 0.2 [3] | 48.2 ± 0.7 [3] | 46.7 ± 0.5 [3] | 45.9 ± 0.5 [3] | 47.8 ± 0.1 [3] |
| +Synthetic, diverse styles | 65.3 ± 0.2 [3] | 46.1 ± 0.8 [3] | 47.2 ± 0.3 [3] | 47.3 ± 0.1 [3] | 46.9 ± 0.3 [3] |
| +Synthetic, diverse, template wording | 65.1 ± 0.4 [3] | 44.3 ± 0.5 [3] | 45.8 ± 0.3 [3] | 45.3 ± 0.3 [3] | 50.7 ± 0.4 [3] |

## ChartQA test breakdown (%)

| Condition | All | Human | Augmented | Bar | Bar human | Bar augmented |
|---|---|---|---|---|---|---|
| Zero-shot | 65.2 | 44.5 | 86.0 | 66.8 | 40.9 | 86.3 |
| Real only | 65.0 | 44.3 | 85.7 | 66.8 | 41.0 | 86.2 |
| +Synthetic, fixed styles | 64.9 | 43.8 | 85.9 | 67.0 | 41.0 | 86.5 |
| +Synthetic, diverse styles | 65.3 | 44.5 | 86.1 | 67.2 | 41.3 | 86.6 |
| +Synthetic, diverse, template wording | 65.1 | 44.1 | 86.1 | 67.0 | 40.6 | 86.7 |

## Planned contrasts (difference in points, paired bootstrap 95% CI over charts)

| Contrast | Test set | Diff | 95% CI | Questions | Charts |
|---|---|---|---|---|---|
| +Synthetic, fixed styles → +Synthetic, diverse styles | ChartQA test | +0.4 | [-0.1, +0.8] | 2500 | 1509 |
| +Synthetic, fixed styles → +Synthetic, diverse styles | Synthetic, fixed styles | -2.1 | [-2.9, -1.3] | 2863 | 297 |
| +Synthetic, fixed styles → +Synthetic, diverse styles | Synthetic, familiar diverse styles | +0.5 | [-0.5, +1.4] | 2863 | 297 |
| +Synthetic, fixed styles → +Synthetic, diverse styles | Synthetic, held-out styles | +1.4 | [+0.6, +2.2] | 2863 | 297 |
| +Synthetic, fixed styles → +Synthetic, diverse styles | Template-generator charts | -0.9 | [-2.0, +0.2] | 1580 | 200 |
| Real only → +Synthetic, diverse styles | ChartQA test | +0.2 | [-0.4, +0.8] | 2500 | 1509 |
| Real only → +Synthetic, diverse styles | Synthetic, fixed styles | +5.8 | [+4.6, +7.1] | 2863 | 297 |
| Real only → +Synthetic, diverse styles | Synthetic, familiar diverse styles | +6.3 | [+4.9, +7.6] | 2863 | 297 |
| Real only → +Synthetic, diverse styles | Synthetic, held-out styles | +8.0 | [+6.7, +9.3] | 2863 | 297 |
| Real only → +Synthetic, diverse styles | Template-generator charts | +2.0 | [+0.3, +3.7] | 1580 | 200 |
| Real only → +Synthetic, fixed styles | ChartQA test | -0.2 | [-0.8, +0.4] | 2500 | 1509 |
| Real only → +Synthetic, fixed styles | Synthetic, fixed styles | +7.9 | [+6.6, +9.3] | 2863 | 297 |
| Real only → +Synthetic, fixed styles | Synthetic, familiar diverse styles | +5.8 | [+4.5, +7.1] | 2863 | 297 |
| Real only → +Synthetic, fixed styles | Synthetic, held-out styles | +6.6 | [+5.3, +7.9] | 2863 | 297 |
| Real only → +Synthetic, fixed styles | Template-generator charts | +2.9 | [+1.3, +4.6] | 1580 | 200 |
| +Synthetic, diverse styles → +Synthetic, diverse, template wording | ChartQA test | -0.2 | [-0.6, +0.2] | 2500 | 1509 |
| +Synthetic, diverse styles → +Synthetic, diverse, template wording | Synthetic, fixed styles | -1.8 | [-2.7, -0.9] | 2863 | 297 |
| +Synthetic, diverse styles → +Synthetic, diverse, template wording | Synthetic, familiar diverse styles | -1.4 | [-2.3, -0.5] | 2863 | 297 |
| +Synthetic, diverse styles → +Synthetic, diverse, template wording | Synthetic, held-out styles | -2.1 | [-3.0, -1.1] | 2863 | 297 |
| +Synthetic, diverse styles → +Synthetic, diverse, template wording | Template-generator charts | +3.8 | [+2.6, +5.0] | 1580 | 200 |
| Zero-shot → Real only | ChartQA test | -0.2 | [-0.8, +0.4] | 2500 | 1509 |
| Zero-shot → Real only | Synthetic, fixed styles | +0.6 | [-0.1, +1.2] | 2863 | 297 |
| Zero-shot → Real only | Synthetic, familiar diverse styles | +0.1 | [-0.6, +0.7] | 2863 | 297 |
| Zero-shot → Real only | Synthetic, held-out styles | +0.1 | [-0.6, +0.7] | 2863 | 297 |
| Zero-shot → Real only | Template-generator charts | -0.2 | [-1.1, +0.7] | 1580 | 200 |
| Zero-shot → +Synthetic, diverse styles | ChartQA test | +0.0 | [-0.7, +0.8] | 2500 | 1509 |
| Zero-shot → +Synthetic, diverse styles | Synthetic, fixed styles | +6.4 | [+5.1, +7.6] | 2863 | 297 |
| Zero-shot → +Synthetic, diverse styles | Synthetic, familiar diverse styles | +6.4 | [+4.9, +7.9] | 2863 | 297 |
| Zero-shot → +Synthetic, diverse styles | Synthetic, held-out styles | +8.1 | [+6.7, +9.5] | 2863 | 297 |
| Zero-shot → +Synthetic, diverse styles | Template-generator charts | +1.9 | [-0.0, +3.7] | 1580 | 200 |

## Familiar → held-out style drop (points, paired 95% CI)

| Condition | Drop | 95% CI |
|---|---|---|
| Zero-shot | -1.5 | [-3.0, -0.0] |
| Real only | -1.6 | [-2.9, -0.3] |
| +Synthetic, fixed styles | -0.7 | [-2.1, +0.6] |
| +Synthetic, diverse styles | +0.2 | [-1.1, +1.5] |
| +Synthetic, diverse, template wording | -0.5 | [-1.8, +0.8] |

## Question wording: Llama vs template wording of the same test questions (%)

| Condition | Test set | Llama wording | Template wording | Seeds |
|---|---|---|---|---|
| Zero-shot | Synthetic, familiar diverse styles | 40.8 | 40.7 | 1 |
| Zero-shot | Synthetic, held-out styles | 39.3 | 39.8 | 1 |
| +Synthetic, diverse styles | Synthetic, familiar diverse styles | 47.2 | 48.2 | 3 |
| +Synthetic, diverse styles | Synthetic, held-out styles | 47.3 | 47.2 | 3 |
| +Synthetic, diverse, template wording | Synthetic, familiar diverse styles | 45.8 | 49.7 | 3 |
| +Synthetic, diverse, template wording | Synthetic, held-out styles | 45.3 | 49.4 | 3 |

| Wording contrast | Diff | 95% CI |
|---|---|---|
| zeroshot|syn_test_diverse|llm->template | -0.1 | [-1.3, +1.0] |
| diverse|syn_test_diverse|llm->template | +1.0 | [+0.0, +2.0] |
| tdiverse|syn_test_diverse|llm->template | +3.9 | [+2.7, +5.1] |
| diverse->tdiverse|syn_test_diverse|template | +1.5 | [+0.7, +2.3] |
| zeroshot|syn_test_heldout|llm->template | +0.5 | [-0.7, +1.8] |
| diverse|syn_test_heldout|llm->template | -0.1 | [-1.2, +1.0] |
| tdiverse|syn_test_heldout|llm->template | +4.2 | [+3.0, +5.3] |
| diverse->tdiverse|syn_test_heldout|template | +2.2 | [+1.4, +3.0] |
