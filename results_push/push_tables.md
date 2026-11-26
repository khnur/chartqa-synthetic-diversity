# Accuracy-push runs (all on the push VM; mean over seeds, n in brackets)

| Model | ChartQA test | Synthetic, fixed styles | Synthetic, familiar diverse styles | Synthetic, held-out styles | Template-generator charts |
|---|---|---|---|---|---|
| Zero-shot [1] | 65.3 | 39.8 | 40.6 | 39.3 | 45.1 |
| +Diverse styles [3] | 65.4 | 46.3 | 47.1 | 47.4 | 47.2 |
| + vision-encoder LoRA [1] | 64.4 | 50.3 | 51.1 | 51.2 | 51.6 |
| + worked calculations [1] | 65.2 | 69.2 | 70.5 | 70.2 | 60.2 |
| + both [3] | 65.1 | 73.0 | 73.7 | 73.0 | 60.8 |
| + worked calculations + calculator [1] | 65.2 | 77.9 | 79.0 | 78.7 | 63.6 |
| + both + calculator [3] | 65.1 | 82.4 | 83.1 | 82.3 | 65.6 |
| + worked calculations, 4x4 micro-batches (control) [1] | 65.0 | 68.2 | 69.2 | 68.5 | 59.6 |

| Model | Held-out reading | Held-out rank/count | Held-out arithmetic |
|---|---|---|---|
| Zero-shot | 79.6 | 41.2 | 10.8 |
| +Diverse styles | 85.6 | 44.7 | 21.5 |
| + vision-encoder LoRA | 88.6 | 50.5 | 25.4 |
| + worked calculations | 84.6 | 47.0 | 66.0 |
| + both | 87.4 | 48.5 | 69.0 |
| + worked calculations + calculator | 84.6 | 47.0 | 82.3 |
| + both + calculator | 87.4 | 48.5 | 87.0 |
| + worked calculations, 4x4 micro-batches (control) | 84.2 | 40.1 | 64.6 |

| Contrast | Diff | 95% CI (charts) | 95% CI (seeds + charts) |
|---|---|---|---|
| vis|diverse|chartqa_test | -1.1 | [-2.1, +0.0] |  |
| vis|diverse|syn_test_fixed | +4.0 | [+2.7, +5.2] |  |
| vis|diverse|syn_test_diverse | +4.1 | [+2.8, +5.3] |  |
| vis|diverse|syn_test_heldout | +3.8 | [+2.5, +5.2] |  |
| vis|diverse|tmpl_test_diverse | +4.4 | [+2.8, +6.0] |  |
| vis|zeroshot|chartqa_test | -1.0 | [-2.1, +0.2] |  |
| vis|zeroshot|syn_test_fixed | +10.5 | [+8.9, +12.1] |  |
| vis|zeroshot|syn_test_diverse | +10.6 | [+8.9, +12.3] |  |
| vis|zeroshot|syn_test_heldout | +11.9 | [+10.3, +13.6] |  |
| vis|zeroshot|tmpl_test_diverse | +6.5 | [+4.6, +8.2] |  |
| vis|diverse|syn_test_heldout|reading | +3.0 | [+1.4, +4.7] |  |
| vis|diverse|syn_test_heldout|rank_count | +5.9 | [+1.7, +10.1] |  |
| vis|diverse|syn_test_heldout|arithmetic | +3.9 | [+1.9, +5.9] |  |
| cot|diverse|chartqa_test | -0.2 | [-1.0, +0.6] |  |
| cot|diverse|syn_test_fixed | +22.9 | [+21.3, +24.4] |  |
| cot|diverse|syn_test_diverse | +23.4 | [+21.6, +25.2] |  |
| cot|diverse|syn_test_heldout | +22.8 | [+21.2, +24.5] |  |
| cot|diverse|tmpl_test_diverse | +13.0 | [+10.8, +15.1] |  |
| cot|zeroshot|chartqa_test | -0.1 | [-1.0, +0.8] |  |
| cot|zeroshot|syn_test_fixed | +29.4 | [+27.4, +31.4] |  |
| cot|zeroshot|syn_test_diverse | +29.9 | [+27.9, +31.9] |  |
| cot|zeroshot|syn_test_heldout | +30.9 | [+29.0, +32.9] |  |
| cot|zeroshot|tmpl_test_diverse | +15.1 | [+12.6, +17.4] |  |
| cot|diverse|syn_test_heldout|reading | -1.0 | [-2.5, +0.6] |  |
| cot|diverse|syn_test_heldout|rank_count | +2.3 | [-3.2, +7.8] |  |
| cot|diverse|syn_test_heldout|arithmetic | +44.5 | [+41.8, +47.2] |  |
| viscot|diverse|chartqa_test | -0.3 | [-1.1, +0.5] |  |
| viscot|diverse|syn_test_fixed | +26.6 | [+25.2, +28.1] |  |
| viscot|diverse|syn_test_diverse | +26.7 | [+25.1, +28.1] |  |
| viscot|diverse|syn_test_heldout | +25.6 | [+24.1, +27.1] | [+23.8, +27.5] |
| viscot|diverse|tmpl_test_diverse | +13.5 | [+11.5, +15.5] |  |
| viscot|zeroshot|chartqa_test | -0.2 | [-1.2, +0.7] |  |
| viscot|zeroshot|syn_test_fixed | +33.2 | [+31.4, +35.0] |  |
| viscot|zeroshot|syn_test_diverse | +33.2 | [+31.5, +34.8] |  |
| viscot|zeroshot|syn_test_heldout | +33.7 | [+32.0, +35.4] | [+31.8, +35.6] |
| viscot|zeroshot|tmpl_test_diverse | +15.6 | [+13.6, +17.7] |  |
| viscot|cot|chartqa_test | -0.1 | [-1.1, +0.7] |  |
| viscot|cot|syn_test_fixed | +3.8 | [+2.5, +5.1] |  |
| viscot|cot|syn_test_diverse | +3.3 | [+2.0, +4.6] |  |
| viscot|cot|syn_test_heldout | +2.8 | [+1.5, +4.1] |  |
| viscot|cot|tmpl_test_diverse | +0.6 | [-1.1, +2.2] |  |
| viscot|vis|chartqa_test | +0.7 | [-0.2, +1.7] |  |
| viscot|vis|syn_test_fixed | +22.7 | [+21.1, +24.2] |  |
| viscot|vis|syn_test_diverse | +22.6 | [+21.0, +24.2] |  |
| viscot|vis|syn_test_heldout | +21.8 | [+20.1, +23.5] |  |
| viscot|vis|tmpl_test_diverse | +9.2 | [+7.3, +11.0] |  |
| viscot|cot44|chartqa_test | +0.1 | [-0.8, +1.0] |  |
| viscot|cot44|syn_test_fixed | +4.8 | [+3.5, +6.0] |  |
| viscot|cot44|syn_test_diverse | +4.5 | [+3.3, +5.8] |  |
| viscot|cot44|syn_test_heldout | +4.5 | [+3.3, +5.7] |  |
| viscot|cot44|tmpl_test_diverse | +1.2 | [-0.4, +2.8] |  |
| viscot|diverse|syn_test_heldout|reading | +1.9 | [+0.4, +3.4] |  |
| viscot|diverse|syn_test_heldout|rank_count | +3.8 | [-1.2, +9.0] |  |
| viscot|diverse|syn_test_heldout|arithmetic | +47.6 | [+45.2, +49.9] |  |
| viscot|cot|syn_test_heldout|reading | +2.8 | [+1.1, +4.5] |  |
| viscot|cot|syn_test_heldout|rank_count | +1.6 | [-1.7, +5.0] |  |
| viscot|cot|syn_test_heldout|arithmetic | +3.1 | [+1.2, +4.9] |  |
| viscot|cot44|syn_test_heldout|reading | +3.2 | [+1.6, +4.9] |  |
| viscot|cot44|syn_test_heldout|rank_count | +8.4 | [+4.6, +12.2] |  |
| viscot|cot44|syn_test_heldout|arithmetic | +4.5 | [+2.7, +6.3] |  |
| cot_calc|diverse|chartqa_test | -0.2 | [-1.0, +0.6] |  |
| cot_calc|diverse|syn_test_fixed | +31.5 | [+29.8, +33.2] |  |
| cot_calc|diverse|syn_test_diverse | +32.0 | [+30.1, +33.8] |  |
| cot_calc|diverse|syn_test_heldout | +31.3 | [+29.4, +33.1] |  |
| cot_calc|diverse|tmpl_test_diverse | +16.4 | [+14.2, +18.6] |  |
| cot_calc|zeroshot|chartqa_test | -0.1 | [-1.0, +0.8] |  |
| cot_calc|zeroshot|syn_test_fixed | +38.0 | [+36.0, +40.1] |  |
| cot_calc|zeroshot|syn_test_diverse | +38.5 | [+36.3, +40.6] |  |
| cot_calc|zeroshot|syn_test_heldout | +39.3 | [+37.3, +41.4] |  |
| cot_calc|zeroshot|tmpl_test_diverse | +18.5 | [+16.0, +20.9] |  |
| cot_calc|diverse|syn_test_heldout|reading | -1.0 | [-2.5, +0.6] |  |
| cot_calc|diverse|syn_test_heldout|rank_count | +2.3 | [-3.2, +7.8] |  |
| cot_calc|diverse|syn_test_heldout|arithmetic | +60.9 | [+57.9, +63.8] |  |
| viscot_calc|diverse|chartqa_test | -0.3 | [-1.1, +0.5] |  |
| viscot_calc|diverse|syn_test_fixed | +36.0 | [+34.5, +37.6] |  |
| viscot_calc|diverse|syn_test_diverse | +36.1 | [+34.6, +37.6] |  |
| viscot_calc|diverse|syn_test_heldout | +34.9 | [+33.3, +36.5] | [+33.0, +36.9] |
| viscot_calc|diverse|tmpl_test_diverse | +18.4 | [+16.3, +20.5] |  |
| viscot_calc|zeroshot|chartqa_test | -0.2 | [-1.2, +0.7] |  |
| viscot_calc|zeroshot|syn_test_fixed | +42.6 | [+40.8, +44.4] |  |
| viscot_calc|zeroshot|syn_test_diverse | +42.6 | [+40.9, +44.3] |  |
| viscot_calc|zeroshot|syn_test_heldout | +43.0 | [+41.2, +44.7] | [+40.9, +44.9] |
| viscot_calc|zeroshot|tmpl_test_diverse | +20.5 | [+18.3, +22.6] |  |
| viscot_calc|cot_calc|chartqa_test | -0.1 | [-1.1, +0.7] |  |
| viscot_calc|cot_calc|syn_test_fixed | +4.5 | [+3.3, +5.8] |  |
| viscot_calc|cot_calc|syn_test_diverse | +4.1 | [+2.8, +5.4] |  |
| viscot_calc|cot_calc|syn_test_heldout | +3.6 | [+2.4, +4.9] |  |
| viscot_calc|cot_calc|tmpl_test_diverse | +2.0 | [+0.4, +3.7] |  |
| viscot_calc|diverse|syn_test_heldout|reading | +1.9 | [+0.4, +3.4] |  |
| viscot_calc|diverse|syn_test_heldout|rank_count | +3.8 | [-1.2, +9.0] |  |
| viscot_calc|diverse|syn_test_heldout|arithmetic | +65.6 | [+63.0, +68.0] |  |
| cot44|diverse|chartqa_test | -0.4 | [-1.2, +0.3] |  |
| cot44|diverse|syn_test_fixed | +21.9 | [+20.2, +23.5] |  |
| cot44|diverse|syn_test_diverse | +22.1 | [+20.4, +23.9] |  |
| cot44|diverse|syn_test_heldout | +21.1 | [+19.4, +22.8] |  |
| cot44|diverse|tmpl_test_diverse | +12.3 | [+10.2, +14.4] |  |
| cot44|zeroshot|chartqa_test | -0.3 | [-1.3, +0.6] |  |
| cot44|zeroshot|syn_test_fixed | +28.4 | [+26.4, +30.4] |  |
| cot44|zeroshot|syn_test_diverse | +28.7 | [+26.6, +30.7] |  |
| cot44|zeroshot|syn_test_heldout | +29.2 | [+27.2, +31.1] |  |
| cot44|zeroshot|tmpl_test_diverse | +14.4 | [+12.1, +16.6] |  |
| cot44|cot|chartqa_test | -0.2 | [-1.0, +0.5] |  |
| cot44|cot|syn_test_fixed | -1.0 | [-1.9, -0.0] |  |
| cot44|cot|syn_test_diverse | -1.3 | [-2.3, -0.3] |  |
| cot44|cot|syn_test_heldout | -1.7 | [-2.7, -0.8] |  |
| cot44|cot|tmpl_test_diverse | -0.6 | [-1.8, +0.6] |  |
| cot44|diverse|syn_test_heldout|reading | -1.4 | [-2.7, -0.0] |  |
| cot44|diverse|syn_test_heldout|rank_count | -4.6 | [-9.8, +0.7] |  |
| cot44|diverse|syn_test_heldout|arithmetic | +43.1 | [+40.3, +45.7] |  |

Calculator: {"cot_calc": {"diff": 8.417743625567587, "ci95": [7.453626637729519, 9.382598769552354], "fixed_per_seed": 255.0, "broken_per_seed": 14.0}, "viscot_calc": {"diff": 9.256025148445685, "ci95": [8.442599008916046, 10.03536097233455], "fixed_per_seed": 278.6666666666667, "broken_per_seed": 13.666666666666666}}

Rebuild check: {"ctrl_diverse_s0|chartqa_test": {"original": 65.12, "push_vm": 65.48, "n": 2500, "same_questions": true, "same_prediction": 94.0}, "ctrl_diverse_s0|syn_test_fixed": {"original": 47.04855047153336, "push_vm": 46.97869367796018, "n": 2863, "same_questions": true, "same_prediction": 84.1}, "ctrl_diverse_s0|syn_test_diverse": {"original": 47.467691232972406, "push_vm": 47.67726161369193, "n": 2863, "same_questions": true, "same_prediction": 85.2}, "ctrl_diverse_s0|syn_test_heldout": {"original": 47.32797764582606, "push_vm": 47.2231924554663, "n": 2863, "same_questions": true, "same_prediction": 86.8}, "ctrl_diverse_s0|tmpl_test_diverse": {"original": 46.89873417721519, "push_vm": 47.025316455696206, "n": 1580, "same_questions": true, "same_prediction": 90.5}, "ctrl_diverse_s1|chartqa_test": {"original": 65.48, "push_vm": 65.16, "n": 2500, "same_questions": true, "same_prediction": 93.4}, "ctrl_diverse_s1|syn_test_fixed": {"original": 45.651414600069856, "push_vm": 46.03562696472232, "n": 2863, "same_questions": true, "same_prediction": 86.5}, "ctrl_diverse_s1|syn_test_diverse": {"original": 47.18826405867971, "push_vm": 46.66433810688089, "n": 2863, "same_questions": true, "same_prediction": 84.5}, "ctrl_diverse_s1|syn_test_heldout": {"original": 47.43276283618582, "push_vm": 47.60740482011875, "n": 2863, "same_questions": true, "same_prediction": 86.1}, "ctrl_diverse_s1|tmpl_test_diverse": {"original": 47.27848101265823, "push_vm": 47.59493670886076, "n": 1580, "same_questions": true, "same_prediction": 91.3}, "ctrl_diverse_s2|chartqa_test": {"original": 65.2, "push_vm": 65.64, "n": 2500, "same_questions": true, "same_prediction": 94.0}, "ctrl_diverse_s2|syn_test_fixed": {"original": 45.686342996856446, "push_vm": 46.000698567935736, "n": 2863, "same_questions": true, "same_prediction": 85.1}, "ctrl_diverse_s2|syn_test_diverse": {"original": 46.838980090813834, "push_vm": 46.90883688438701, "n": 2863, "same_questions": true, "same_prediction": 85.8}, "ctrl_diverse_s2|syn_test_heldout": {"original": 47.2231924554663, "push_vm": 47.36290604261264, "n": 2863, "same_questions": true, "same_prediction": 85.6}, "ctrl_diverse_s2|tmpl_test_diverse": {"original": 46.58227848101266, "push_vm": 47.025316455696206, "n": 1580, "same_questions": true, "same_prediction": 91.8}, "zeroshot_r1024_push|chartqa_test": {"original": 65.24, "push_vm": 65.32, "n": 2500, "same_questions": true, "same_prediction": 94.0}, "zeroshot_r1024_push|syn_test_fixed": {"original": 39.74851554313657, "push_vm": 39.81837233670974, "n": 2863, "same_questions": true, "same_prediction": 90.3}, "zeroshot_r1024_push|syn_test_diverse": {"original": 40.796367446734195, "push_vm": 40.55186866922808, "n": 2863, "same_questions": true, "same_prediction": 90.0}, "zeroshot_r1024_push|syn_test_heldout": {"original": 39.259517988124344, "push_vm": 39.32937478169752, "n": 2863, "same_questions": true, "same_prediction": 90.0}, "zeroshot_r1024_push|tmpl_test_diverse": {"original": 45.063291139240505, "push_vm": 45.12658227848102, "n": 1580, "same_questions": true, "same_prediction": 93.4}}

Worked outputs: {"cot": {"worked_ops": 99.6, "other_ops": 0.5, "errors": {"n": 1473.0, "correct": 972.0, "no_worked": 4.0, "misread": 83.0, "wrong_values": 173.0, "arith_slip": 230.0, "other": 11.0}, "seeds": 1}, "viscot": {"worked_ops": 99.6, "other_ops": 0.5, "errors": {"n": 1473.0, "correct": 1017.0, "no_worked": 5.333333333333333, "misread": 50.333333333333336, "wrong_values": 122.66666666666667, "arith_slip": 269.3333333333333, "other": 8.333333333333334}, "seeds": 3}, "cot44": {"worked_ops": 99.6, "other_ops": 0.7, "errors": {"n": 1473.0, "correct": 951.0, "no_worked": 6.0, "misread": 83.0, "wrong_values": 189.0, "arith_slip": 236.0, "other": 8.0}, "seeds": 1}}
