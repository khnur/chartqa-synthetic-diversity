# -*- coding: utf-8 -*-
"""Pick the learning rate on validation data only (rule fixed before the main runs):
the rate with the best mean of ChartQA-val (bar) and synthetic-val accuracy. Writes /content/chosen_lr.txt."""
import glob
import json
import os

scores = {}
for d in glob.glob("/content/eval/lr1024_*"):
    lr = d.rsplit("_", 1)[1]
    s = [json.load(open(os.path.join(d, n + ".summary.json")))["acc"] for n in ("chartqa_val", "syn_val_diverse")
         if os.path.exists(os.path.join(d, n + ".summary.json"))]
    if len(s) == 2:
        scores[lr] = sum(s) / 2
best = max(scores, key=scores.get)
open("/content/chosen_lr.txt", "w").write(best)
json.dump(dict(scores=scores, chosen=best), open("/content/eval/lr_choice.json", "w"), indent=1)
print("validation scores:", scores, "-> chosen", best)
