# -*- coding: utf-8 -*-
"""ChartQA statistics for the Dataset slide: QA pairs by split x chart type x origin,
image sizes, and the tensor shapes SmolVLM's processor actually produces."""
import io, json, os, zipfile
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, HfApi
from PIL import Image
from transformers import AutoProcessor

REPO = "ahmed-masry/ChartQA"
stats = {}

zp = hf_hub_download(REPO, "ChartQA Dataset.zip", repo_type="dataset")
ann = {}
with zipfile.ZipFile(zp) as z:
    for name in z.namelist():
        n = name.replace("\\", "/")
        for split in ("train", "val", "test"):
            if "/%s/annotations/" % split in n and n.endswith(".json"):
                key = os.path.splitext(os.path.basename(n))[0]
                try:
                    ann[(split, key)] = json.loads(z.read(name)).get("type", "unknown")
                except Exception:
                    ann[(split, key)] = "unknown"
stats["annotated_charts_per_split"] = pd.Series([s for s, _ in ann]).value_counts().to_dict()

files = {"train": ["data/train-0000%d-of-00003.parquet" % i for i in range(3)],
         "val": ["data/val-00000-of-00001.parquet"], "test": ["data/test-00000-of-00001.parquet"]}
rows = []
img_sizes = []
for split, fs in files.items():
    for f in fs:
        df = pd.read_parquet(hf_hub_download(REPO, f, repo_type="dataset"), columns=["imgname", "type", "image"]
                             if split == "test" else ["imgname", "type"])
        df["split"] = split
        df["chart_type"] = [ann.get((split, os.path.splitext(n)[0]), "missing") for n in df["imgname"]]
        if split == "test":
            for cell in df["image"].iloc[::10]:
                raw = cell["bytes"] if isinstance(cell, dict) else cell
                img_sizes.append(Image.open(io.BytesIO(raw)).size)
            sample_cell = df["image"].iloc[0]
            df = df.drop(columns=["image"])
        rows.append(df)
qa = pd.concat(rows, ignore_index=True)
qa["is_bar"] = qa["chart_type"].isin(["v_bar", "h_bar"])

stats["qa_per_split"] = qa["split"].value_counts().to_dict()
stats["unique_charts_per_split"] = qa.groupby("split")["imgname"].nunique().to_dict()
stats["qa_by_split_and_charttype"] = {s: g["chart_type"].value_counts().to_dict() for s, g in qa.groupby("split")}
stats["bar_qa_per_split"] = qa[qa["is_bar"]].groupby("split").size().to_dict()
stats["bar_charts_per_split"] = qa[qa["is_bar"]].groupby("split")["imgname"].nunique().to_dict()
stats["bar_qa_by_split_and_origin"] = {s: g["type"].value_counts().to_dict() for s, g in qa[qa["is_bar"]].groupby("split")}
stats["qa_by_split_and_origin"] = {s: g["type"].value_counts().to_dict() for s, g in qa.groupby("split")}

w = np.array([s[0] for s in img_sizes]); h = np.array([s[1] for s in img_sizes])
stats["test_image_size_sample"] = {"n": len(img_sizes), "median_wh": [int(np.median(w)), int(np.median(h))],
                                   "min_wh": [int(w.min()), int(h.min())], "max_wh": [int(w.max()), int(h.max())]}

info = HfApi().dataset_info(REPO, files_metadata=True)
stats["hf_storage_bytes"] = {s.rfilename: s.size for s in info.siblings}

proc = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM-500M-Instruct")
raw = sample_cell["bytes"] if isinstance(sample_cell, dict) else sample_cell
img = Image.open(io.BytesIO(raw)).convert("RGB")
median_img = img.resize((int(np.median(w)), int(np.median(h))))
prompt = "<|im_start|>User:<image>What is the value?<end_of_utterance>\nAssistant:"
img_tok = proc.tokenizer.convert_tokens_to_ids("<image>")
for edge in (2048, 1024):
    proc.image_processor.size = {"longest_edge": edge}
    b = proc(text=[prompt], images=[[median_img]], return_tensors="pt")
    stats["processor_longest_edge_%d" % edge] = {
        "input_image_wh": list(median_img.size),
        "pixel_values_shape": list(b["pixel_values"].shape),
        "image_tokens": int((b["input_ids"] == img_tok).sum()),
        "input_ids_len": int(b["input_ids"].shape[1]),
    }

os.makedirs("/content/out", exist_ok=True)
json.dump(stats, open("/content/out/data_stats.json", "w"), indent=1, default=str)
print(json.dumps(stats, indent=1, default=str))
