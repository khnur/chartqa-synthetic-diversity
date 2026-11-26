# -*- coding: utf-8 -*-
"""Shared pieces for SmolVLM training and evaluation: prompt, scorer, model and data loading."""
import io
import json
import os

import numpy as np
from PIL import Image

MID = os.environ.get("MID", "HuggingFaceTB/SmolVLM-500M-Instruct")
DATA = os.environ.get("DATA", "/content/data")

# the prompt the SmolVLM authors used for ChartQA (VLMEvalKit, vlmeval/vlm/smolvlm.py); used for training too
PROMPT = (
    "<|im_start|>User:<image>For the question below, follow the following instructions:\n"
    "-The answer should contain as few words as possible.\n"
    "-Don’t paraphrase or reformat the text you see in the image.\n"
    "-Answer a binary question with Yes or No.\n"
    "-When asked to give a numerical value, provide a number like 2 instead of Two.\n"
    "-If the final answer has two or more items, provide it in the list format like [1, 2].\n"
    "-When asked to give a ratio, give out the decimal value like 0.25 instead of 1:4.\n"
    "-When asked to give a percentage, give out the whole value like 17 instead of decimal like 0.17%.\n"
    "-Don’t include any units in the answer.\n"
    "-Do not include any full stops at the end of the answer.\n"
    "-Try to include the full label from the graph when asked about an entity.\n"
    "Question: {q}<end_of_utterance>\nAssistant:"
)
LORA_TARGETS = r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
# VIS=1: the same LoRA on the language model, plus the SigLIP vision encoder and the connector projection
LORA_TARGETS_VIS = (r".*(text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
                    r"|vision_model.*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)|connector.*\.proj)$")


def final_answer(text):
    """COT=1 models write a worked calculation ending in 'Answer: X'; score only X."""
    return text.rsplit("Answer:", 1)[1].strip() if "Answer:" in text else text.strip()


# ── relaxed accuracy (Pix2Struct / VLMEvalKit implementation of the ChartQA metric) ──
def _to_float(text):
    try:
        if text.endswith("%"):
            return float(text.rstrip("%")) / 100.0
        return float(text)
    except ValueError:
        return None


def relaxed_correctness(target, prediction, max_relative_change=0.05):
    prediction = prediction.strip().rstrip(".").strip()
    target = target.strip()
    p, t = _to_float(prediction), _to_float(target)
    if p is not None and t:
        return abs(p - t) / abs(t) <= max_relative_change
    return prediction.lower() == target.lower()


def relaxed_synthetic(target, prediction):
    """Same rule, but '%' and thousands separators are ignored on both sides (our own labels)."""
    clean = lambda s: s.strip().rstrip(".").replace("%", "").replace(",", "").strip()
    return relaxed_correctness(clean(target), clean(prediction))


# ── model ──────────────────────────────────────────────────────────────────
def fix_torchao():
    """Colab ships torchao 0.10, which recent peft refuses to import alongside (see the colab skill)."""
    import importlib.util
    import subprocess
    import sys
    if importlib.util.find_spec("torchao") is not None:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def load_processor(longest_edge=None, padding_side="left"):
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(MID)
    if longest_edge:
        proc.image_processor.size = {"longest_edge": int(longest_edge)}
    proc.tokenizer.padding_side = padding_side
    return proc


def load_model(adapter=None, dtype="bfloat16"):
    import torch
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(MID, torch_dtype=getattr(torch, dtype),
                                                        attn_implementation="sdpa").to("cuda")
    if adapter:
        fix_torchao()
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    return model.eval()


# ── data ───────────────────────────────────────────────────────────────────
class ChartQAImages:
    """Decodes ChartQA images on demand from the Hugging Face parquet files (bytes kept, not pixels)."""

    def __init__(self):
        self.cache = {}

    def get(self, file, row):
        if file not in self.cache:
            import pandas as pd
            from huggingface_hub import hf_hub_download
            p = hf_hub_download("ahmed-masry/ChartQA", file, repo_type="dataset")
            self.cache[file] = pd.read_parquet(p, columns=["image"])["image"].tolist()
        cell = self.cache[file][row]
        raw = cell["bytes"] if isinstance(cell, dict) else cell
        return Image.open(io.BytesIO(raw)).convert("RGB")


def chartqa_rows(split):
    return json.load(open(os.path.join(DATA, "chartqa_index.json")))[split]


def syn_rows(name):
    return json.load(open(os.path.join(DATA, "syn", name, "qa.json")))


def syn_image(rec):
    return Image.open(os.path.join(DATA, rec["image"].replace("\\", "/"))).convert("RGB")
