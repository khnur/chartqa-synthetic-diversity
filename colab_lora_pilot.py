# -*- coding: utf-8 -*-
"""Pilot from the proposal: LoRA memory and throughput for SmolVLM-500M-Instruct on one Colab GPU,
vision encoder frozen, at two image resolutions. Trains a few steps on synthetic charts."""
import gc, json, os, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=False)
# Colab ships torchao 0.10, which recent peft refuses to import alongside
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
for name in ("model", "keep", "proc"):
    globals().pop(name, None)
gc.collect()

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoProcessor
try:
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:
    from transformers import AutoModelForVision2Seq as AutoVLM

MID = "HuggingFaceTB/SmolVLM-500M-Instruct"
import glob
records = json.load(open(sorted(glob.glob("/content/syn_*/qa.json"))[0]))   # any synthetic split will do
STEPS, WARM = 14, 4
pilot = {"gpu": torch.cuda.get_device_name(0), "steps_timed": STEPS - WARM}

for edge, BATCH in ((1024, 4), (2048, 4), (2048, 1)):
  key = "longest_edge_%d_batch_%d" % (edge, BATCH)
  try:
      gc.collect(); torch.cuda.empty_cache()   # frees a previous OOM's tensors once its traceback is gone
      proc = AutoProcessor.from_pretrained(MID)
      proc.image_processor.size = {"longest_edge": edge}
      img_tok = proc.tokenizer.convert_tokens_to_ids("<image>")

      def collate(exs):
          texts, imgs = [], []
          for r in exs:
              msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["question"]}]},
                      {"role": "assistant", "content": [{"type": "text", "text": r["answer"]}]}]
              texts.append(proc.apply_chat_template(msgs, add_generation_prompt=False).strip())
              imgs.append([Image.open(r["image"]).convert("RGB")])
          b = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
          labels = b["input_ids"].clone()
          labels[labels == proc.tokenizer.pad_token_id] = -100
          labels[labels == img_tok] = -100
          b["labels"] = labels
          return b

      model = AutoVLM.from_pretrained(MID, torch_dtype=torch.float32).cuda()
      total = sum(p.numel() for p in model.parameters())
      cfg = LoraConfig(r=8, lora_alpha=8, lora_dropout=0.1,
                       target_modules=r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
      model = get_peft_model(model, cfg)
      trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
      vision_trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "vision" in n)
      opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
      scaler = torch.amp.GradScaler()
      model.train()
      torch.cuda.reset_peak_memory_stats()
      losses, t_start = [], None
      for step in range(STEPS):
          if step == WARM:
              torch.cuda.synchronize(); t_start = time.time()
          batch = collate(records[step * BATCH:(step + 1) * BATCH]).to("cuda")
          with torch.autocast("cuda", dtype=torch.float16):
              loss = model(**batch).loss
          scaler.scale(loss).backward()
          scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
          losses.append(round(float(loss), 4))
      torch.cuda.synchronize()
      sps = (time.time() - t_start) / (STEPS - WARM)
      pilot[key] = dict(batch_size=BATCH, **{
          "total_params_M": round(total / 1e6, 1), "trainable_lora_params_M": round(trainable / 1e6, 2),
          "trainable_pct": round(100 * trainable / total, 2), "vision_trainable_params": vision_trainable,
          "image_tokens_per_sample": int((batch["input_ids"][0] == img_tok).sum()),
          "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
          "sec_per_step": round(sps, 2), "samples_per_sec": round(BATCH / sps, 2),
          "est_minutes_10k_samples_1_epoch": round(10000 / (BATCH / sps) / 60, 1),
          "losses": losses,
      })
      print(key, json.dumps(pilot[key]), flush=True)
      del model, opt, scaler
      gc.collect(); torch.cuda.empty_cache()

  except torch.OutOfMemoryError:
      pilot[key] = {"batch_size": BATCH, "oom": True}
      print(key, "CUDA OOM", flush=True)
      model = opt = scaler = batch = loss = None
      gc.collect(); torch.cuda.empty_cache()
  os.makedirs("/content/out", exist_ok=True)
  json.dump(pilot, open("/content/out/lora_pilot.json", "w"), indent=1)
