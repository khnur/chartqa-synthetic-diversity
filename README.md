# Improving Chart Question Answering through Synthetic Visual Diversity

CSCI 585/785 Computer Vision, Nazarbayev University, Fall 2026 — Team 6:
Nurzhan Kozhamuratov, Assyl Rakhmashev, Dinmukhamet Batmanov, Yeskendir Ybyray.

We fine-tune **SmolVLM-500M-Instruct** with LoRA on real ChartQA bar charts plus synthetic bar charts, and ask whether
drawing the synthetic charts in many visual styles helps the model on styles it has never seen. A large language model,
**Llama-3.1-8B-Instruct**, writes the synthetic tables and rewrites the questions in natural language; every answer is
computed by our code from the table. After instructor feedback we also adapt the image encoder and train the model to
write out its calculations.

| Deliverable | Where |
|---|---|
| Final report (CVPR 2017 template) | [`report/main.pdf`](report/main.pdf); source `report/main.tex`, every number generated from the results |
| Pipeline notebook (data loading, preprocessing, training, validation) | [`Team6_Pipeline.ipynb`](Team6_Pipeline.ipynb) — [open in Colab](https://colab.research.google.com/github/khnur/chartqa-synthetic-diversity/blob/main/Team6_Pipeline.ipynb) |
| Demo notebook (upload a chart, ask a question) | [`demo.ipynb`](demo.ipynb) + `adapter.zip` |
| Final presentation and demo video | `Team6_FinalPresentation_..._Visual_Diversity.pptx`, `Team6_Demo_Video.mp4` |
| All predictions and analysis | `results/` (main study), `results_push/` (follow-up); per-question predictions in each `results_eval.zip` |

## Results (accuracy %, relaxed accuracy)

Main study (mean of 3 seeds; full tables in `results/tables.md`):

| Condition | ChartQA test | Synthetic, fixed styles | Synthetic, familiar styles | Synthetic, held-out styles |
|---|---|---|---|---|
| Zero-shot | 65.2 | 39.7 | 40.8 | 39.3 |
| Real only | 65.0 | 40.3 | 40.9 | 39.3 |
| + Synthetic, fixed styles | 64.9 | 48.2 | 46.7 | 45.9 |
| + Synthetic, diverse styles | 65.3 | 46.1 | 47.2 | 47.3 |
| + Synthetic, diverse styles, template wording | 65.1 | 44.3 | 45.8 | 45.3 |

- Diverse vs fixed styles on held-out styles: +1.4 points (paired bootstrap 95% CI +0.6 to +2.2; still significant with
  seeds resampled and after a Bonferroni correction); on the fixed styles themselves: -2.1 (-2.9 to -1.3). The gain comes
  mainly from questions that require reading the chart.
- A model trained on template questions loses 4.2 points when held-out questions are phrased naturally; the model
  trained on Llama's rewrites changes by at most 1 point.
- ChartQA does not move in any condition, most likely because SmolVLM's training data already contains ChartQA's
  training split.

Follow-up (Colab L4; `results_push/push_tables.md`):

| Model (seeds) | ChartQA test | Held-out styles | Held-out arithmetic | Template-only charts |
|---|---|---|---|---|
| Zero-shot (1) | 65.3 | 39.3 | 10.8 | 45.1 |
| +Diverse styles (3) | 65.4 | 47.4 | 21.5 | 47.2 |
| + image-encoder LoRA (1) | 64.4 | 51.2 | 25.4 | 51.6 |
| + worked calculations (1) | 65.2 | 70.2 | 66.0 | 60.2 |
| + worked calculations, 4x4 micro-batch control (1) | 65.0 | 68.5 | 64.6 | 59.6 |
| + both (3) | 65.1 | 73.0 | 69.0 | 60.8 |
| + both, with a calculator for the written arithmetic (3) | 65.1 | 82.3 | 87.0 | 65.6 |

The combined model is 33.7 points above zero-shot on held-out styles (95% CI +31.8 to +35.6 with seeds resampled), and
43.0 points above with the calculator. An error audit shows that the image-encoder LoRA reduces reading errors and that
most remaining errors are arithmetic slips.

## Pipeline

| Step | File | Runs on | What it does |
|---|---|---|---|
| 1 | `llm_datagen.py` (+ `qa_ops.py`, `chartgen.py`), launched by `_launch_llm.py` | Colab A100 | Llama writes tables; our code picks question operations and computes answers; Llama rewrites the questions; a round-trip check keeps only rewrites that map back to the same operation. Our output is in `llm_data/`. |
| 2 | `data_build.py` (+ `chartgen.py`) | Colab | Renders training charts in fixed and diverse styles and test charts in fixed, diverse and held-out styles (plus the template-only test set); builds the ChartQA bar-chart index. Deterministic seeds. |
| 3 | `train_smol.py` (+ `smol_common.py`) | Colab A100/L4 | LoRA fine-tuning for one condition (`COND`, `SEED`; `VIS=1` adds the image encoder, `COT=1` worked calculations). |
| 4 | `choose_lr.py` | Colab | Picks the learning rate on validation data only, after a 300-step sweep. |
| 5 | `eval_smol.py` | Colab | Relaxed accuracy on ChartQA test and the synthetic test sets. |
| 6 | `analyze.py`, `analyze_push.py` | laptop | Seed-averaged accuracy, paired bootstrap CIs over charts, breakdowns, wording test, calculator and error audit. |
| 7 | `make_report_assets.py`, `make_dataset_assets.py`, `make_extra_figs.py` | laptop | Write `report/*numbers.tex` (every number in the report), the LaTeX tables and figures. |

GPU jobs run back to back through `run_queue.py`, which reads `jobs.json` (main study) or `jobs_push.json` (follow-up)
with the exact settings of every job, skips finished jobs and can be restarted. The other `_*.py` files are small helpers
we used to launch and watch the queue from the Colab command line.

## Reproducing

1. Colab (A100 or L4): upload the code, `llm_data/` and `jobs.json` to `/content`. Copy `llm_data/{train,val,test}.json`
   to `/content/llm/` (the exact data we used) or regenerate it with `python _launch_llm.py` (about 75 min). Then run
   `python _launch_queue.py`: data building, the learning-rate sweep, the 12 main runs and all evaluations run in order
   (about 10 GPU hours on an A100). The settings live in `jobs.json` (RES=1024, N_REAL=N_SYN=7500, LR=auto); the
   scripts' own defaults are not the paper's settings. The follow-up runs use `jobs_push.json` and `_push_setup.py`.
2. Laptop: put the downloaded `results_eval.zip` files in `results/` and `results_push/`, then
   ```
   python analyze.py
   python analyze_push.py
   python -c "import make_report_assets as m; m.numbers()"
   python make_dataset_assets.py
   python -X utf8 make_extra_figs.py
   cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main
   ```
   (`python make_report_assets.py` would also re-render `fig_styles.png` and `fig_examples.png`, which can come out
   slightly differently with other font installations.)

`Team6_Pipeline.ipynb` walks through the same pipeline end to end at a small scale on a free Colab T4, with every
cell marked as our code, adapted code or library use, and then loads the full-scale results.

## Demo

1. Open `demo.ipynb` in Google Colab; Runtime > Change runtime type > T4 GPU.
2. Upload `adapter.zip` (our diverse-style adapter, seed 0) with the file panel.
3. Runtime > Run all; open the link printed by the last cell.
4. Upload a bar chart and type a question; the page shows the original model's and our model's answers side by side.

## License and attribution

- Our code: MIT (`LICENSE`).
- **Built with Llama.** The synthetic data was generated with Llama-3.1-8B-Instruct under the Llama 3.1 Community
  License; the adapter in `adapter.zip` was trained on it and is named "Llama-ChartStyle-SmolVLM-500M-LoRA". See `NOTICE`.
- Base model: HuggingFaceTB/SmolVLM-500M-Instruct (Apache-2.0).
- Real data: ChartQA (`ahmed-masry/ChartQA` on Hugging Face), downloaded at run time; chart images are not included.
- The prompt and scorer follow the SmolVLM authors' VLMEvalKit setup and the Pix2Struct relaxed-accuracy implementation.
