# Multimodal transfer learning for price prediction

End-to-end project: **build a multimodal (text + image) regression model** for product prices, **pre-train on a public Hugging Face dataset**, then **fine-tune on a custom marketplace dataset** derived from WhatsApp exports (LLM-assisted extraction and validation). This repo contains the **modeling notebook** and the **data pipeline**; raw chats, images, and the built `dataset_final/` artifact are **not** committed (size and privacy).

## What’s in this repository

| Path | Purpose |
|------|---------|
| [`notebooks/FinalPricing.ipynb`](notebooks/FinalPricing.ipynb) | Train/evaluate BERT + ViT with a regression head on streaming HF data; fine-tune on your local CSV + images. |
| [`data_pipeline/`](data_pipeline/) | Extract structured listings from WhatsApp + PDFs (OpenAI API), download linked docs, merge and validate images, write `dataset_final/`. |

**Stack (notebook):** Hugging Face `datasets`, `transformers` (TF-BERT, TF-ViT, PyTorch checkpoints loaded in TF), TensorFlow/Keras, scikit-learn metrics.

**Stack (pipeline):** OpenAI API, PyMuPDF, pdfplumber, pandas.

## Repository layout

```
notebooks/
  FinalPricing.ipynb
data_pipeline/
  market_extractor.py      # WhatsApp + PDF → structured JSON
  download_docs.py         # Fetch linked PDFs/docs from the chat export
  build_final_dataset.py   # Merge, dedupe, copy images, validate → dataset_final/
  requirements.txt         # Pipeline dependencies only
requirements-notebook.txt  # Optional: notebook / modeling environment
```

## Modeling notebook (`notebooks/FinalPricing.ipynb`)

1. **Public data:** Stream `philschmid/amazon-product-descriptions-vlm`, filter rows with usable prices, use **log-price** as the target.
2. **Model:** Pooled BERT + ViT embeddings, concatenated → dense **regression head**; encoders start frozen, then optional fine-tuning configuration in-notebook.
3. **Metrics:** Loss on log-scale, plus **R²**, **MAPE** (as implemented in the notebook).
4. **Custom data:** Fine-tune using a CSV with `description`, `price`, and `image_ref`, with images on disk. The notebook currently uses **Google Colab paths** for the local dataset; for a local clone, point `LOCAL_CSV` and `IMAGE_BASE` to your `data_pipeline/dataset_final/` paths after running the pipeline.

**Environment:** After `pip install -r requirements-notebook.txt` (or your own pinned env), open the notebook in Jupyter or run on Colab and align paths to your machine.

## Data pipeline (`data_pipeline/`)

Run from **`data_pipeline/`** with `OPENAI_API_KEY` set.

1. **`market_extractor.py`** — Two-pass extraction: (1) text/structured parse of WhatsApp and PDFs; (2) multimodal pass to pick the best image per listing. Writes JSON under `output/` (e.g. `whatsapp_items.json`, `pdf_items.json`).
2. **`download_docs.py`** — Downloads linked documents mentioned in the export into `output/downloaded_docs/`. Use `--chat path/to/_chat.txt` if your export folder name differs from the default.
3. **`build_final_dataset.py`** — Combines JSON sources, cleans and deduplicates, copies images into **`dataset_final/images/`**, optional vision-LM validation of image–description match, emits **`dataset_final/dataset.csv`**. Pass `--media-dir` if your WhatsApp media folder path differs from the default.

Install pipeline deps:

```bash
cd data_pipeline
pip install -r requirements.txt
```

Example extraction (adjust paths to your WhatsApp export folder and filenames):

```bash
export OPENAI_API_KEY="your-key"
python market_extractor.py whatsapp \
  --chat "path/to/_chat.txt" \
  --media_dir "path/to/WhatsApp media folder" \
  --out "output/whatsapp_items.json"
```

Then run `python download_docs.py` if needed, and `python build_final_dataset.py`.

## Data privacy

Do not commit raw WhatsApp exports, photos, or personally identifiable content. Keep `output/` and `dataset_final/` local or use private storage; they are listed in `.gitignore` when produced under `data_pipeline/`.
