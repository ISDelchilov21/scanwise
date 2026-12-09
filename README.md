# scanwise

Scanwise reads a photo of a shop receipt and returns its key fields as JSON:

```json
{
  "company": "OJC MARKETING SDN BHD",
  "date": "15/01/2019",
  "address": "NO 2&4, JALAN BAYU 4, BANDAR SERI ALAM, 81750 MASAI, JOHOR.",
  "total": "193.00"
}
```

It runs entirely on your own computer. No cloud service is used, so receipts never leave the machine.

## How it works

A photo goes through three steps:

1. **Find and flatten the receipt** ([api/src/detection.py](api/src/detection.py)): OpenCV finds the receipt's four corners and straightens it into a flat, top-down image.
2. **Read the text** ([api/src/lines.py](api/src/lines.py)): Tesseract OCR reads the receipt line by line.
3. **Pick out the fields** ([api/src/extract.py](api/src/extract.py)): a small local language model (`qwen3:1.7b` through [Ollama](https://ollama.com)) reads the lines and returns company, date, address and total.

The FastAPI app in [api/](api/) exposes this as one endpoint, `POST /scan`.

## Requirements

- **Python 3.12** and **[uv](https://docs.astral.sh/uv/)**
- **Tesseract OCR**
  - Windows: `winget install --id UB-Mannheim.TesseractOCR`, then add `C:\Program Files\Tesseract-OCR` to your `PATH`
  - macOS: `brew install tesseract`
  - Linux: `sudo apt install tesseract-ocr`
- **Ollama**: install it from [ollama.com](https://ollama.com), then download the model:
  ```
  ollama pull qwen3:1.7b
  ```

## Running the API

```
cd api
uv sync
uv run fastapi dev api.py
```

Open http://127.0.0.1:8000/docs to try `/scan` in the browser, or send a photo from the command line:

```
curl -F "file=@receipt.jpg" http://127.0.0.1:8000/scan
```

Ollama must be running while you use the API.

### Response

`200 OK`:

```json
{
  "fields": {
    "company": "OJC MARKETING SDN BHD",
    "date": "15/01/2019",
    "address": "NO 2&4, JALAN BAYU 4, BANDAR SERI ALAM, 81750 MASAI, JOHOR.",
    "total": "193.00"
  },
  "lines": ["OJC MARKETING SDN BHD", "ROC NO: 538358-H", "..."]
}
```

- `fields`: the four values. A field the model can't find is `null`.
- `lines`: the raw text Tesseract read, top to bottom.

Errors:

| Status | Meaning |
|---|---|
| `400` | The uploaded file is not an image |
| `422` | No file was sent |
| `503` | The fields could not be read, usually because Ollama is not running |

## Measuring accuracy

[api/evaluate.py](api/evaluate.py) sends receipts from the SROIE test set through `/scan` and compares the result with the correct answers.

1. Download the dataset by running [data/receipts_data/data.ipynb](data/receipts_data/data.ipynb). It uses `kagglehub` to fetch [SROIE](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2) into `~/.cache/kagglehub`.
2. From the `api` folder, run:
   ```
   uv run python evaluate.py --limit 30
   ```

`--limit` sets how many receipts to scan (the default is 2). For each field the script prints how many receipts it got right, followed by every miss next to the correct answer. Text fields are compared on letters and digits only, and totals as numbers, so `RM4.00` matches `4.00`.

Some SROIE labels have typos (for example `B1750` instead of the postcode `81750`), so a few "misses" are actually correct readings.

## Limitations

- **Speed:** on a laptop, one scan takes about 10–20 seconds, most of it the language model. The first scan after a few minutes of inactivity takes about 40 seconds longer while Ollama loads the model.
- **Receipt style:** the extraction prompt was written for Malaysian receipts like those in SROIE (`SDN BHD` company names, `RM` totals). Other countries' receipts may need prompt changes.
- **Photo quality:** OCR mistakes carry through to the fields. Blurry photos, creases, or pen marks on the receipt lead to wrong values.

## Project structure

```
scanwise/
├── api/
│   ├── api.py              FastAPI app
│   ├── routes/model.py     POST /scan
│   ├── src/
│   │   ├── detection.py    find and flatten the receipt (OpenCV)
│   │   ├── lines.py        read the text lines (Tesseract)
│   │   └── extract.py      pick out the fields (Ollama)
│   └── evaluate.py         accuracy check on SROIE
└── data/
    ├── receipts_data/      notebook that downloads SROIE
    └── invoice_data/       notebook that downloads an invoice dataset
```

## Dataset

Receipts and labels come from [SROIE](https://arxiv.org/abs/2103.10213), the ICDAR 2019 Competition on Scanned Receipt OCR and Information Extraction.
