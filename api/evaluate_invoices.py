"""Measure /scan/invoice on the labeled invoices (the CSV files in batch_1).

Run from the api folder:  uv run python evaluate_invoices.py
                          uv run python evaluate_invoices.py --limit 10 --psm 3
Needs Ollama running and Tesseract on PATH.
"""
import argparse
import csv
import glob
import json
import os
import time

from fastapi.testclient import TestClient

from api import app
from routes import model

ROOT = os.path.expanduser(
    "~/.cache/kagglehub/datasets/osamahosamabdellatif/high-quality-invoice-images-for-ocr/versions/3/batch_1/batch_1")
FIELDS = ["invoice_number", "invoice_date", "seller_name", "seller_address",
          "client_name", "client_address", "total"]


def clean(text):
    """Letters and digits only, so line breaks, commas and spaces don't matter."""
    return "".join(c for c in (text or "").upper() if c.isalnum())


def amount(text):
    """"$ 149 105,43", "149 105,43" and "149105.43" all become 149105.43."""
    s = "".join(c for c in (text or "") if c.isdigit() or c in ",.")
    if len(s) > 3 and s[-3] in ",.":  # a comma or dot before the last two digits is the decimal point
        s = s[:-3].replace(",", "").replace(".", "") + "." + s[-2:]
    else:
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def is_same(field, got, want):
    if field == "total":
        return amount(got) is not None and amount(got) == amount(want)
    return clean(got) == clean(want)


def load_labels():
    """[(image path, correct answers), ...] in the order of the CSV files."""
    csv.field_size_limit(10**8)  # the label column is long
    images = {os.path.basename(p): p for p in glob.glob(f"{ROOT}/**/*.jpg", recursive=True)}
    labels = []
    for csv_path in sorted(glob.glob(f"{ROOT}/*.csv")):
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                data = json.loads(row["Json Data"])
                truth = dict(data["invoice"], total=data["subtotal"]["total"])
                if row["File Name"] in images:
                    labels.append((images[row["File Name"]], truth))
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2, help="how many invoices to scan")
    parser.add_argument("--psm", type=int, default=None, help="try another Tesseract mode (3 or 4)")
    args = parser.parse_args()
    if args.psm is not None:
        model.invoice_line_detector.psm = args.psm

    client = TestClient(app)
    labels = load_labels()[:args.limit]
    correct = dict.fromkeys(FIELDS, 0)
    misses = []
    times = []

    for i, (path, truth) in enumerate(labels, 1):
        name = os.path.basename(path)
        start = time.time()
        with open(path, "rb") as f:
            response = client.post("/scan/invoice", files={"file": (name, f, "image/jpeg")})
        times.append(time.time() - start)

        if response.status_code != 200:
            print(f"[{i}/{len(labels)}] {name}: error {response.status_code} {response.json()}")
            got = dict.fromkeys(FIELDS)
        else:
            got = response.json()["fields"]

        right = 0
        for field in FIELDS:
            if is_same(field, got[field], truth[field]):
                correct[field] += 1
                right += 1
            else:
                misses.append((name, field, got[field], truth[field]))
        print(f"[{i}/{len(labels)}] {name}: {right}/{len(FIELDS)} right, {times[-1]:.1f}s", flush=True)

    print("\nMisses:")
    for name, field, got, want in misses:
        print(f"  {name} {field}\n      got : {got!r}\n      want: {want!r}")

    print(f"\n{len(labels)} invoices, psm {model.invoice_line_detector.psm}, "
          f"{sum(times) / len(times):.1f}s per invoice on average")
    for field in FIELDS:
        print(f"  {field:15s} {correct[field]}/{len(labels)}  ({correct[field] / len(labels):.0%})")


if __name__ == "__main__":
    main()
