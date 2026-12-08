import argparse
import glob
import json
import os
import time

from fastapi.testclient import TestClient

from api import app

ROOT = os.path.expanduser("~/.cache/kagglehub/datasets/urbikn/sroie-datasetv2/versions/4/SROIE2019/test")
FIELDS = ["company", "date", "address", "total"]


def clean(text):
    """Letters and digits only, so "JOHOR." and "Johor" count as the same."""
    return "".join(c for c in (text or "").upper() if c.isalnum())


def number(text):
    """"RM4.00" -> 4.0, so the currency doesn't matter."""
    digits = "".join(c for c in (text or "") if c.isdigit() or c == ".")
    try:
        return float(digits)
    except ValueError:
        return None


def is_same(field, got, want):
    if field == "total":
        return number(got) is not None and number(got) == number(want)
    return clean(got) == clean(want)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2, help="how many test receipts to scan")
    args = parser.parse_args()

    client = TestClient(app)
    images = sorted(glob.glob(f"{ROOT}/img/*.jpg"))[:args.limit]
    correct = dict.fromkeys(FIELDS, 0)
    misses = []
    times = []

    for i, path in enumerate(images, 1):
        name = os.path.splitext(os.path.basename(path))[0]
        with open(f"{ROOT}/entities/{name}.txt", encoding="utf-8") as f:
            truth = json.load(f)

        start = time.time()
        with open(path, "rb") as f:
            response = client.post("/scan", files={"file": (f"{name}.jpg", f, "image/jpeg")})
        times.append(time.time() - start)

        if response.status_code != 200:
            print(f"[{i}/{len(images)}] {name}: error {response.status_code} {response.json()}")
            got = dict.fromkeys(FIELDS)
        else:
            got = response.json()["fields"]

        right = 0
        for field in FIELDS:
            want = truth.get(field, "")
            if is_same(field, got[field], want):
                correct[field] += 1
                right += 1
            else:
                misses.append((name, field, got[field], want))
        print(f"[{i}/{len(images)}] {name}: {right}/4 right, {times[-1]:.1f}s", flush=True)

    print("\nMisses:")
    for name, field, got, want in misses:
        print(f"  {name} {field}\n      got : {got!r}\n      want: {want!r}")

    print(f"\n{len(images)} receipts, {sum(times) / len(times):.1f}s per receipt on average")
    for field in FIELDS:
        print(f"  {field:8s} {correct[field]}/{len(images)}  ({correct[field] / len(images):.0%})")


if __name__ == "__main__":
    main()
