"""In-memory UCI CSV scoring for synthetic data."""
import csv
from io import StringIO

import numpy as np
import pandas as pd
from fastapi import HTTPException, Request

MAX_BYTES = 2 * 1024 * 1024


async def read_csv_body(request: Request):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "text/csv":
        raise HTTPException(415, "Upload a UTF-8 CSV.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "CSV exceeds 2 MiB.")
        body.extend(chunk)
    try:
        return body.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Save the CSV as UTF-8.") from None


def score_csv(text, pipe, threshold, spec):
    reader = csv.reader(StringIO(text, newline=""), strict=True)
    categories = {k: {str(x): x for x in choices}
                  for k, choices in spec.items() if choices is not None}
    rows = []
    try:
        header = [s.strip() for s in next(reader, [])]
        if len(header) != len(spec) or set(header) != set(spec):
            raise ValueError("Use each template column exactly once. Remove extra columns.")
        for cells in reader:
            if not cells:
                continue
            if len(rows) >= 500:
                raise ValueError("Upload at most 500 records.")
            label = f"Record {len(rows) + 1}"
            if len(cells) != len(header):
                raise ValueError(f"{label} has the wrong number of columns.")
            row = {}
            for key, cell in zip(header, cells):
                value = cell.strip()
                try:
                    if not value:
                        raise ValueError
                    if key in categories:
                        row[key] = categories[key][value]
                    else:
                        number = float(value)
                        if not 0 <= number <= 1e7 or not number.is_integer():
                            raise ValueError
                        row[key] = int(number)
                except (KeyError, ValueError):
                    raise ValueError(f"{label} has an invalid value for {key}.") from None
            rows.append(row)
    except csv.Error:
        raise ValueError("Malformed CSV. Check quotes and column lengths.") from None
    if not rows:
        raise ValueError("Include at least one record.")
    frame = pd.DataFrame(rows, columns=list(spec)).replace("?", np.nan)
    try:
        scores = np.asarray(pipe.predict_proba(frame))[:, 1]
        if scores.shape != (len(rows),) or not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError
    except Exception:
        raise HTTPException(500, "Batch scoring failed. Check the model and input format.") from None
    return {"threshold": threshold, "results": [
        {"record": i, "probability": float(p), "above_threshold": float(p) >= threshold}
        for i, p in enumerate(scores, 1)
    ]}
