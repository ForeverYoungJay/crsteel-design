#!/usr/bin/env python3
"""Create a mode-resolved static table for pipeline pilots only.

This output is deliberately marked provisional. It must never replace an
author-verified CALPHAD/static master table in publication analyses.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata", required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    excluded = {"ID", "TTTemp", "YS"}
    static_columns = [column for column in frame.columns if column not in excluded]
    rows = []
    resolutions = []
    for identifier, group in frame.groupby("ID", sort=True):
        row = {"ID": identifier}
        for column in static_columns:
            counts = group[column].value_counts(dropna=False)
            if counts.empty:
                raise ValueError(f"No value for ID={identifier}, column={column}")
            if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
                raise ValueError(f"Tied mode for ID={identifier}, column={column}")
            chosen = counts.index[0]
            row[column] = chosen
            if len(counts) > 1:
                resolutions.append(
                    {
                        "ID": identifier,
                        "column": column,
                        "chosen": chosen,
                        "chosen_count": int(counts.iloc[0]),
                        "alternatives": counts.iloc[1:].to_dict(),
                    }
                )
        rows.append(row)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    metadata = {
        "status": "PROVISIONAL_DO_NOT_PUBLISH",
        "strategy": "per-ID strict mode; tied modes rejected",
        "input": str(Path(args.input).resolve()),
        "resolved_cells": len(resolutions),
        "resolutions": resolutions,
    }
    metadata_path = Path(args.metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "resolved_cells": len(resolutions)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

