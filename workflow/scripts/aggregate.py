"""Collect per-sample summaries without assuming identical record keys."""

import json
from pathlib import Path

import polars as pl


def main(
    input_paths: list[Path],
    output_path: Path,
    added_columns: dict | None = None,
    ignore_keys: list[str] | None = None,
):
    """Collect records, filtering input keys and adding columns in input order."""
    records = []
    for index, path in enumerate(input_paths):
        source = json.loads(Path(path).read_text())
        source["file"] = str(path)
        source = {
            key: value
            for key, value in source.items()
            if key not in (ignore_keys or [])
        }
        # Filtering applies only to source fields, so an ignored field can be
        # replaced explicitly by an added column, as in the original interface.
        record = {key: values[index] for key, values in (added_columns or {}).items()}
        overlap = record.keys() & source.keys()
        if overlap:
            raise ValueError(
                f"Added columns already exist in input: {sorted(overlap)}; "
                "include them in ignore_keys to replace them"
            )
        record.update(source)
        records.append(record)
    # Preserve the union of keys, including fields absent from the first sample.
    columns = list(dict.fromkeys(key for record in records for key in record))
    pl.from_dicts(records, schema=columns, infer_schema_length=None).write_csv(
        output_path
    )


if __name__ == "__main__":
    from snakemake.script import snakemake

    main(
        snakemake.input,
        snakemake.output[0],
        snakemake.params.get("add_columns", None),
        snakemake.params.get("ignore_columns", None),
    )
