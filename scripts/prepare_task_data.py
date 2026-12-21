"""Slice the existing placeholder parquet files for ALFWorld or WebShop."""
import argparse
from pathlib import Path
import os


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    args = parser.parse_args()
    args.target_dir.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", 16), ("test", 128)):
        source = args.source_dir / f"{split}.parquet"
        target = args.target_dir / f"{split}.parquet"
        if source.resolve() == target.resolve():
            raise ValueError("Source and target must differ")
        table = pq.read_table(source)
        if table.num_rows < count:
            raise ValueError(f"{source} has fewer than {count} rows")
        subset = table.slice(0, count)
        indices = subset.column("extra_info").combine_chunks().field("index").to_pylist()
        if indices != list(range(count)):
            raise ValueError(f"{source} must contain the first {count} indices in order")
        temporary = target.with_suffix(".parquet.partial")
        pq.write_table(subset, temporary)
        os.replace(temporary, target)
        print(f"{split}: {count} rows -> {target}")


if __name__ == "__main__":
    main()
