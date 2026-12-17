"""Check this study folder against its SHA-256 manifest."""
from pathlib import Path
import csv
import hashlib

def main():
    root=Path(__file__).resolve().parent
    with (root/"SHA256SUMS.csv").open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    for row in rows:
        with (root/row["path"]).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch in {row['path']}")
    print(f"Verified {len(rows)} study files.")

if __name__=="__main__":
    main()
