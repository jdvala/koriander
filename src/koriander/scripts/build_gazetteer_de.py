import argparse
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import duckdb

from koriander.settings import settings

GEONAMES_DE_URL = "https://download.geonames.org/export/zip/DE.zip"


def download_geonames_de(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "DE.zip"
    txt_path = raw_dir / "DE.txt"

    if not zip_path.exists():
        print(f"Downloading {GEONAMES_DE_URL} -> {zip_path} ...")
        urlretrieve(GEONAMES_DE_URL, zip_path)
    else:
        print(f"Using cached {zip_path}")

    if not txt_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extract("DE.txt", path=raw_dir)

    return txt_path


def load_geonames_de(con: duckdb.DuckDBPyConnection, txt_path: Path) -> None:
    con.execute(
        r"""
        CREATE OR REPLACE TABLE postal_codes AS
        SELECT DISTINCT
            TRIM(c1)         AS postal_code,
            TRIM(c2)         AS city,
            TRIM(c3)         AS state,
            TRIM(c4)         AS state_code,
            TRIM(c7)         AS county,
            LOWER(TRIM(c2))  AS city_norm,
            TRY_CAST(c9 AS DOUBLE)  AS latitude,
            TRY_CAST(c10 AS DOUBLE) AS longitude
        FROM read_csv(
            ?,
            delim = '\t',
            header = false,
            quote = '',
            auto_detect = false,
            columns = {
                'c0': 'VARCHAR', 'c1': 'VARCHAR', 'c2': 'VARCHAR',
                'c3': 'VARCHAR', 'c4': 'VARCHAR', 'c5': 'VARCHAR',
                'c6': 'VARCHAR', 'c7': 'VARCHAR', 'c8': 'VARCHAR',
                'c9': 'VARCHAR', 'c10': 'VARCHAR', 'c11': 'VARCHAR'
            }
        )
        WHERE c0 = 'DE' AND regexp_matches(TRIM(c1), '^\d{5}$');
        """,
        [str(txt_path)],
    )
    con.execute("CREATE INDEX idx_de_plz ON postal_codes (postal_code);")
    con.execute("CREATE INDEX idx_de_city ON postal_codes (city_norm);")

    row = con.execute("SELECT COUNT(*) FROM postal_codes;").fetchone()
    count = row[0] if row is not None else 0
    print(f"Loaded {count:,} German PLZ -> Ort rows into postal_codes.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build lightweight German DuckDB gazetteer.")
    parser.add_argument("--db", type=Path, default=settings.gazetteer_db_path)
    parser.add_argument("--raw-dir", type=Path, default=settings.raw_data_dir)
    args = parser.parse_args()

    txt_path = download_geonames_de(args.raw_dir)
    args.db.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(args.db))
    try:
        load_geonames_de(con, txt_path)
    finally:
        con.close()

    print(f"Done. Gazetteer saved to {args.db}")


if __name__ == "__main__":
    main()
