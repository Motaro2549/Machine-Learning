"""Read one Low Carbon London half-hourly block from the Kaggle dataset."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data_" / "block_0.csv"
KAGGLE_FILE = (
    "https://www.kaggle.com/api/v1/datasets/download/jeanmidev/"
    "smart-meters-in-london/halfhourly_dataset%2Fhalfhourly_dataset%2Fblock_0.csv"
)


def add_data_arguments(parser):
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to a half-hourly block CSV")
    parser.add_argument("--download", action="store_true", help="Download block_0.csv from Kaggle if needed")
    parser.add_argument("--households", type=int, default=10, help="Number of households to sample")


def download_block(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(KAGGLE_FILE, headers={"User-Agent": "London-Electricity-Classification/1.0"})
    with urlopen(request, timeout=120) as response:
        content = response.read()
    with ZipFile(BytesIO(content)) as archive:
        with archive.open("block_0.csv") as source, path.open("wb") as destination:
            import shutil
            shutil.copyfileobj(source, destination)


def load_data(path=DEFAULT_DATA, download=False):
    path = Path(path)
    if not path.is_file() and download:
        download_block(path)
    if not path.is_file():
        raise FileNotFoundError(f"ไม่พบ {path} ใช้ --download หรือดาวน์โหลด block_0.csv จาก Kaggle")
    data = pd.read_csv(path, usecols=["LCLid", "tstp", "energy(kWh/hh)"], dtype="string")
    data = data.rename(columns={"LCLid": "household", "tstp": "timestamp", "energy(kWh/hh)": "energy"})
    data["household"] = data["household"].str.strip()
    data["timestamp"] = pd.to_datetime(data["timestamp"], format="mixed", errors="coerce")
    data["energy"] = pd.to_numeric(data["energy"].str.strip(), errors="coerce")
    return data


if __name__ == "__main__":
    parser = ArgumentParser()
    add_data_arguments(parser)
    args = parser.parse_args()
    frame = load_data(args.data, args.download)
    print(f"Rows: {len(frame):,}; households: {frame.household.nunique()}")
