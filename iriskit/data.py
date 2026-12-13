import kagglehub
import pandas as pd
from pathlib import Path
import re

HANDLE = "sondosaabed/casia-iris-thousand/versions/2"
OUTPUT_DIR = "data"

# Images stored as S5YYYENN.jpg where:
# YYY is the person ID (3 digits)
# E is the eye (L or R)
# NN is the sample number (2 digits)
FILENAME_PATTERN = re.compile(r"S5(\d{3})([LR])(\d{2})\.jpg")

def fetch_data(output_dir=OUTPUT_DIR):
  path = kagglehub.dataset_download(HANDLE, output_dir=OUTPUT_DIR)
  print(f"Data downloaded to: {path}/")
  return path

def load_data(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(root).rglob("*.jpg")):
        person, eye, sample = FILENAME_PATTERN.fullmatch(path.name).groups()
        rows.append({
          "path": path,
          "person": int(person),
          "eye": eye,
          "identity": f"{person}_{eye}",
          "sample": int(sample)
        })
    return pd.DataFrame(rows)