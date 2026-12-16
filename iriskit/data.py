import re
from pathlib import Path

import cv2 as cv
import kagglehub
import numpy as np
import pandas as pd

HANDLE = "sondosaabed/casia-iris-thousand/versions/2"
OUTPUT_DIR = "data"

# Images stored as S5YYYENN.jpg where:
# YYY is the person ID (3 digits)
# E is the eye (L or R)
# NN is the sample number (2 digits)
FILENAME_PATTERN = re.compile(r"S5(\d{3})([LR])(\d{2})\.jpg")

def fetch_data(output_dir=OUTPUT_DIR) -> str:
  ''' Downloads the dataset (once) and returns the folder it is in. '''
  path = kagglehub.dataset_download(HANDLE, output_dir=output_dir)
  print(f"Data downloaded to: {path}/")
  return path

def load_data(root: str) -> pd.DataFrame:
  ''' Returns one row per image: its path, person, eye, identity and sample number. '''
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

def load_image(path: Path) -> np.ndarray:
  ''' Returns the image in grayscale. '''
  return cv.imread(str(path), cv.IMREAD_GRAYSCALE)

def make_folds(persons: pd.Series, k_folds=5, seed=None) -> pd.Series:
  ''' Returns a fold number for each row. All of a person's images are in the same fold. '''
  unique = persons.unique()
  np.random.default_rng(seed).shuffle(unique)
  return persons.map({person: i % k_folds for i, person in enumerate(unique)})

def make_pairs(df: pd.DataFrame, n_impostors=200_000, seed=None) -> pd.DataFrame:
  ''' Returns every genuine pair (same eye) and a random sample of impostor pairs (different eyes). '''
  a, b = np.triu_indices(len(df), k=1)
  ids, labels = df["identity"].to_numpy(), df.index.to_numpy()
  pairs = pd.DataFrame({"a": labels[a], "b": labels[b], "genuine": ids[a] == ids[b]})

  impostors = pairs[~pairs.genuine].sample(n_impostors, random_state=seed)
  return pd.concat([pairs[pairs.genuine], impostors], ignore_index=True)
