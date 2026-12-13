import cv2 as cv
import kagglehub
import numpy as np
import pandas as pd
from pandas import DataFrame
from pathlib import Path
import re

HANDLE = "sondosaabed/casia-iris-thousand/versions/2"
OUTPUT_DIR = "data"

# Images stored as S5YYYENN.jpg where:
# YYY is the person ID (3 digits)
# E is the eye (L or R)
# NN is the sample number (2 digits)
FILENAME_PATTERN = re.compile(r"S5(\d{3})([LR])(\d{2})\.jpg")

def fetch_data(output_dir=OUTPUT_DIR) -> str:
  ''' Fetches the Kaggle dataset and saves it to the specified output directory. '''
  path = kagglehub.dataset_download(HANDLE, output_dir=output_dir)
  print(f"Data downloaded to: {path}/")
  return path

def load_data(root: str) -> pd.DataFrame:
  ''' Loads the dataset from the specified root directory and returns a DataFrame. '''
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
  ''' Loads an image from the specified path. '''
  return cv.imread(str(path), cv.IMREAD_GRAYSCALE)

def make_folds(df: DataFrame, k_folds=5, seed=None) -> DataFrame:
  ''' Assigns every person to one of k_folds folds; all of a person's images share it. '''
  persons = df["person"].unique()
  np.random.default_rng(seed).shuffle(persons)
  fold_of_person = {person: i % k_folds for i, person in enumerate(persons)}
  return df.assign(fold=df["person"].map(fold_of_person))

def make_pairs(df: DataFrame, n_impostors=200_000, seed=None) -> DataFrame:
  ''' Creates sample pairs based on image identity. Keeps all genuine pairs and samples n_impostors impostor pairs. '''
  a, b = np.triu_indices(len(df), k=1)
  ids, labels = df["identity"].to_numpy(), df.index.to_numpy()
  pairs = DataFrame({"a": labels[a], "b": labels[b], "genuine": ids[a] == ids[b]})

  impostors = pairs[~pairs.genuine].sample(n_impostors, random_state=seed)
  return pd.concat([pairs[pairs.genuine], impostors], ignore_index=True)