import hashlib
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
from pandas import DataFrame
from tqdm.auto import tqdm

from iriskit.data import load_image
from iriskit.segment import segment_image, find_circle, visible_iris, unwrap_iris

# ---- Log-Gabor iris codes ----

def log_gabor_filter(width, wavelength=16, sigma_ratio=0.35) -> np.ndarray:
  ''' Returns the weight (0 to 1) that a 1D Log-Gabor filter gives to each frequency of a row of pixels. '''
  frequency = np.fft.fftfreq(width)
  positive = frequency > 0

  weights = np.zeros(width)
  weights[positive] = np.exp(-(np.log(frequency[positive] * wavelength) / np.log(sigma_ratio)) ** 2 / 2)
  return weights

def encode_iris(strip, mask, wavelength=16, sigma_ratio=0.35) -> np.ndarray:
  ''' Returns the iris code of a strip: 2 bits per pixel, as a (2, height, width) boolean array. '''
  filled = np.where(mask, strip, strip[mask].mean())
  weights = log_gabor_filter(strip.shape[1], wavelength, sigma_ratio)
  filtered = np.fft.ifft(np.fft.fft(filled, axis=1) * weights, axis=1)
  return np.stack([filtered.real > 0, filtered.imag > 0])

def pack_bits(bits) -> np.ndarray:
  ''' Returns each image's bits packed into 64-bit numbers, which are much faster to compare. '''
  return np.packbits(bits.reshape(len(bits), -1), axis=1).view(np.uint64)

def hamming_distance(codes_a, masks_a, codes_b, masks_b) -> np.ndarray:
  ''' Returns the share of visible bits that disagree, for each row of packed codes. '''
  visible = masks_a & masks_b
  disagree = (codes_a ^ codes_b) & visible
  n_visible = np.bitwise_count(visible).sum(axis=1)
  n_disagree = np.bitwise_count(disagree).sum(axis=1)
  return np.where(n_visible > 0, n_disagree / np.maximum(n_visible, 1), 1)

def compare_codes(codes, masks, pairs, max_shift=16) -> np.ndarray:
  ''' Returns the Hamming distance of each pair, at the sideways shift (head tilt) where they fit best. '''
  images, positions = np.unique(pairs[["a", "b"]], return_inverse=True)
  a, b = positions.reshape(-1, 2).T
  codes, masks = codes[images], np.repeat(masks[images][:, None], 2, axis=1)
  packed_codes, packed_masks = pack_bits(codes), pack_bits(masks)

  best = np.ones(len(pairs))
  batches = np.array_split(np.arange(len(pairs)), len(pairs) // 200 + 1)
  with ThreadPoolExecutor() as threads:
    for shift in range(-max_shift, max_shift + 1, 2):
      shifted_codes = pack_bits(np.roll(codes, shift, axis=-1))
      shifted_masks = pack_bits(np.roll(masks, shift, axis=-1))
      distances = threads.map(lambda i: hamming_distance(
        packed_codes[a[i]], packed_masks[a[i]], shifted_codes[b[i]], shifted_masks[b[i]]), batches)
      best = np.minimum(best, np.concatenate(list(distances)))
  return best

# ---- SIFT + RANSAC ----

LOWE_RATIO = 0.75
RANSAC_REPROJ_THRESH = 5.0
# Threshold of inliers ratio thats used to determine if a pair of images is a match
RATIO_THRESH = 0.3
# Minimum number of inliers in total
MIN_MATCH_NUM = 10

# Multithreadings / Cache
N_THREADS = os.cpu_count()
CACHE_DIR = "cache"

MODES = ("none", "masking", "mask_and_unwrap")

SIFT_PARAMS = dict(nfeatures=0, nOctaveLayers=3, contrastThreshold=0.01, edgeThreshold=10, sigma=1.6)
FLANN_INDEX_KDTREE = 1
FLANN_INDEX_PARAMS = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
FLANN_SEARCH_PARAMS = dict(checks=50)

sift = cv.SIFT_create(**SIFT_PARAMS)
matcher = cv.FlannBasedMatcher(FLANN_INDEX_PARAMS, FLANN_SEARCH_PARAMS)

def cached(name: str, params, compute, cache_dir=CACHE_DIR):
  '''Caches the result of a computation to disk using a hash of the parameters'''
  key = hashlib.sha256(pickle.dumps(params)).hexdigest()[:16]
  path = Path(cache_dir) / f"{name}_{key}.pkl"
  if path.exists():
    print(f"Loading cached {name} from {path}")
    with open(path, "rb") as file:
      return pickle.load(file)

  result = compute()
  path.parent.mkdir(parents=True, exist_ok=True)
  temp_path = path.with_suffix(".tmp")
  with open(temp_path, "wb") as file:
    pickle.dump(result, file)
  temp_path.replace(path)
  return result

def prepare_image(image: np.ndarray, segmenter, mode="none") -> tuple[np.ndarray, np.ndarray | None]:
  ''' Returns the image SIFT should look at, and mask of where it can find keypoints (None = anywhere) '''
  if mode == "none":
    return image, None

  masks = segment_image(segmenter, image)
  visible = visible_iris(masks, image).astype(np.uint8)
  if mode == "masking":
    return image, visible

  if not masks["pupil"].any() or not masks["iris"].any():
    return image, np.zeros_like(visible)
  pupil = find_circle(masks["pupil"])
  iris = find_circle(masks["iris"] | masks["pupil"])
  return unwrap_iris(image, pupil, iris), unwrap_iris(visible, pupil, iris)

def extract_features(image: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
  ''' Finds SIFT features in a grayscale image '''
  keypoints, descriptors = sift.detectAndCompute(image, mask)
  points = np.float32([keypoint.pt for keypoint in keypoints]).reshape(-1, 2)
  if descriptors is None:
    descriptors = np.empty((0, 128))
  return points, descriptors.astype(np.uint8)

def load_features(path, segmenter, mode="none") -> tuple[np.ndarray, np.ndarray]:
  image, mask = prepare_image(load_image(path), segmenter, mode)
  return extract_features(image, mask)

def count_inliers(features_a: tuple, features_b: tuple) -> tuple[int, int]:
  ''' Matches the SIFT features of two images. Returns (# of good matches, RANSAC inliers). '''
  points_a, descriptors_a = features_a
  points_b, descriptors_b = features_b
  if len(descriptors_a) == 0 or len(descriptors_b) < 2:
    return 0, 0

  # Lowe's ratio test
  knn_matches = matcher.knnMatch(descriptors_a.astype(np.float32), descriptors_b.astype(np.float32), k=2)
  good = [best for best, second in knn_matches if best.distance < LOWE_RATIO * second.distance]
  if len(good) < 4:  # findHomography needs at least 4 point pairs
    return len(good), 0

  # Find the homography most matches agree with; those matches are the inliers
  matched_a = points_a[[match.queryIdx for match in good]]
  matched_b = points_b[[match.trainIdx for match in good]]
  _, inlier_mask = cv.findHomography(matched_a, matched_b, cv.RANSAC, RANSAC_REPROJ_THRESH)
  if inlier_mask is None:
    return len(good), 0
  return len(good), int(inlier_mask.sum())

def compute_features(image_paths: list[str], segmenter, mode="none", n_threads=N_THREADS) -> list[tuple]:
  ''' Finds the SIFT features of every image, in parallel. '''
  with ThreadPoolExecutor(n_threads) as executor:
    all_features = executor.map(lambda path: load_features(path, segmenter, mode), image_paths)
    return list(tqdm(all_features, total=len(image_paths), desc=f"SIFT features ({mode})"))

def compute_inlier_counts(features_a: list[tuple], features_b: list[tuple], n_threads=N_THREADS) -> np.ndarray:
  ''' Matches every pair of features, in parallel. Returns one (good matches, inliers) row per pair. '''
  with ThreadPoolExecutor(n_threads) as executor:
    counts = executor.map(count_inliers, features_a, features_b)
    return np.array(list(tqdm(counts, total=len(features_a), desc="Matching pairs")))

def classify_pairs(results: DataFrame, ratio_thresh=RATIO_THRESH, min_match_num=MIN_MATCH_NUM) -> DataFrame:
  ''' Sets "match" to True (same eye) or False (impostor) from the inlier counts. Cheap, so thresholds can be re-tuned without re-running SIFT. '''
  is_match = (results["inlier_ratio"] > ratio_thresh) & (results["inliers"] > min_match_num)
  return results.assign(match=is_match)

def sift_ransac_match(folds: DataFrame, pairs: dict[int, DataFrame], segmenter, mode ="none", ratio_thresh=RATIO_THRESH,
                      min_match_num=MIN_MATCH_NUM, n_threads=N_THREADS, cache_dir=CACHE_DIR) -> DataFrame:
  ''' Runs SIFT + RANSAC on every pair of every fold. No training is needed, so all folds are combined into one DataFrame.
      Returns the pairs with columns fold, good_matches, inliers, inlier_ratio and match (True = match, False = impostor)'''
  results = pd.concat([fold_pairs.assign(fold=fold) for fold, fold_pairs in pairs.items()], ignore_index=True)
  paths_a = folds.path[results["a"]].astype(str).tolist()
  paths_b = folds.path[results["b"]].astype(str).tolist()

  def run_matching():
    # Compute each image's features once, since an image appears in many pairs
    image_paths = sorted(set(paths_a) | set(paths_b))
    all_features = cached(f"sift_features_{mode}", (SIFT_PARAMS, mode, image_paths),
                          lambda: compute_features(image_paths, segmenter, mode, n_threads), cache_dir)
    features = dict(zip(image_paths, all_features))
    return compute_inlier_counts([features[path] for path in paths_a], [features[path] for path in paths_b], n_threads)

  match_params = (SIFT_PARAMS, mode, FLANN_INDEX_PARAMS, FLANN_SEARCH_PARAMS, LOWE_RATIO, RANSAC_REPROJ_THRESH, paths_a, paths_b)
  counts = cached(f"sift_ransac_counts_{mode}", match_params, run_matching, cache_dir)

  results = results.assign(good_matches=counts[:, 0], inliers=counts[:, 1])
  results["inlier_ratio"] = (results["inliers"] / results["good_matches"]).fillna(0)
  return classify_pairs(results, ratio_thresh, min_match_num)
