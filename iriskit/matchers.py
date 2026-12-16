from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from tqdm.auto import tqdm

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

def compare_codes(codes, masks, pairs, max_shift=16, label=None) -> np.ndarray:
  ''' Returns the Hamming distance of each pair, at the sideways shift (head tilt) where they fit best. Shows a progress bar if given a label. '''
  images, positions = np.unique(pairs[["a", "b"]], return_inverse=True)
  a, b = positions.reshape(-1, 2).T
  codes, masks = codes[images], np.repeat(masks[images][:, None], 2, axis=1)
  packed_codes, packed_masks = pack_bits(codes), pack_bits(masks)

  best = np.ones(len(pairs))
  batches = np.array_split(np.arange(len(pairs)), len(pairs) // 20 + 1)
  with ThreadPoolExecutor() as threads:
    for shift in tqdm(range(-max_shift, max_shift + 1, 2), desc=label, disable=label is None):
      shifted_codes = pack_bits(np.roll(codes, shift, axis=-1))
      shifted_masks = pack_bits(np.roll(masks, shift, axis=-1))
      distances = threads.map(lambda i: hamming_distance(
        packed_codes[a[i]], packed_masks[a[i]], shifted_codes[b[i]], shifted_masks[b[i]]), batches)
      best = np.minimum(best, np.concatenate(list(distances)))
  return best

# ---- SIFT + RANSAC ----

LOWE_RATIO = 0.75
RANSAC_REPROJ_THRESH = 5.0

SIFT_PARAMS = dict(nfeatures=0, nOctaveLayers=3, contrastThreshold=0.01, edgeThreshold=10, sigma=1.6)
FLANN_INDEX_KDTREE = 1
FLANN_INDEX_PARAMS = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
FLANN_SEARCH_PARAMS = dict(checks=50)

sift = cv.SIFT_create(**SIFT_PARAMS)
matcher = cv.FlannBasedMatcher(FLANN_INDEX_PARAMS, FLANN_SEARCH_PARAMS)

def extract_features(image: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
  ''' Finds SIFT features in a grayscale image '''
  keypoints, descriptors = sift.detectAndCompute(image, mask)
  points = np.float32([keypoint.pt for keypoint in keypoints]).reshape(-1, 2)
  if descriptors is None:
    descriptors = np.empty((0, 128))
  return points, descriptors.astype(np.uint8)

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

def match_sift(strips, masks, pairs) -> np.ndarray:
  ''' Returns two counts for each pair: its good matches, and how many of those RANSAC kept. '''
  with ThreadPoolExecutor() as threads:
    features = list(tqdm(threads.map(extract_features, strips, masks.astype(np.uint8)), total=len(strips), desc="Finding features"))
    counts = threads.map(count_inliers, [features[a] for a in pairs.a], [features[b] for b in pairs.b])
    return np.array(list(tqdm(counts, total=len(pairs), desc="Matching pairs")))
