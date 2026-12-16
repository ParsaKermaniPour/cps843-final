from concurrent.futures import ThreadPoolExecutor

import numpy as np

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
