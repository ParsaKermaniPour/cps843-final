from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import pandas as pd
import torch
from torchvision.models import resnet18, ResNet18_Weights
from tqdm.auto import tqdm

from iriskit.segment import MEAN, STD, OUTPUT_DIR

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

def count_inliers(features_a: tuple, features_b: tuple, ratio=LOWE_RATIO, threshold=RANSAC_REPROJ_THRESH) -> tuple[int, int]:
  ''' Matches the SIFT features of two images. Returns (# of good matches, RANSAC inliers). '''
  points_a, descriptors_a = features_a
  points_b, descriptors_b = features_b
  if len(descriptors_a) == 0 or len(descriptors_b) < 2:
    return 0, 0

  # Lowe's ratio test
  knn_matches = matcher.knnMatch(descriptors_a.astype(np.float32), descriptors_b.astype(np.float32), k=2)
  good = [best for best, second in knn_matches if best.distance < ratio * second.distance]
  if len(good) < 4:  # findHomography needs at least 4 point pairs
    return len(good), 0

  # Find the homography most matches agree with; those matches are the inliers
  matched_a = points_a[[match.queryIdx for match in good]]
  matched_b = points_b[[match.trainIdx for match in good]]
  _, inlier_mask = cv.findHomography(matched_a, matched_b, cv.RANSAC, threshold)
  if inlier_mask is None:
    return len(good), 0
  return len(good), int(inlier_mask.sum())

def match_sift(strips, masks, pairs, ratio=LOWE_RATIO, threshold=RANSAC_REPROJ_THRESH) -> np.ndarray:
  ''' Returns two counts for each pair: its good matches, and how many of those RANSAC kept. '''
  with ThreadPoolExecutor() as threads:
    features = list(tqdm(threads.map(extract_features, strips, masks.astype(np.uint8)), total=len(strips), desc="Finding features"))
    counts = threads.map(lambda a, b: count_inliers(features[a], features[b], ratio, threshold), pairs.a, pairs.b)
    return np.array(list(tqdm(counts, total=len(pairs), desc="Matching pairs")))

# ---- ResNet18 + ArcFace ----

def preprocess(strip: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    ''' Turns a (64, 512) iris strip into a (3, 64, 512) tensor for ResNet. '''
    x = strip.astype(np.float32) / 255
    x = np.stack([x] * 3)                         # 3 copies -> (3, 64, 512)
    x = (x - MEAN[:, None, None]) / STD[:, None, None]  # what pretrained ResNet expects
    x[:, ~mask] = 0                               # hides everything but iris
    return torch.from_numpy(x.astype(np.float32))

def load_backbone(output_dir=OUTPUT_DIR) -> torch.nn.Module:
    ''' Pretrained ResNet18 with the 1000-class guesser removed. Downloads it the first time. '''
    torch.hub.set_dir(output_dir)
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    return model

class IrisNet(torch.nn.Module):
    ''' ResNet18 + embedding layer: iris tensor in, ID card out. '''
    def __init__(self, embedding_size=256):
        super().__init__()
        self.backbone = load_backbone()
        self.embed = torch.nn.Linear(512, embedding_size)

    def forward(self, x):
        features = self.backbone(x)       # (batch, 512)
        card = self.embed(features)       # (batch, 256)
        return torch.nn.functional.normalize(card)  # make length 1

class ArcFace(torch.nn.Module):
    ''' Training-only teacher: returns the loss (how wrong the cards are). '''
    def __init__(self, num_identities, embedding_size=256, scale=30.0, margin=0.5):
        super().__init__()
        self.flags = torch.nn.Parameter(torch.randn(num_identities, embedding_size))
        self.scale, self.margin = scale, margin

    def forward(self, cards, labels):
        cos = cards @ torch.nn.functional.normalize(self.flags).T   # similarity to every flag
        angle = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))          # turn into angles
        correct = torch.nn.functional.one_hot(labels, len(self.flags)).bool()
        logits = torch.where(correct, torch.cos(angle + self.margin), cos)  # make the correct one look worse
        return torch.nn.functional.cross_entropy(logits * self.scale, labels)
    
class IrisDataset(torch.utils.data.Dataset):
    ''' Gives back one (iris tensor, identity number) at a time. '''
    def __init__(self, df, strips, masks, augment=False):
        self.rows = df.index.to_numpy()
        self.labels = pd.factorize(df.identity)[0]   # names -> 0, 1, 2, ...
        self.strips, self.masks = strips, masks
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        strip, mask = self.strips[self.rows[i]], self.masks[self.rows[i]]
        if self.augment:
            shift = np.random.randint(-16, 17)       # up to about 11 degrees of tilt
            strip = np.roll(strip, shift, axis=1)    # wraps around, like the ring does
            mask = np.roll(mask, shift, axis=1)      # mask must move with the strip
        return preprocess(strip, mask), int(self.labels[i])
    
def train(model, head, loader, epochs=1, device="cuda"):
    ''' Trains the student (model) using the teacher (head). '''
    model.to(device).train()
    head.to(device).train()
    optimizer = torch.optim.Adam([
        {"params": model.parameters(), "lr": 1e-4},   # gentle, ResNet is pretrained
        {"params": head.parameters(), "lr": 1e-3},    # faster, flags start random
    ])

    for epoch in range(epochs):
        total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            loss = head(model(images), labels)  # how wrong?
            optimizer.zero_grad()               # forget last batch's fixes
            loss.backward()                     # work out who caused the mistake
            optimizer.step()                    # nudge the weights
            total += loss.item()
        print(f"epoch {epoch + 1}: loss {total / len(loader):.2f}")

def train_resnet(df, strips, masks, margin=0.5, scale=30.0, epochs=20, seed=0) -> IrisNet:
    ''' Returns a network trained on the images in df. '''
    torch.manual_seed(seed)
    np.random.seed(seed)
    loader = torch.utils.data.DataLoader(IrisDataset(df, strips, masks, augment=True), batch_size=64, shuffle=True)
    model = IrisNet()
    head = ArcFace(num_identities=df.identity.nunique(), scale=scale, margin=margin)
    train(model, head, loader, epochs)
    return model

@torch.no_grad()                      # don't track anything for learning
def make_cards(model, df, strips, masks, batch_size=64, device="cuda"):
    ''' One ID card per image, in the same order as the rows of df. '''
    model.to(device).eval()           # eval: stop updating BatchNorm statistics
    loader = torch.utils.data.DataLoader(IrisDataset(df, strips, masks), batch_size=batch_size, shuffle=False)
    cards = [model(images.to(device)).cpu() for images, _ in loader]
    return torch.cat(cards).numpy()   # (number of images, 256)

def score_pairs(cards, df, pairs):
    ''' Cosine similarity for every pair. '''
    a = df.index.get_indexer(pairs.a)   # table label -> row number in cards
    b = df.index.get_indexer(pairs.b)
    if (a < 0).any() or (b < 0).any():
        raise ValueError("pairs and df don't match: use the same fold for both")
    return (cards[a] * cards[b]).sum(axis=1)  # cards have length 1, so this is the cosine
