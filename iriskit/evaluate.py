import numpy as np
from sklearn.metrics import roc_curve

def equal_error_rate(far, tar) -> float:
  ''' Returns the error rate where false accepts and false rejects are equally common. '''
  frr = 1 - tar
  i = np.argmin(np.abs(far - frr))
  return (far[i] + frr[i]) / 2

def tar_at_far(far, tar, limit) -> float:
  ''' Returns the best TAR that keeps the FAR within the limit. '''
  return tar[far <= limit].max()

def evaluate(scores, genuine) -> dict[str, float]:
  ''' Returns a matcher's EER and TAR. Higher scores must mean more similar. '''
  far, tar, _ = roc_curve(genuine, scores, drop_intermediate=False)
  return {
    "EER": equal_error_rate(far, tar),
    "TAR @ 0.1% FAR": tar_at_far(far, tar, 0.001),
    "TAR @ 0.01% FAR": tar_at_far(far, tar, 0.0001),
  }

from iriskit.matchers import IrisDataset

def score_pairs(cards, df, pairs):
    ''' Cosine similarity for every pair. '''
    a = df.index.get_indexer(pairs.a)   # table label -> row number in cards
    b = df.index.get_indexer(pairs.b)
    if (a < 0).any() or (b < 0).any():
        raise ValueError("pairs and df don't match: use the same fold for both")
    return (cards[a] * cards[b]).sum(axis=1)  # cards have length 1, so this is the cosine


def compute_eer(scores, genuine):
    ''' Returns (eer, threshold): where false accepts and false rejects are about equal. '''
    same = np.sort(scores[genuine])
    different = np.sort(scores[~genuine])
    thresholds = np.sort(scores)

    frr = np.searchsorted(same, thresholds) / len(same)                  # same eye, scored below
    far = 1 - np.searchsorted(different, thresholds) / len(different)    # stranger, scored at or above

    i = np.argmin(np.abs(far - frr))
    return (far[i] + frr[i]) / 2, thresholds[i]


def compute_tar(scores, genuine, fars=(1e-2, 1e-3, 1e-4)):
    ''' Returns {far: (tar, threshold)}. Higher score must mean "more alike". '''
    same, different = scores[genuine], scores[~genuine]
    results = {}
    for far in fars:
        threshold = np.quantile(different, 1 - far)   # only this fraction of strangers score above it
        results[far] = ((same > threshold).mean(), threshold)
    return results
