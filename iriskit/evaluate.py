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
