import cv2 as cv
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from pathlib import Path
from iriskit.data import load_image

OUTPUT_DIR = "model"

# Worldcoin open-iris segmentation CNN (https://github.com/worldcoin/open-iris)
MODEL_REPO = "Worldcoin/iris-semantic-segmentation"
MODEL_FILE = "iris_semseg_upp_scse_mobilenetv2.onnx"

MODEL_INPUT_SIZE = (640, 480)
CLASSES = ["eyeball", "iris", "pupil", "eyelashes"]
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

# NVIDIA GPU, then Mac GPU, then CPU
PROVIDERS = [
  ("CUDAExecutionProvider", {}),
  ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram"}),
  ("CPUExecutionProvider", {}),
]

def load_segmenter(output_dir=OUTPUT_DIR) -> ort.InferenceSession:
  ''' Returns the segmentation model, on the GPU if there is one. Downloads it the first time. '''
  path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, cache_dir=output_dir)
  available = ort.get_available_providers()
  if "CUDAExecutionProvider" in available:
    ort.preload_dlls()
  return ort.InferenceSession(path, providers=[p for p in PROVIDERS if p[0] in available])

def segment_image(model: ort.InferenceSession, image: np.ndarray) -> dict[str, np.ndarray]:
  ''' Returns one boolean mask per class, the same size as the image. '''
  x = cv.resize(image, MODEL_INPUT_SIZE).astype(np.float32) / 255
  x = (np.stack([x] * 3, axis=-1) - MEAN) / STD
  x = x.transpose(2, 0, 1)[None].astype(np.float32)
  probabilities = model.run(None, {model.get_inputs()[0].name: x})[0][0]

  height, width = image.shape
  return {
    name: cv.resize(p, (width, height), interpolation=cv.INTER_NEAREST) >= 0.5
    for name, p in zip(CLASSES, probabilities)
  }

def find_circle(mask) -> tuple[float, float, float]:
  ''' Returns the circle (x, y, radius) around the biggest shape in the mask. '''
  contours, _ = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
  biggest = max(contours, key=cv.contourArea)
  (x, y), radius = cv.minEnclosingCircle(biggest)
  return x, y, radius

def visible_iris(masks, image) -> np.ndarray:
  ''' Returns a mask of the iris we can actually see: no pupil, eyelashes or light reflections. '''
  return masks["iris"] & ~masks["pupil"] & ~masks["eyelashes"] & (image < 250)

def unwrap_iris(image, pupil, iris, size=(64, 512)) -> np.ndarray:
  ''' Returns the iris ring unrolled into a height x width strip. '''
  (px, py, pr), (ix, iy, ir) = pupil, iris
  height, width = size

  angle = np.linspace(0, 2 * np.pi, width, endpoint=False)  # one per column
  t = np.linspace(0, 1, height)[:, None]                    # one per row: 0 = pupil edge, 1 = iris edge

  x = (1 - t) * (px + pr * np.cos(angle)) + t * (ix + ir * np.cos(angle))
  y = (1 - t) * (py + pr * np.sin(angle)) + t * (iy + ir * np.sin(angle))
  return cv.remap(image, x.astype(np.float32), y.astype(np.float32), cv.INTER_LINEAR)

def process_image(model, image):
  ''' Eye photo in, (strip, strip_mask) out. '''
  masks = segment_image(model, image)
  pupil = find_circle(masks["pupil"])
  iris = find_circle(masks["iris"] | masks["pupil"])
  visible = visible_iris(masks, image)

  strip = unwrap_iris(image, pupil, iris)
  strip_mask = unwrap_iris(visible.astype(np.uint8), pupil, iris) == 1
  return strip, strip_mask

def process_all(model, paths, out_dir="strips"):
  ''' Saves a strip for every image. '''
  out = Path(out_dir)
  out.mkdir(exist_ok=True)
  for path in paths:
    file = out / f"{path.stem}.npz"
    if file.exists():          # already done, skip
      continue
    strip, mask = process_image(model, load_image(path))
    np.savez(file, strip=strip, mask=mask)
