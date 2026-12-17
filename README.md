# Is Iris Matching Good Enough for Biometric Authentication?

CPS 843 final project, Group 69: Uttiya Dutta, Parsa Kermani Pour, Felix Nguyen.

We compare three iris matchers (Log-Gabor iris codes, SIFT + RANSAC, and ResNet18 + ArcFace)
on the CASIA-Iris-Thousand dataset.

- `project.ipynb`: the notebook that runs the whole project, step by step
- `iriskit/`: the modules the notebook uses (data, segmentation, matchers, evaluation)
- `graphs/`: the figures from the report, saved by the notebook

## Setup

The project uses **Python 3.12**. Pick one of the two options below.

### Option 1: uv (recommended)

If you don't have uv yet, follow the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).
Then, from the project folder:

```bash
uv sync
```

This creates a `.venv` folder with the right Python version and the exact package versions
we use (from `uv.lock`).

### Option 2: pip

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Make sure `python` is version 3.12 or newer (`python --version`).

### Hugging Face token (optional)

The segmentation model is downloaded from Hugging Face, which works without an account. If you have a token,
copy `.env.example` to `.env` and put it there to avoid download limits.

### Running the notebook

Open `project.ipynb` in VS Code and select the `.venv` environment as the kernel.
The first data cell downloads the dataset from Kaggle into `data/` (about 540 MB, not tracked by git).
Later runs reuse the downloaded copy.

Slow results (unwrapped irises, matcher scores and tuning results) are saved in `cache/`, also not tracked by git.
To skip recomputing them, download our [cache.zip](https://drive.google.com/file/d/1pCYQQrYqT4Rqii3daTN8vgL_l0L15n8e/view?usp=sharing) (about 400 MB)
and unzip it in the project folder, so that you have a `cache/` folder next to `project.ipynb`.
Without it, the notebook computes everything again, which can take a long time.

## Updating `requirements.txt`

`requirements.txt` is generated from uv, so the two always match. After adding or removing a
package with `uv add` / `uv remove`, regenerate it:

```bash
uv export --format requirements-txt --no-hashes --emit-index-url -o requirements.txt
```
