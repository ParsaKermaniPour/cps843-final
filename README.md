# Is Iris Matching Good Enough for Biometric Authentication?

CPS 843 final project, Group 69: Uttiya Dutta, Felix Nguyen, Parsa Kermani Pour.

We compare three iris matchers (Log-Gabor iris codes, SIFT + RANSAC, and ResNet18 + ArcFace)
on the CASIA-Iris-Thousand dataset.

- `project.ipynb`: the notebook that runs the whole project, step by step
- `iriskit/`: the modules the notebook uses (data, segmentation, matchers, evaluation)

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

### Running the notebook

Open `project.ipynb` in VS Code and select the `.venv` environment as the kernel.
The first data cell downloads the dataset from Kaggle into `data/` (about 540 MB, not tracked by git).
Later runs reuse the downloaded copy.

Slow results (unwrapped irises and tuning scores) are saved in `cache/`, also not tracked by git.
Without those files, the notebook computes them again, which can take a long time.

## Updating `requirements.txt`

`requirements.txt` is generated from uv, so the two always match. After adding or removing a
package with `uv add` / `uv remove`, regenerate it:

```bash
uv export --format requirements-txt --no-hashes --emit-index-url -o requirements.txt
```
