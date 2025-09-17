# Repository Guidelines

## Project Structure & Module Organization
- Core scripts: `predict.py` (inference), `train.py` (train/eval), `pre_tongue.py` (data prep).
- Models and helpers: `segment_anything/` (SAM), `segment/` (YOLOX prompt generator), `utils/` (data, loss, metrics, helpers).
- Data and assets: `data/` (use `data/test_in/` and `data/test_out/`), `pretrained_model/` (place `tonguesam.pth`), images in repo root used by README.

## Build, Test, and Development Commands
- Inference: `python predict.py`
  - Reads images from `data/test_in/`, writes results to `data/test_out/`. Ensure `pretrained_model/tonguesam.pth` exists and `device` in `predict.py` matches your GPU/CPU.
- Preprocessing: `python pre_tongue.py -i <img_dir> -gt <gt_dir> -o <out_npz_dir>`
  - Generates NPZs with embeddings/labels for training.
- Training: `python train.py`
  - Uses NPZ datasets and saves logs/weights in `./logs/` (configure paths and `device` at top of file).

## Coding Style & Naming Conventions
- Python 3.8+; follow PEP 8 with 4‑space indentation.
- Use snake_case for files, functions, and variables; PascalCase for classes.
- Keep script arguments in `argparse` when adding options; avoid hard‑coding paths when feasible.
- Optional formatters: run `black .` and `isort .` locally; no repo-enforced linter.

## Testing Guidelines
- Preferred: `pytest` with tests placed under `tests/` and named `test_*.py`.
- Add smoke tests for preprocessing and a small inference sample (e.g., one image in `data/test_in/`).
- No strict coverage target yet; include assertions for tensor shapes and IO paths.

## Commit & Pull Request Guidelines
- Commit messages: use concise, imperative style; Conventional Commits encouraged (e.g., `feat:`, `fix:`, `docs:`).
- PRs must include: clear description, summary of changes, how to run (commands), sample outputs (e.g., a PNG from `data/test_out/`), and related issues.
- Do not commit datasets or large weights; place weights in `pretrained_model/` and use links or instructions.

## Security & Configuration Tips
- Respect dataset licenses and privacy; keep private data out of the repo.
- Large artifacts: use Git LFS or exclude via `.gitignore`.
- Set `device` consistently (e.g., `cuda:0` or `cpu`) and seed values for reproducibility.
