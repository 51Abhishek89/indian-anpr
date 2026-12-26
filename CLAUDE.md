# Project rules (read first)

Owner: building this as a portfolio project for AI/ML roles in computer vision (OpenCV + deep learning).
Goals: (1) genuinely learn, (2) show rigorous ML practice, (3) ship a deployed demo.

## Environment
- No local GPU. The local machine is CPU only.
- All GPU training happens on Google Colab or Kaggle (free T4). Write training as plain Python scripts under src/ driven by YAML configs in configs/, plus a thin Colab notebook that clones the repo, installs deps, runs the script, and saves weights and metrics to Google Drive.
- Inference and the deployed app must run on CPU.

## Rules
1. NEVER invent or estimate metrics. Every number in the README, docs or tables must be produced by code and saved to results/*.json or *.csv. If an experiment has not been run yet, leave a clearly marked TODO placeholder.
2. Reproducibility: fixed seeds, pinned requirements, YAML configs, MLflow tracking (local file store). Do not commit data or weights. Provide scripts/download_data.py and host weights on GitHub Releases or Hugging Face Hub.
3. Avoid leakage: split by source (video, scene, camera), never put near-duplicate frames in different splits. Touch the test set only for final reporting.
4. Every modelling choice needs a baseline or an ablation to compare against. Always build a simple classical baseline first.
5. Teach as you go. Maintain docs/LEARNING_NOTES.md. For each major step add a short entry: the concept, why this choice, the formula or intuition (derivation-level where it matters, e.g. IoU, AP, CTC loss, Kalman update), the common pitfall, and a likely interview question.
6. Code quality: type hints, small modules, pytest for all non-model logic, ruff, pre-commit, and a GitHub Actions CI job (lint + tests, CPU only).
7. Work in checkpoints. After each phase, stop, summarize what you built, show the results table, and tell me exactly what I must run (especially on Colab/Kaggle) before you continue. Do not start the next phase until I confirm.
8. Document licences: dataset licences, and the Ultralytics AGPL-3.0 implications if used.
9. Privacy and ethics: public datasets only, with one exception: the owner's own vehicle photos may be used for private evaluation only. Keep them in data/private/ (gitignored). Never commit or publish them, crops of them, their plate text or their metadata (EXIF GPS), never upload them to any service, and never use them for training. Only aggregate metrics computed on them may be reported. README must include an "Ethics and limitations" section.
10. Writing style in docs: plain, direct, no marketing fluff, no em dashes.
11. Maintain docs/PROGRESS.md at all times: current phase, decisions made and why, open questions, exact next steps. Update it before every checkpoint stop so a fresh session can resume from CLAUDE.md + PROGRESS.md alone.
12. Secrets: never read, print, log or commit credentials (Kaggle token, GitHub token, HF token). They live in ~/.kaggle/access_token or ~/.kaggle/kaggle.json or environment variables. Keep .env and kaggle.json in .gitignore. If a step needs a credential, tell me what to set up and wait.
13. Git: commit locally after each phase with a clear message, but do NOT run git push. I will push myself.
