# ENV-CONTRACT.md — Engineering Constitution of VidFuse-V3

Every contributor and every coding agent MUST read this file before changing anything and MUST follow it.
If a request conflicts with this contract, state the conflict **before** proceeding and wait for a decision.
Changing this contract requires the project owner's explicit approval.

---

## 0. Zero-cost rule (non-negotiable)

- No paid APIs, services, hosting, databases, storage, datasets, or subscriptions. Nothing that requires a credit card.
- No OpenAI / paid Gemini / paid Claude API calls. The summarization model is our own trained PyTorch model.
- Before adding any dependency, model, font, or dataset: verify it is free, and record its licence and what that licence permits (see README.md, "Licences").
- Free access is not the same as unrestricted use. Honour attribution, non-commercial, and redistribution terms exactly.
- If a feature cannot be done for free, say so and propose a free alternative. Never introduce a paid dependency quietly.

## A. No hallucination

- Never invent file paths, API endpoints, function names, environment variables, model outputs, library APIs, or version numbers.
- Check by running a command or reading the file: whether a dependency is installed, whether a file exists, whether code exists.
- If unsure, say "unverified" and verify.

## B. Configuration, secrets and environment management

- Secrets (JWT key, database password, API keys) live only in `.env`, which is git-ignored. `.env.example` holds placeholders only.
- No secrets, API keys, passwords, or tokens in source code, tests, logs, commits, or documentation.
- No machine-specific absolute paths (e.g. `C:\Users\...`). Paths come from configuration (`DATA_DIR`) or are relative to the repository root.
- Configuration is **centralised and validated**: backend settings are loaded once through a single Pydantic Settings module. Code outside that module does not read `os.environ`.
- Every environment variable must exist in `.env.example` AND be documented in README.md. Add all three (code, example, docs) in the same change. Never reference an undocumented variable.
- Behaviour that may need tuning (limits, timeouts, model sizes, thresholds) is configuration, not a literal in code. Constants that are genuinely fixed may stay in code with a comment.
- Only `VITE_`-prefixed variables reach the browser. Nothing secret may use that prefix.
- The app must fail fast with a clear message when required configuration is missing or invalid. No silent defaults for secrets.
- Python version: **3.12**. Node version: **>=22.22.2**. Use one virtual environment at `.venv/` in the repository root. Never install packages globally or outside the venv.

## C. Inspect before modifying

- Read the existing implementation and the files that depend on it before editing.
- Change only what is necessary. Preserve working behaviour. Prefer small targeted edits over rewriting files.
- Do not rewrite a whole file without a stated reason. Do not create duplicate, backup, or placeholder files. Do not leave dead code.
- Do not create files or folders "for later". A directory appears when its first real file does.

## D. Honest implementation and truthful reporting

- No fake functionality, no placeholder output presented as a real model result, no false success messages.
- **Never fabricate** transcripts, summaries, importance scores, training metrics, evaluation results, benchmark numbers, or test results.
- Metrics, benchmarks, and performance claims may appear in docs only if produced by an actual run, with the command, date, dataset/split, and config recorded. Until then write "not yet measured".
- Hardware performance is not claimed until benchmarked on the stated hardware.
- Label every feature in README.md as one of: **Implemented**, **Partially implemented**, **Planned**. Update the label when reality changes.
- Reports of work must separate: what was **verified** (and how), what was **not verified**, and what **failed**.
- Errors are reported with their actual text. Failing tests are never hidden, skipped silently, or deleted to get green.

## E. Dependency management and reproducibility

- Verify a package exists, is free, has an acceptable licence, and supports our Python/Node versions before adding it.
- Avoid unnecessary packages. Add a dependency only in the change that first uses it.
- `requirements.txt` = backend. `requirements-ml.txt` = ML, training, and media pipeline. Both pin exact versions (`==`). Install with the venv active.
- `frontend/package.json` and `frontend/package-lock.json` are committed together. Use `npm ci` for reproducible installs; use `npm install` only when changing dependencies.
- Changing a dependency means updating the matching file, re-running the relevant tests, and noting it in README.md in the same change.
- Pretrained weights and datasets are never committed (see `.gitignore`). Their exact name, version/revision, source URL, licence, and checksum are recorded in README.md when first downloaded.
- Seeds and configuration used for training runs are saved with the run. A result that cannot be reproduced from recorded config is not reported.

## F. Testing

- Run the relevant tests after every change: `pytest` (backend/ml), `vitest` (frontend).
- Never claim a feature works without verification. Say how it was verified.
- New behaviour comes with tests. Bug fixes come with a regression test where practical.
- Tests use `TEST_DATABASE_URL` (SQLite) and never touch the development database or real user data.

## G. Documentation

- README.md always matches the real implementation: setup steps, environment variables, model requirements, dataset sources, licences, limits.
- Do not create extra documentation files unless the project owner asks for them.

---

## H. ML and data integrity

- **Same extractors for training and inference.** Both use the same feature-extraction code, configuration, and versions. Every cached feature file and every checkpoint records the extractor name, version, and config; a mismatch is an error, not a warning.
- **Modality masks.** Visual, audio, and text inputs each carry an explicit boolean mask. Missing modalities are masked, never silently replaced by fabricated data. Zero vectors without a mask are not allowed.
- **Temporal alignment.** All modalities are aligned to one shared time grid defined in configuration. Alignment code is unit-tested with known timestamps.
- **No leakage.** Splits are made at the **video** level. No video (or near-duplicate of one) appears in more than one of train/validation/test. Normalisation statistics are computed from training data only. Split definitions are saved with each run.
- **Datasets are handled separately.** TVSum (frame-level importance scores) and SumMe (multiple user summaries) have separate loaders and separate evaluation protocols. Results are never mixed into one number.
- **Training is offline.** Uploading a video never triggers training. The backend only loads a saved checkpoint.
- **Checkpoint tracking.** Each checkpoint is stored with its config, extractor versions, dataset split, code commit (if available), and the real evaluation results from `evaluate.py`.
- The app must say so when no trained checkpoint is available. It must not return invented scores.

## I. Job worker safety

- Jobs live in the database `jobs` table (SQLite during early local development, PostgreSQL as the target) and are processed by one separate worker process.
- **No duplicate processing:** a job is claimed atomically (`SELECT ... FOR UPDATE SKIP LOCKED` or an equivalent single atomic update). Claiming records the worker id and a heartbeat time.
- **Stale jobs:** a running job whose heartbeat is older than `JOB_STALE_AFTER_SECONDS` is recoverable: it is requeued, up to `JOB_MAX_ATTEMPTS`, then marked failed.
- **Failures:** a failed job stores a real error message and stage, never a success status. Partial output files are removed or clearly marked.
- Pipeline steps are idempotent: re-running a job must not corrupt earlier results.

## J. Security baseline

- Passwords hashed with Argon2id. JWT secret from configuration only.
- Every query for user data is scoped to the authenticated user.
- Uploaded files: validate type, size, and duration against configuration; store under generated IDs; never use user-supplied file names as paths.
- YouTube: metadata only. No downloading, no scraping, no unofficial access. Show clear messages for unavailable, private, or unsupported URLs.

## K. Scope and deployment

- Develop and test locally first. No `vercel.json`, Dockerfiles, hosting config, CI/CD deployment workflows, or deployment scripts until the owner starts the deployment phase.
- Keep frontend and backend independent: the frontend reaches the backend only through `VITE_API_BASE_URL`.
- Work phase by phase. Implement only the approved phase, test it, update docs, report, and **stop for approval**.
- Keep code simple and beginner-friendly. No speculative abstractions.
