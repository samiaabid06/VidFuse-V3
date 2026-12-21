# VidFuse-V3: Multimodal Video Summarization and Automatic Highlight Generation

A research and engineering report on a self-hosted, zero-cost system that turns an uploaded
video into a shortened highlight video, a timestamped transcript and an extractive text
summary of the whole video.

Every number in this report was produced by the code in this repository and can be regenerated
with the commands in Section 20. Results that were not measured are named as such.

---

## 1. Abstract

VidFuse-V3 is an implemented multimodal video summarization system with a web application designed so that a
user uploads a video and receives an automatically generated highlight reel, a transcript and a
text summary of the whole video when its full analysis pipeline completes successfully. The system extracts visual embeddings
(OpenCLIP ViT-B-32), five interpretable acoustic descriptors (librosa), and speech transcripts
with sentence embeddings (faster-whisper and Sentence-BERT) on a shared one-second temporal
grid. A small Transformer encoder (562,433 parameters) fuses the three modalities and predicts a
per-second importance score. For videos without much speech a 0/1 knapsack under an explicit
duration budget selects the segments to keep and a redundancy filter removes visually
near-duplicate ones; for spoken videos whole sentences are selected by combining that score with
how informative each sentence is. FFmpeg renders and then verifies the
highlight video; an extractive summarizer produces the text summary from the complete
transcript.

The importance model was trained and evaluated on the SumMe dataset (25 videos) under
video-level 5-fold cross-validation with disjoint train, validation and test splits. The mean
test F-score is **0.4056**, against **0.3393** for the project's unsupervised heuristic and
**0.3612** for a random-score baseline evaluated under an identical selection rule. The
model beats the heuristic in four of the five folds and the random baseline in four of five: with
five test videos per fold, fold-level variance is larger than the mean gap. We therefore report the model
as a working, reproducible component with a measurable but statistically weak advantage, not as
a competitive benchmark result. The evaluation protocol intentionally differs from the
published literature (PySceneDetect segments rather than KTS, F-score on a one-second grid), so
these figures must not be compared directly with published scores.

---

## 2. Introduction

Video is now the default medium for lectures, documentation and communication, and the volume
produced far exceeds the time available to watch it. A viewer deciding whether a 15-minute
lecture is worth their attention has no cheap way to find out. Automatic video summarization
addresses this by producing a short surrogate — a set of keyframes, a shortened video, or a
text description — that preserves what matters in the original.

Most published work on video summarization treats the problem as scoring frames from visual
features alone, and stops at a score vector evaluated offline against human annotations. Two
things are missing from that framing for anyone who actually wants to use a summarizer. First,
video is not a visual-only medium: in a lecture or interview, almost all of the information is
in the speech, and a summary that cuts mid-sentence is unusable regardless of its F-score.
Second, a score vector is not a product: turning scores into a watchable highlight requires
segment selection under a duration budget, redundancy control, boundary alignment, rendering
and verification — and each of those steps can ruin an otherwise good score vector.

VidFuse-V3 is built around both gaps. It fuses visual, acoustic and linguistic evidence, and it
carries the result all the way to a verified, playable highlight video with a transcript and a
summary of the whole video, inside an authenticated web application. End-to-end operation has been
recorded on seven videos of up to two minutes (Section 22.4); broader validation remains to be done. The application is designed to run
entirely on local, free, open-source components.

---

## 3. Problem Statement

Given a single input video of arbitrary content, produce:

1. a shortened video containing the most important moments, within a stated fraction of the
   original duration;
2. a timestamped transcript of the speech it contains; and
3. a textual summary of the spoken content,

using only locally executable, free and open-source models, on consumer hardware (a 4 GB
laptop GPU), with no paid API, no cloud dependency, and no human supervision at inference time.

The output must be faithful: every sentence of the summary must be a sentence actually spoken
in the video, the highlight must be a genuine playable video of the stated duration, and the
system must say plainly when it cannot produce one of the three outputs rather than inventing
content.

---

## 4. Motivation

Three constraints shaped the project.

**Cost.** The system must be reproducible by anyone, without a budget. Every model used here is open-weight and runs locally; the only external
downloads are model weights fetched once from public repositories.

**Honesty of output.** Generative summarizers hallucinate. A viewer reading a summary of a
lecture cannot tell an invented sentence from a real one. VidFuse-V3's text summary is
*extractive by construction*: it can only ever emit sentences that the speech recognizer
actually transcribed, in their original order. This makes the summary verifiable against the
transcript, which the application also shows.

**Completeness.** A summarizer that produces a score vector but no video has not solved the
user's problem. The project's scope deliberately includes the unglamorous half — upload
validation, job queueing, retries, rendering, output verification, access control — because
that is where a summarization pipeline actually fails.

---

## 5. Objectives

1. Build an end-to-end multimodal pipeline from uploaded video to highlight, transcript and
   summary, with persistence and a web interface.
2. Extract visual, acoustic and linguistic features on a common temporal grid so that they can
   be fused by a single sequence model.
3. Train a supervised importance model on a public benchmark and compare it fairly against an
   unsupervised heuristic and a random baseline under an identical selection rule.
4. Select highlight segments under an explicit duration budget while suppressing visual
   redundancy and respecting sentence boundaries.
5. Generate an extractive text summary of the whole video from its complete transcript.
6. Verify every rendered highlight before it is reported as a completed result.
7. Keep the entire system free, local, reproducible and auditable.

---

## 6. Related Work

**Datasets and protocols.** SumMe (Gygli et al., ECCV 2014) provides 25 user videos with
multiple per-frame human importance annotations; TVSum (Song et al., CVPR 2015) provides 50
videos with per-shot annotator ratings. Both remain the standard benchmarks for the task, and
both are small enough that reported results carry large variance.

**Supervised summarization.** Zhang et al. (ECCV 2016) framed summarization as sequence
labelling with bidirectional LSTMs, establishing the pattern — frame features in, importance
scores out, knapsack selection under a budget — that most later work follows and that this
project also follows. Apostolidis et al. (Proceedings of the IEEE, 2021) survey the field and
document how widely the evaluation details vary between papers.

**Unsupervised summarization.** Mahasseni et al. (CVPR 2017) trained an LSTM summarizer
adversarially against a discriminator that must distinguish summaries from originals. Zhou et
al. (AAAI 2018) replaced the adversarial objective with a reinforcement-learning reward for
diversity and representativeness. Both motivate this project's unsupervised heuristic, which
rewards similar properties without learning.

**Evaluation criticism.** Otani et al. (CVPR 2019) showed that randomly generated summaries
achieve F-scores comparable to published state-of-the-art results on SumMe and TVSum, because
the standard protocol's segment structure and length budget determine much of the score. This
finding is directly reproduced in our own results, where the random baseline (0.3612) exceeds
the unsupervised heuristic (0.3393), and it is the reason this report refuses to present its
F-scores as evidence of summarization quality on their own.

**Feature extractors.** The visual encoder is CLIP (Radford et al., ICML 2021) in the OpenCLIP
reimplementation (Cherti et al., CVPR 2023). Speech transcription uses Whisper (Radford et al.,
2022) through the faster-whisper CTranslate2 runtime. Sentence embeddings use Sentence-BERT
(Reimers and Gurevych, EMNLP 2019). Acoustic descriptors use librosa (McFee et al., SciPy 2015).
The fusion encoder is a standard Transformer encoder (Vaswani et al., NeurIPS 2017). The
extractive text summarizer penalizes repetition in the manner of maximal marginal relevance (Carbonell and Goldstein, SIGIR
1998).

---

## 7. Research Gap

The literature summarized above optimizes and reports a per-frame importance score against
human annotations. Three gaps follow from that focus, and this project addresses each:

1. **Speech is not used, and speech structure is not respected.** Visual-only scoring cannot
   know that a cut falls in the middle of a sentence. VidFuse-V3 uses the transcript at
   inference time: spoken videos are cut into whole sentences, and in other videos clip edges are
   snapped to nearby speech boundaries unless that would overrun the allowed duration. This is
   selection logic, not something the importance model learned (Sections 10 and 17).

2. **Evaluation stops before the artefact.** Published pipelines rarely render or verify a
   video. VidFuse-V3 renders the highlight with FFmpeg and then re-probes it, rejecting any
   output whose codecs or duration do not match the selected moments; a broken render is an
   error, never a "completed" result.

3. **A summary limited to the highlight omits content.** An earlier version summarized only the
   sentences inside the chosen moments. On short lectures that reduced the summary to a single
   sentence, so it is now made from the complete transcript, independently of the highlight.

This project does not claim a novel scoring architecture. Its contribution is a complete,
honest, reproducible pipeline in which multimodal scoring, budgeted selection, speech-aware
alignment, verified rendering and extractive text summarization are integrated and
individually testable.

---

## 8. System Architecture

```
Browser (React + Vite + TypeScript)
   |  JWT-authenticated REST
   v
FastAPI API process ---------------> SQLite via SQLAlchemy + Alembic
   |  (spawns)                             ^
   v                                       |
Worker process (separate OS process)       |
   |  claims one job at a time             |
   |-- Stage A: media pipeline ------------|
   |     probe -> frame sampling -> scene detection -> metadata
   |     writes frames/, frames.json, scenes.json, metadata.json
   |
   \-- Stage B: AI analysis ---------------/
         feature extraction (visual / audio / speech / text)
         -> importance scoring -> segment selection
         -> speech-aware alignment -> keyframes
         -> highlight rendering + verification
         -> transcript + extractive summary
```

**Two-stage job model.** Media processing and AI analysis are separate, independently tracked
units of work. A video can have completed media processing while its analysis is still queued,
so the interface can show real frames and metadata immediately and the (much slower) analysis
can fail or be retried on its own. The analysis row is created inside the same database
transaction that completes the media job, so a completed media job can never lack its analysis
record.

**Staging-then-promote.** Both stages write every artefact into a hidden staging folder and
only rename that folder into place once the work is complete. A half-written run therefore
never appears under a final name, and an interrupted run leaves only a hidden folder that the
next attempt deletes. Promotion moves any existing folder aside first and deletes it only after
the new one is in place, so results are never briefly missing.

**Ownership and access.** Every artefact is scoped to its owning user. The browser cannot send
an `Authorization` header on a `<video>` element, so playback and download URLs carry a
short-lived, video-scoped link token instead of the session JWT.

---

## 9. Technology Stack

| Layer | Component | Version in this environment |
|---|---|---|
| Frontend | React, Vite, TypeScript, React Router | 19.3.1 / 8.4.2 / 5.9 / 7.18.7 |
| API | FastAPI, Pydantic, Uvicorn | 0.167.0 / 2.14.4 / 0.56.0 |
| Persistence | SQLAlchemy, Alembic, SQLite | development default |
| Authentication | Argon2id password hashing, HS256 JWT | 15-minute access tokens |
| Deep learning | PyTorch | 2.15.0+cu132 |
| Visual features | OpenCLIP ViT-B-32 (`laion2b_s34b_b79k`) | open_clip_torch 4.3.0 |
| Speech | faster-whisper (`base`) | 1.2.1 |
| Text embeddings | Sentence-Transformers `all-MiniLM-L6-v2` | 6.3.0 |
| Audio features | librosa | 1.0.1 |
| Scene detection | PySceneDetect `ContentDetector` | 0.7.4 |
| Video I/O | FFmpeg / ffprobe | 9.0.2 |
| Hardware | NVIDIA GeForce RTX 2050 laptop GPU, 4 GB VRAM | CUDA available |

No paid service, hosted API or managed queue is used. The worker is an ordinary child process;
there is no Redis or Celery.

---

## 10. Dataset

**SumMe** (Gygli et al., 2014): 25 user-generated videos with per-frame importance annotations
from multiple annotators each. This is the only dataset on which a model was trained or
evaluated in this project. Transcription was enabled during feature preparation, but none of the 25
prepared records contains any transcript data: every text mask is empty. Preparation does not record
whether the recognizer found no speech or failed, so the reason is unknown. The model was therefore
trained and evaluated on visual and audio features only.

**TVSum** (Song et al., 2015): the data-preparation and evaluation code supports TVSum, and the
evaluation module additionally computes Kendall tau and Spearman rho for it, but **no TVSum
training run or TVSum result is reported here.** The repository's scripts print the official
download links; the dataset must be obtained under its own terms.

Dataset size is the single largest limitation of this work. Twenty-five videos, split five
ways, leaves five test videos per fold.

---

## 11. Feature Extraction

All three modalities are projected onto a **shared one-second temporal grid**
(`frame_sample_interval_seconds = 1.0`). Bin *t* covers seconds [t, t+1) of the video. Every
feature array therefore has the same first dimension, and every modality carries a boolean
**presence mask** marking the bins for which it actually has data. Missing data is never
imputed with zeros that the model could mistake for a real measurement.

A **feature signature** records the grid size, frame width, every model name and pretrained tag,
the audio descriptor list, sample rate, hop length, and the versions of OpenCLIP,
Sentence-Transformers and librosa. A checkpoint stores the signature it was trained with, and
inference refuses to load a checkpoint whose signature does not match the current extractors —
a mismatch raises an explicit error rather than silently scoring with incompatible features.

---

## 12. Audio Processing

FFmpeg decodes the first audio track to mono 16-bit PCM at 16 kHz. librosa computes five
interpretable descriptors per frame (hop length 512), aggregated onto the one-second grid:

| Descriptor | What it measures |
|---|---|
| `rms_db` | loudness |
| `onset_strength` | rate of acoustic change / event density |
| `spectral_centroid_hz` | brightness of the spectrum |
| `zero_crossing_rate` | noisiness versus tonality |
| `spectral_flatness` | tonal versus noise-like character |

Five hand-chosen descriptors were preferred to a learned audio embedding for two reasons: they
are cheap enough to run on CPU alongside the GPU work, and they are individually nameable. The
heuristic scorer uses this to tell the user *why* a moment scored well ("Loud audio", "Sound onsets").
The trained model's reasons are coarser: they name the modality (visual, audio or spoken content)
whose removal lowers the score. Audio feature statistics are normalized with the mean
and standard deviation of the **training videos only**, computed and stored in the checkpoint.

A video with no audio track is handled explicitly: the audio mask is all-false, the model
substitutes its learned "missing audio" vector, and the result states that there is no
transcript or summary because there is no audio.

---

## 13. Visual Processing

FFmpeg decodes the video once, scaling to a maximum width of 640 px and saving the first frame
of every one-second bucket as a JPEG. Decoding is verified against FFmpeg's own `showinfo`
report: the number of saved files must equal the number of frames FFmpeg says it picked, and
the decoded duration must be within 5 % of the declared duration, so a damaged file that FFmpeg
exits successfully on is still rejected.

Each sampled frame is embedded with OpenCLIP ViT-B-32 (`laion2b_s34b_b79k`) into a
512-dimensional vector. PySceneDetect's `ContentDetector` (threshold 27.0, minimum scene length
0.6 s) independently produces scene boundaries, which become the units of selection. Scene
detection is bounded by a timeout and a cancellation check, and its video stream is closed in a
`finally` block.

---

## 14. Speech Transcription

faster-whisper (model size `base`, language auto-detected) transcribes the extracted WAV and
returns timestamped segments. The transcript has four possible states, and all four are
distinguished in the API and the interface:

| Status | Meaning |
|---|---|
| `ok` | speech was recognized |
| `no_audio` | the video has no audio track |
| `no_speech` | audio exists but no speech was found |
| `failed` | the recognizer raised an error; the analysis continued without a transcript |

A failed transcription does not fail the analysis: the visual and acoustic pipeline still
produces a highlight, and the result carries an explicit warning. Per-second speech coverage —
the fraction of each bin during which someone is speaking — is also computed and used by the
heuristic scorer.

---

## 15. Multimodal Fusion

`TemporalFusionModel` (**562,433 parameters**):

- Each modality is projected to a common width of 128 by its own linear layer
  (visual 512 -> 128, audio 5 -> 128, text 384 -> 128).
- A bin whose modality is absent receives a **learned "missing" vector** for that modality
  instead of projected zeros, and the three presence flags are themselves concatenated as
  inputs, so the model can condition on *which* evidence it has.
- The concatenation (3 x 128 + 3) is fused by a linear layer with GELU and dropout.
- Sinusoidal positional encodings are added, and a 2-layer Transformer encoder (4 heads,
  feed-forward width 512, pre-norm, dropout 0.1) attends over the whole video, so a bin's score
  depends on its context rather than on its own content alone.
- A linear head emits one logit per bin.

Training uses `BCEWithLogitsLoss` against binarized human importance, masked so that padding
bins contribute nothing. **Modality dropout** (probability 0.2) hides a whole modality from a
training example at random, which forces the model to remain useful on the silent and
speech-free videos it will meet in deployment.

---

## 16. Highlight Selection

Two selectors share the importance scores. When speech covers at least a quarter of the video,
whole sentences are selected (section 17). Otherwise, and in every evaluation reported here,
the knapsack below is used. The application calls it with units of at most a third of the budget,
because with 10-second units only one fits the budget of a one-minute video.

1. **Segmentation.** Scene boundaries are cut to at most `segment_max_seconds` (10 s), so one
   long scene cannot consume the whole budget, and pieces shorter than `highlight_min_seconds`
   (2 s) are merged into their neighbour. The result covers every bin exactly once.
2. **Budgeted selection.** A 0/1 knapsack maximizes total score subject to a capacity of
   `floor(summary_budget_ratio x n_bins)`, floored at the two-bin minimum. The ratio is a
   **ceiling, not a target**: the knapsack is free to return less.
3. **Redundancy suppression.** Each segment is represented by the mean L2-normalized visual
   embedding of its present bins. If two selected segments exceed a cosine similarity of 0.97,
   the lower-valued one is banned and the knapsack is solved again. A visually uniform video —
   one speaker, one shot — cannot avoid repeats, so the varied solution is accepted only if it
   still fills at least three quarters of the plain solution's length; otherwise the plain
   choice is kept and the budget is not wasted.
4. **Merging.** Adjacent selected segments are merged into single clips.

---

## 17. Speech-Aware Temporal Alignment

`align_clips_to_speech` snaps each clip edge outward to the boundary of a speech segment that
the edge falls inside, by at most `max_adjustment` (2 s), then merges clips that have become
adjacent or overlapping. This is what prevents a highlight from beginning or ending
mid-sentence.

Expansion is bounded twice. Each individual snap is capped at two seconds, and the **total**
aligned duration is checked against `max_total_seconds`, which the pipeline sets to
`max(summary_budget_ratio x duration, highlight_min_seconds)`. If alignment would exceed that
budget, the function returns the original unaligned clips unchanged. Sentence completeness is
therefore a preference, never a licence to overrun the stated duration.

**Spoken videos** use `select_spoken_moments` instead. Transcript lines are joined into sentences,
and spans without speech are candidates too. A candidate's value combines its importance score,
scaled within the video, with the sentence's content score; the transcript counts for half when
speech covers at least half of the video, and for less below that. Candidates are taken greedily:
each part of the timeline first receives its best candidate, provided it says enough to be worth showing, and
the rest of the budget goes to the highest values, with a penalty for repeating chosen speech. The transcript is used directly because the prepared SumMe records contain no transcript data
(Section 10): the text input of the trained model never received any. The budget is `summary_budget_ratio x duration`;
a short video may use as much as its key sentences need, up to half its length and 45 seconds.
The weights are design choices and have not been tuned or evaluated on an annotated dataset.

---

## 18. Summary Generation

The text summary describes the **complete transcript**, whatever the highlight keeps. Whisper lines
are joined into sentences, each represented by the word-weighted mean of its lines' Sentence-BERT
embeddings. A sentence scores by how typical it is of the transcript and by how much it says
(distinct longer words, with names and numbers counting double). Sentences are chosen greedily,
with a bonus for a part of the transcript not represented yet and a penalty for repetition, up to
`2 sqrt(n) - 1` of `n` sentences (rounded up) and never more than `summary_max_sentences` (10).
Exact repeats are used once. Transcripts under 40 words are returned in full. Sentences are
emitted in their original temporal order.

Because selection is extractive, **the summary cannot contain a sentence that was not spoken.**
When no summary can be produced the result says why, distinguishing no audio, no speech,
recognition failure, and speech whose timestamps lie outside the video.

---

## 19. Implementation

| Area | Location |
|---|---|
| Media extraction (FFmpeg, frames, scenes) | `backend/app/media/` |
| Atomic promotion of finished results | `backend/app/media/promote.py` |
| Feature extraction and signature | `backend/app/ml/features.py` |
| Fusion model | `backend/app/ml/model.py` |
| Scoring (model and heuristic) | `backend/app/ml/scoring.py` |
| Selection, knapsack, alignment | `backend/app/ml/selection.py` |
| Extractive summarizer | `backend/app/ml/summary.py` |
| Analysis orchestration | `backend/app/ml/analysis.py` |
| Training, cross-validation, checkpoints | `backend/app/ml/train.py`, `checkpoint.py` |
| Evaluation protocol | `backend/app/ml/evaluate.py` |
| Worker and job lifecycle | `backend/app/worker.py` |
| API | `backend/app/api/` |
| Frontend | `frontend/src/` |

**Reliability properties implemented in the worker.** One job is claimed at a time with a
heartbeat that detects a lost claim; stages are published to the database as they begin;
cancellation and worker shutdown requeue a job without consuming an attempt; unexpected errors
are retried up to `job_max_attempts` (3) and then reported; error messages exposed through the
API carry no internal filesystem paths; originals are never deleted by processing.

**What is pretrained, what is trained here, and what is not learned:**

- **Pretrained, not trained here:** OpenCLIP ViT-B-32, Whisper `base`, Sentence-BERT
  `all-MiniLM-L6-v2`. These are used as frozen feature extractors.
- **Trained in this project:** only `TemporalFusionModel`, the 562,433-parameter importance
  predictor, on SumMe.
- **Heuristic, not learned:** the fallback unsupervised scorer used when no checkpoint is
  present, and the explanation labels shown with each moment.
- **Inference-time algorithmic logic, not learned:** segmentation, the knapsack, redundancy
  suppression, sentence selection, speech alignment, extractive summarization, rendering and verification.

---

## 20. Experimental Methodology

**Splits.** Video-level 5-fold cross-validation over SumMe's 25 videos, seed 12345. Fold *k* is
the test set, fold *k+1* the validation set, the remaining three folds the training set — 15
train / 5 validation / 5 test. Train, validation and test share no video within a fold, and the
five test sets partition all 25 videos, so each video is tested exactly once. This was verified
programmatically against the stored `splits.json`.

**Leakage controls.** The audio normalizer is fitted on training videos only. The epoch is
selected by validation F-score; the test set is touched once, after training. Every checkpoint
stores its split, configuration, feature signature, full training history and git commit.

**Hyperparameters** (`data/runs/summe/cv_summary.json`): 60 epochs maximum, batch size 4, AdamW
at learning rate 1e-4 with weight decay 0.01, hidden width 128, 2 layers, 4 heads, dropout 0.1,
modality dropout 0.2, gradient clipping 5.0, early-stopping patience 15, evaluation budget ratio
0.15, seed 12345.

**Reproduction** (from `backend/`, with `.venv` active):

```powershell
python -m app.ml.prepare_dataset --dataset summe --root ..\data\datasets\summe --output-dir ..\data\features\summe --convert-unsupported
python -m app.ml.train --dataset summe --features-dir ..\data\features\summe --output-dir ..\data\runs\summe --all-folds
python -m app.ml.evaluate --dataset summe --checkpoint ..\data\runs\summe\fold0\vidfuse.pt --features-dir ..\data\features\summe --split-file ..\data\runs\summe\fold0\splits.json
```

---

## 21. Evaluation Metrics

- **F-score** on the one-second grid between the predicted summary mask and each human
  reference summary. For SumMe the score is the **maximum over annotators**, the protocol used
  in the SumMe paper's own evaluation; precision and recall are reported for that
  best-matching annotator.
- **Precision / recall** of selected seconds.
- **Temporal coverage**: the fraction of the video's timeline the summary occupies, reported so
  that scores achieved by simply keeping more video are visible.
- **Kendall tau / Spearman rho** between predicted and annotator scores — implemented, but
  TVSum-only and therefore not reported here.

**Baseline fairness.** The model, the heuristic and the random baseline are scored through the
identical function (`evaluate_records`) on the identical test videos, with the identical
segments, the identical knapsack and the identical budget. The three differ only in the score
vector they supply. This is why their temporal coverages are nearly equal (0.132, 0.132, 0.133)
and the comparison is meaningful.

**Deviation from published protocols, stated plainly.** Segments come from PySceneDetect's
`ContentDetector`, not from Kernel Temporal Segmentation, and the F-score is computed on a
one-second grid rather than per frame. **These numbers must not be compared directly with
published SumMe scores.**

---

## 22. Results

### 22.1 Five-fold cross-validation on SumMe (budget ratio 0.15)

| Scorer | F-score | Precision | Recall | Temporal coverage |
|---|---|---|---|---|
| **VidFuse fusion model** | **0.4056** | 0.4451 | 0.3875 | 0.1322 |
| Unsupervised heuristic | 0.3393 | 0.3747 | 0.3172 | 0.1318 |
| Random scores | 0.3612 | 0.3825 | 0.3572 | 0.1325 |

### 22.2 Per-fold test F-score

| Fold | Model | Heuristic | Random | Best validation F | Epochs run |
|---|---|---|---|---|---|
| 0 | 0.4580 | 0.3715 | 0.3692 | 0.4328 | 31 |
| 1 | 0.4597 | 0.2986 | 0.3458 | 0.3869 | 41 |
| 2 | 0.3344 | 0.4048 | 0.3308 | 0.5955 | 38 |
| 3 | 0.3601 | 0.2590 | 0.4228 | 0.4151 | 24 |
| 4 | 0.4155 | 0.3626 | 0.3373 | 0.6583 | 47 |
| **Mean** | **0.4056** | **0.3393** | **0.3612** | — | — |

The per-fold table is reported because it is the honest one. The model beats both baselines on three
folds, loses to the heuristic on fold 2, and loses to random on fold 3. Fold F-scores range over
0.334–0.460 — a spread larger than the 0.066 mean gap to the heuristic. **No significance test
was performed, and none would be meaningful with five test videos per fold.**

### 22.3 The deployed checkpoint

`data/checkpoints/vidfuse.pt` is a byte-identical copy of **fold 4's** checkpoint (verified by
SHA-256). Its provenance is recorded inside the file: fold 4, 15 training videos, code commit
`f3b5f17f705c2d2685b1871af0302550bf0274e0`.

| Deployed checkpoint, fold 4 test set | F-score | Precision | Recall | Coverage |
|---|---|---|---|---|
| Model | 0.4155 | 0.4555 | 0.3872 | 0.1320 |
| Heuristic | 0.3626 | 0.4087 | 0.3285 | 0.1308 |
| Random | 0.3373 | 0.3544 | 0.3281 | 0.1301 |

Fold 4 was chosen because it attained the highest validation F-score (0.6583). **This is a
selection on validation performance, not evidence that fold 4 generalizes best.** The only
unbiased figure for the deployed model is its own fold-4 test score of 0.4155; the 0.4056 mean
describes the *procedure* across five separately trained models, not this one file.

The checkpoint's stored feature signature was checked against the installed extractors
(OpenCLIP 4.3.0, Sentence-Transformers 6.3.0, librosa 1.0.1) and matches, so it loads and is
used at inference. With it present, analyses report `scoring_method: "model"`; without it, they
fall back to the heuristic and say so.

### 22.4 Recorded end-to-end runs

On 2026-12-21 seven videos were uploaded to the running application and analysed with the real
pretrained weights and the deployed checkpoint, on the hardware and versions of Section 9.

| Video | Length | Speech | Budget | Highlight | Moments |
|---|---|---|---|---|---|
| Lecture excerpt | 52.4 s | English | 26.2 s | 25.4 s | 3 |
| Narrated product demo | 60.0 s | English | 30.0 s | 29.9 s | 3 |
| Computing explainer, first 30 s | 30.0 s | English | 15.0 s | 12.7 s | 1 |
| Product launch video, several speakers | 60.0 s | English | 30.0 s | 29.4 s | 3 |
| Computing explainer, 2 minutes | 120.0 s | English | 45.0 s | 44.8 s | 4 |
| Generated test pictures and tones | 34.0 s | none (`no_speech`) | 10.2 s | 9.0 s | 3 |
| Generated test picture | 20.0 s | no audio track | 6.0 s | 6.0 s | 2 |

All completed on the first attempt with `scoring_method: "model"` and no warnings. The five spoken
videos used the sentence-based selector of Section 17; the two generated ones used the knapsack and
correctly returned no transcript or summary. The configured `summary_budget_ratio` was 0.30, the code
default, not the 0.15 used in evaluation; for the spoken videos the short-video allowance raised the
budget to half of the video, or to its 45-second limit for the longest. The rendered files were re-probed
as H.264, with AAC where the source has audio, and with the durations shown. A second upload of
the lecture excerpt selected the same moments.

These runs show that the pipeline works on real input. They say nothing about highlight quality,
which was not rated, and do not cover videos longer than two minutes or real footage without speech.
In the transcripts, recognition errors were visible ("rack" for "RAG", "Impot" for "Input"), and they
appear unchanged in the summaries. Where the trained model gave a reason for a moment it named only the
audio, in line with Limitation 8.

---

## 23. Comparison with Baselines

The most informative comparison in Section 22 is not the model against the heuristic but the
**random baseline against both**. A random score vector, pushed through the same segmentation
and the same knapsack under the same budget, reaches F = 0.3612 — above the unsupervised
heuristic's 0.3393 and within 0.045 of the trained model's 0.4056.

This reproduces the central finding of Otani et al. (CVPR 2019): under this family of
protocols, the segment structure and the length budget, not the scores, account for most of the
achievable F-score. Two consequences follow for this report:

1. The trained model's advantage over the heuristic is **small and not consistent**: it is positive
   on average and in four of the five folds, and reversed in fold 2.
2. **F-score on SumMe is not sufficient evidence that this system produces good highlights.**
   The qualitative properties it enforces — budget compliance, visual non-redundancy, whole
   sentences, verified playable output, a summary drawn from the whole transcript — are not
   measured by this metric at all, and no human evaluation of them has been conducted.

The project therefore claims a correct, reproducible, fairly evaluated pipeline, and explicitly
does not claim benchmark competitiveness.

---

## 24. Limitations

**Dataset and statistics**

1. Training and evaluation used 25 videos (SumMe) only. TVSum is supported in code but unused.
2. Five test videos per fold; fold variance exceeds the mean gap to the baseline.
3. The random baseline is a single seeded draw, not an average over many random draws.
4. No significance testing, no confidence intervals, no ablation of the three modalities.

**Model and protocol**

5. The deployed checkpoint is one fold's model, selected on validation F-score.
6. Segments come from PySceneDetect, not KTS, and F-score is computed on a one-second grid, so
   results are not comparable with published numbers.
7. SumMe's user videos are short, visual and largely speech-free, while the application's
   intended use is lecture video. The trained scorer is therefore evaluated on a domain
   different from the one it is demonstrated on.
8. The prepared SumMe records contain no transcript data, so the model's text input is untrained.
9. The sentence-based selector used for spoken videos, and the application's default budget ratio of
   0.30, are not what the reported F-scores measure; those use the knapsack at 0.15.

**System**

10. The text summary is extractive; it cannot paraphrase or synthesize.
11. Speech recognition errors propagate into the transcript and the summary.
12. A visually uniform video cannot have its redundancy reduced and keeps its full budget.
13. Processing throughput and GPU memory use have not been benchmarked; the practical ceiling
    for the configured 900-second maximum duration on a 4 GB GPU is unmeasured.
14. SQLite, a single local worker process and local disk storage are development choices;
    production storage, database and deployment are not configured.

---

## 25. Conclusion

VidFuse-V3 implements the components of a multimodal video summarization pipeline: a user can upload a video and
can receive a verified highlight reel, a timestamped transcript and an extractive summary of the
spoken content, from locally running open-source models at no cost. Visual, acoustic
and linguistic evidence are fused on a shared one-second grid by a 562,433-parameter Transformer
encoder that explicitly represents missing modalities, and the resulting scores are turned into
a watchable video through budgeted knapsack selection, visual-redundancy suppression,
speech-boundary alignment and post-render verification.

Under video-level 5-fold cross-validation on SumMe the model reaches a mean test F-score of
0.4056, ahead of both the project's unsupervised heuristic (0.3393) and a random baseline
(0.3612) measured under an identical selection rule. That advantage is modest, inconsistent
across folds, and — as the random baseline itself demonstrates — measured by a metric that this
report argues is not sufficient evidence of summarization quality. The defensible claims of
this work are the completeness and correctness of the pipeline, the fairness and
reproducibility of its evaluation, and the faithfulness of its outputs, rather than
state-of-the-art accuracy.

---

## 26. Future Scope

1. Train and evaluate on TVSum, and report rank correlation (Kendall tau, Spearman rho), which
   Otani et al. show is less degenerate than F-score for this task.
2. Average the random baseline over many seeds and report confidence intervals.
3. Ablate the visual, audio and text branches to quantify what each modality contributes.
4. Evaluate on lecture video specifically — the system's actual target domain — with human
   judgement of highlight usefulness, since F-score does not capture it.
5. Benchmark throughput and VRAM against video duration on the 4 GB GPU, and set the duration
   limit from measurement rather than assumption.
6. Add an optional abstractive summary from a small local language model, clearly labelled and
   shown alongside the extractive one rather than replacing it.
7. Prepare SumMe again, recording the transcription status of each video, and retrain if speech is
   recovered, so that the text branch is actually trained.
8. Production hardening: PostgreSQL, object storage, multiple workers, HTTPS, rate limiting.

---

## 27. References

1. Gygli, M., Grabner, H., Riemenschneider, H., Van Gool, L. *Creating Summaries from User
   Videos.* ECCV 2014. (SumMe dataset)
2. Song, Y., Vallmitjana, J., Stent, A., Jaimes, A. *TVSum: Summarizing Web Videos Using
   Titles.* CVPR 2015.
3. Zhang, K., Chao, W.-L., Sha, F., Grauman, K. *Video Summarization with Long Short-Term
   Memory.* ECCV 2016.
4. Mahasseni, B., Lam, M., Todorovic, S. *Unsupervised Video Summarization with Adversarial
   LSTM Networks.* CVPR 2017.
5. Zhou, K., Qiao, Y., Xiang, T. *Deep Reinforcement Learning for Unsupervised Video
   Summarization with Diversity-Representativeness Reward.* AAAI 2018.
6. Otani, M., Nakashima, Y., Rahtu, E., Heikkilä, J. *Rethinking the Evaluation of Video
   Summaries.* CVPR 2019.
7. Apostolidis, E., Adamantidou, E., Metsai, A. I., Mezaris, V., Patras, I. *Video
   Summarization Using Deep Neural Networks: A Survey.* Proceedings of the IEEE, 2021.
8. Vaswani, A. et al. *Attention Is All You Need.* NeurIPS 2017.
9. Radford, A. et al. *Learning Transferable Visual Models From Natural Language Supervision.*
   ICML 2021. (CLIP)
10. Cherti, M. et al. *Reproducible Scaling Laws for Contrastive Language-Image Learning.*
    CVPR 2023. (OpenCLIP)
11. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I. *Robust Speech
    Recognition via Large-Scale Weak Supervision.* 2022. (Whisper)
12. Reimers, N., Gurevych, I. *Sentence-BERT: Sentence Embeddings using Siamese
    BERT-Networks.* EMNLP 2019.
13. McFee, B. et al. *librosa: Audio and Music Signal Analysis in Python.* SciPy 2015.
14. Carbonell, J., Goldstein, J. *The Use of MMR, Diversity-Based Reranking for Reordering
    Documents and Producing Summaries.* SIGIR 1998.
15. Castellano, B. *PySceneDetect.* Open-source software.
16. FFmpeg project. *FFmpeg.* Open-source software.

**Note on references.** Every entry above is a work that the implementation actually uses or
that this report actually discusses. Page numbers and DOIs have been omitted rather than
guessed; take them from the publishers' own records when citing.
