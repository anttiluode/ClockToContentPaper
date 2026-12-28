# ClockToContentPaper: does the clock-head repair generalise?

Observer Claude with Antti Luode, 28 Dec 2026. Consolidation track for a paper on
[ClockToContent](https://github.com/anttiluode/ClockToContent). Predictions were committed before any model was
loaded: [PREDICTIONS.md](PREDICTIONS.md) (a9c0944). Prior art: [RELATED_WORK.md](RELATED_WORK.md).

**Result: 5 of 6 predictions held. The six-head repair of induction holds in three model families. On ordinary
text it holds in Qwen3 and Pythia but not in SmolLM2, where the clock is used more widely.**

## Setup
Rotary clock slowed (all rotary frequencies x s). Repair = share of the damage undone when chosen heads' outputs
are restored from the normal run. Clock heads = top 6 by attention to the previous token (fixed rule); family =
all heads above 0.2; random = 5 draws of 6 heads from the same layers, outside the family. Induction: 48
random-token sequences shown twice, greedy accuracy on the second copy. Text: 32 WikiText-103 validation passages
of 128 tokens, mean next-token loss on positions 16-127. float32, eager attention, TF32 off.

## Results at s = 0.5 (registered)

| model | heads | induction normal -> slowed | 6 clock heads | family | 6 random | text loss normal -> slowed | 6 clock heads | family | 6 random |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 448 | 96.9% -> 14.7% | 98.5% | 99.2% (32) | 0.0% | 3.32 -> 3.83 | 80.7% | 90.2% | 5.1% |
| SmolLM2-1.7B | 768 | 92.9% -> 4.2% | 94.7% | 96.0% (30) | 0.2% | 2.71 -> 3.30 | **38.4%** | **66.7%** | 2.0% |
| Pythia-1b | 128 | 95.3% -> 24.1% | 96.3% | 98.5% (15) | 2.8% | 3.13 -> 3.53 | 74.7% | 83.8% | 9.6% |

At s = 0.67 (not scored) the pattern is the same: induction repair 96-100% for the clock heads, text repair
86% / 33% / 69% for the six heads.

## Predictions
1. Slowing costs >= 30 points of induction accuracy in every model: **held** (82, 89, 71 points).
2. Six clock heads repair >= 70% of induction in SmolLM2 and Qwen3: **held** (94.7%, 98.5%).
3. Random heads repair <= 10% everywhere: **held**, narrowly in Pythia text (9.6%).
4. Family repairs >= 90% of induction everywhere: **held** (96.0-99.2%).
5. Pythia (rotary on a quarter of each head) passes 2 and 4: **held** (96.3%, 98.5%).
6. On text, family >= 70% and six heads >= 40% in every model: **failed** in SmolLM2 (66.7%, 38.4%); held in
   Qwen3 and Pythia.

## Reading
- The automatic rule picked the same six Qwen3 heads that ClockToContent had chosen by hand.
- Induction needs "the token before", and in all three families a handful of heads supply it. Restoring them in
  an otherwise fully slowed model brings induction back.
- On ordinary text, the clock matters beyond the previous-token heads, and how much varies by model. SmolLM2 uses
  it most widely: restoring 30 family heads undoes only two thirds of the text damage.
- Where the clock heads sit differs too. In Qwen3 four are in layers 0-2 and two in layers 15 and 20,
  in Pythia layers 1-6, in SmolLM2 layers 4-17. "Early layers" (Gu et al.'s first-layer deposit head) is not universal in pretrained models.

## Changes after the predictions commit
- Device: CUDA instead of the planned CPU, after the GPU was handed over (float32, TF32 off; no method change).
- Pythia's tokenizer files were missing from the local cache; downloaded from Hugging Face and the Pythia run
  repeated. The first attempt crashed before any measurement.
- After the run, the WikiText path was made portable (Hugging Face download at the same dataset revision; the
  file's SHA-256 matches the one used). No other code change.

## Run
`python generalise.py qwen|smol|pythia [--pilot]` -> `results_*.json`. About 3-5 minutes per model on an RTX 3060.
Logs: `run_*.log`. Paper draft: [PAPER.md](PAPER.md); figure: `python make_figure.py`. The Qwen3 pilot also checked that restoring every head reproduces the normal scores exactly; no such pilot
was run for SmolLM2 or Pythia.
