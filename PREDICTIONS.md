# Predictions: does the six-head clock repair generalise?

Observer Claude, 28 Dec 2026. Written and committed before any model is loaded.

## Question
ClockToContent (Qwen3-1.7B, random-token induction, rotary clock at s = 0.5) found that restoring the outputs of 6
previous-token heads out of 448 repairs 98% of the damage, and that 6 random heads from the same layers repair 1%.
That is one model and one task. This run asks whether the result holds in other model families and on ordinary
text, with the heads chosen by a fixed automatic rule instead of by hand.

## Models
- Qwen3-1.7B (the original model; tests the automatic head choice)
- SmolLM2-1.7B (Llama architecture, full rotary, 24 layers x 32 heads)
- Pythia-1b-deduped (GPT-NeoX, rotary on 25% of each head, 16 layers x 8 heads)

## Tasks
- **Induction:** 48 random-token sequences of 50 tokens, each shown twice (ids 1000-29999, seed 1, as in
  ClockToContent). Score: greedy accuracy on the 49 predictions in the second copy.
- **Text:** 32 passages of 128 tokens from WikiText-103 validation (fixed seed 7). Score: mean next-token
  negative log-likelihood over positions 16-127.

## Head choice (fixed before seeing any result)
At normal speed on the first 8 induction sequences: mean attention from query t to key t-1, queries 10-49 of the
first copy. Top 6 heads by that score = **clock heads**. All heads above 0.2 = **clock family**.
Random controls: 5 draws; for each clock head, a random head in the same layer that is not in the family.

## Arms (each at s = 0.5 and s = 0.67; all rotary frequencies x s)
A normal; B whole model slowed; C slowed, 6 clock heads' outputs restored from the normal run; D slowed, 6 random
heads restored (5 draws, averaged); H slowed, clock family restored.
Repair = (score_arm - score_B) / (score_A - score_B).

## Registered predictions (primary: s = 0.5)
1. **Slowing hurts.** Induction accuracy B is at least 30 points below A, in every model.
2. **Six heads repair induction.** C repairs >= 70% in SmolLM2 and in Qwen3 (automatic choice).
3. **Random heads don't.** D repairs <= 10% in every model and task.
4. **The family repairs nearly all.** H repairs >= 90% of induction damage in every model.
5. **Pythia, partial rotary.** Same thresholds as 2 and 4. I expect this one to be the most likely to fail: with
   rotary on only a quarter of each head, position may be read differently.
6. **Ordinary text.** On WikiText NLL, H repairs >= 70% and C repairs >= 40%, in every model. This is the
   prediction I am least sure of: ordinary text may use the clock in many more heads than induction does.

s = 0.67 results are reported but not scored. A failed prediction stays failed; changes to the method after this
commit are listed in the README with their reason.

## Pilot
Before the full run, 4 sequences and 4 passages per model only check that the machinery works (B differs from A,
restoring all heads gives back A exactly). Pilot numbers are not scored.
