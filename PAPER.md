# From Clock to Content: Causal Localization and Restoration of Positional Computation in Pretrained Transformers

**Antti Luode** (independent, Helsinki), with AI research assistants (see Contributions). Revised draft, 28 December 2026.

## Abstract

Rotary position embeddings (RoPE) give a transformer one shared clock: the rotary components of each query and key are rotated by an
angle proportional to its position. We ask which parts of a pretrained model actually depend on that clock. We
slow it (all rotary frequencies × 0.5) and then restore the outputs of chosen heads from the unslowed run. In
Qwen3-1.7B, slowing the clock drops induction accuracy from 96.9% to 14.7%. Restoring six heads out of 448,
chosen by their attention to the previous token, brings it back to 95.7%. Six random heads from the same layers
repair about 1%. Slowing the rotation only inside the 5 key/value groups that hold these six heads reproduces 71%
of the damage; inside the 27 groups of the wider 32-head previous-token family, 96%. Slowing it only in the
induction heads does no harm. This pattern is consistent with induction heads matching on content supplied upstream.
In a preregistered replication with an automatic head-selection rule, the six-head repair of induction holds in
two more families: SmolLM2-1.7B (94.7%) and Pythia-1b, which rotates only a quarter of each head (96.3%). On
ordinary text the picture depends on the model. Six heads repair 81% of the loss increase in Qwen3 and 75% in
Pythia but only 38% in SmolLM2, and the clock heads sit in different layers in each family. This independently
converges with Gu et al. (2026), who found position concentrating in a few early heads of small RoPE models
trained from scratch. It extends that finding to pretrained models, using a rescue design instead of ablation.
The localization also has a practical use: in Pythia-410m read at 2–3× its trained length, keeping the clock
heads' true rotation inside a short window while interpolating every other head cuts the loss of plain position
interpolation by 26–38% (preregistered, 9 of 9 texts).

## 1. Introduction

A RoPE transformer has no separate position vector. Position exists only as rotation inside each attention
score. Many heads could read it. In practice, the circuits studied in pretrained models suggest that few do: a
previous-token head finds the token before, and an induction head later matches on what that head wrote (Olsson
et al. 2022). If that is general, then position is *read* by a small set of heads and *converted into content*
that the rest of the network uses without consulting the clock.

That claim can be tested causally without training anything. Slow the clock everywhere, so that every head sees
wrong angles, then give back the correct outputs of a chosen few. If those few are where time is read, the model
should recover. If position is read throughout, it should not. We call this a rescue experiment. It asks a
different question from ablation: not "is this head necessary?" but "is this head *sufficient* to supply what
the disturbed clock took away?"

The work was motivated by songbird cooling experiments, in which cooling one timing area slows the song while
downstream areas keep working on what they receive (Long and Fee 2008). We make no claim of biological
equivalence. The question carried over is a structural one: which parts keep time, and which only read what the
timekeepers wrote?

Contributions:
1. A clock-rescaling and restoration protocol for pretrained RoPE models. No training, exact patching, and a
   self-check that restoring all heads reproduces the normal scores in the Qwen3 pilot.
2. Localization in Qwen3-1.7B: six heads sufficient for rescue, 12% of key/value groups carrying 96% of the
   damage, and no measured induction loss from slowing the groups containing the induction heads.
3. Evidence that downstream heads read content. In three families, 79 of 80 induction heads keep their target
   under the tested clock changes. A weight analysis shows previous-token heads writing into the
   non-rotating planes of the induction keys.
4. A preregistered cross-family replication on induction and on ordinary text, including one failed prediction.

## 2. Related work

**Concentrated positional heads.** Gu et al. (ICLR 2026, arXiv 2505.13027) train small models (including a six-layer model of width 256 and an eight-layer variant) from scratch on a synthetic distance task. Their head ablations show that sensitivity concentrates in a few early heads.
Figure 9 shows large effects in layers 1 and 2 of the six-layer model. Figure 10 shows a dominant
first-layer effect in the eight-layer model.

ALiBi and relative encodings spread position out instead. Our results converge with theirs independently. We
differ in using pretrained production models, three families, rescue rather than ablation, and a test of the
downstream heads. We also find that "first layer" does not transfer: the six clock heads sit in layers
0–2, 15 and 20 in Qwen3 (four early, two late), 1–6 in Pythia and 4–17 in SmolLM2. Gu et al. also report that their synthetic models fail to generalize
compositional position tasks beyond training length. Pretrained models may therefore develop more general
positional machinery than single-task models.

**Rotary frequencies.** Barbero et al. (2024) connect high frequencies with positional attention
patterns and discuss the role of low frequencies in semantic attention. Hong et al. (2024) identify
positional heads by examining individual dimensions in models adapted for longer contexts.
Bayram (2026) tests how RoPE affects retrieval heads across model families. Our experiment asks
how well a fixed previous-token attention rule predicts which head outputs can rescue induction.

**Induction circuits.** The previous-token → induction circuit is well established (Olsson et al. 2022). We do
not claim it. Fittschen et al. (2026) examine the transfer of induction circuits during pre-pretraining. We use induction as a case where a clock-dependent and a clock-independent component can be told apart.

**Heads with different context needs.** DuoAttention (arXiv 2410.10819) and RazorAttention (arXiv 2407.15891)
split heads into local and long-range kinds for KV-cache policy. Yang et al. (2025) study a hybrid design combining RoPE and NoPE attention.
Our intervention instead measures how existing pretrained models respond to changing rotary frequencies.

## 3. Methods

**Clock rescaling.** All rotary inverse frequencies are multiplied by s (s = 0.5 primary, 0.67 secondary).
Positions are unchanged, so a head sees the right token order with angles that are wrong by a factor s. For
selective rescaling, the rotation is applied with scale s only inside chosen key/value groups. Qwen3 shares each
key head between two query heads, so the unit is a group of two. Self-check: rescaling all groups through the
wrapper reproduces the globally slowed model exactly.

**Restoration (rescue).** The model is run once at normal speed and each head's output is recorded at the input
of the attention output projection. In the slowed run, the chosen heads' outputs are replaced by the recorded
ones and everything else is computed normally. Repair = (score_arm − score_slowed) / (score_normal −
score_slowed). The archived Qwen3 pilot reproduces both normal scores when every head is restored. The public repository contains no equivalent pilot records for the other two models.

**Head choice.** In the original Qwen3 study, the heads came from an earlier analysis (CoolingProbe part 3). In
the replication, a fixed rule chooses them at normal speed: the mean attention from query t to key t−1 over
queries 10–49 of the initial copy in the first eight of the 48 evaluation sequences. The selection rule uses attention alone, without scoring the effect of any repair. Those eight sequences also contribute to the reported accuracy. The top six by that score are the *clock heads*; all
heads above 0.2 plus the selected six form the *clock family*. Random controls: five draws, each taking one head from the layer of each
clock head and excluding the family. On Qwen3, the rule picks exactly the six heads chosen by hand before.

**Tasks.** Induction: 48 random-token sequences of 50 tokens, each shown twice; greedy accuracy on the 49
predictions in the second copy. Text: 32 passages of 128 tokens from WikiText-103 validation; mean next-token
loss on positions 16–127. float32, eager attention, TF32 off.

**Preregistration.** Every experiment had its predictions committed to version control before it ran. Failures
are reported as such, and changes made after a commit are listed with their reasons. The replication's record is
in `PREDICTIONS.md` (commit a9c0944) and `README.md`.

## 4. Results

### 4.1 Six heads rescue a fully slowed model (Qwen3-1.7B)

| condition (s = 0.5, unless noted) | induction accuracy |
|---|---|
| normal | 96.9% |
| whole model slowed | 14.7% |
| slowed, 6 previous-token heads restored | 95.7% (98% of the drop repaired) |
| slowed, 6 random heads from the same layers restored (5 draws) | 1% repaired |
| slowed, 32-head previous-token family restored | 99% repaired |
| only the 14 induction heads slowed | 96.9% (no loss) |
| s = 0.67: whole model slowed / 6 heads restored | 83.2% / 96.4% |

Slowing the rotation only inside chosen groups localizes the damage:

| groups slowed (of 224) | share of the full damage, s = 0.5 | s = 0.67 |
|---|---|---|
| 5 groups holding the 6 clock heads | 71% | 54% |
| 27 groups holding the 32-head family | 96% | 89% |
| the other 197 groups | 1% | 2% |
| 11 groups holding the 14 induction heads | 0% | 0% |

These interventions answer different questions. At half speed, slowing only the five groups containing
the six selected heads reproduces 71% of the damage. Restoring those six outputs in the globally slowed
model repairs 98%. These percentages need not sum to 100% because the interventions act on different
backgrounds and the groups contain additional query heads. Slowing only the induction groups leaves
accuracy unchanged on this test.

### 4.2 Downstream induction heads show little sensitivity to clock changes

If induction heads match on content, they should not care which clock the past was *written* on. We wrote a
64-token context on a rescaled clock (positions n/s) and read the next 8 tokens on the normal clock, for
s = 0.67–1.5, and fitted for each head a clock fraction f: 1 for a head that attends by time, 0 for one that
attends by content.

| | Qwen3-1.7B | SmolLM2-1.7B | Pythia-1b |
|---|---|---|---|
| induction heads with \|f\| < 0.2 | 41/41 | 28/29 | 10/10 |
| heads with ≥ 20% attention on the past: f near 0 | 94% | 95% | 92% |

In all three families, 79 of 80 induction heads meet the low clock-sensitivity criterion. The heads that do move with the clock (the local
heads) move only through the fast rotary planes. In Qwen3 and SmolLM2, without the rotation they lose about 97% of
their recency preference, indicating that rotation accounts for most of the measured recency preference.

The weights point the same way. For the 55 pairs of a previous-token head writing into an induction head's key,
we measured how strongly the sender's output lands in the key's slowly rotating planes (wavelength > 16× context)
relative to its rotating ones. Previous-token heads favor the slowly rotating planes: median 1.20, against 1.00 for
other heads in the same layers, and every pair sits at the top of its layer. One control failed: on the query
side, the early heads also stand out, and head (0,2) composes strongly with everything. Combined with 4.1, the
picture is:
1. A clock head uses the fast planes to find the token before.
2. It writes that token's identity into planes that rotate little over the tested context.
3. The induction head matches on those planes.

### 4.3 The rescue generalizes across families (preregistered)

![Damage repaired by restoring heads in three models](figures/repair.png)

*Figure 1. Share of the damage repaired at s = 0.5. Heads chosen by the automatic rule.*

| model | heads | induction normal → slowed | 6 clock heads | family (size) | 6 random |
|---|---|---|---|---|---|
| Qwen3-1.7B | 448 | 96.9% → 14.7% | 98.5% | 99.2% (32) | 0.0% |
| SmolLM2-1.7B | 768 | 92.9% → 4.2% | 94.7% | 96.0% (30) | 0.2% |
| Pythia-1b | 128 | 95.3% → 24.1% | 96.3% | 98.5% (15) | 2.8% |

All induction predictions held: slowing costs ≥ 30 points, six heads repair ≥ 70%, the family ≥ 90%, random
heads ≤ 10%. They also held in Pythia, which rotates only 25% of each head's dimensions. At s = 0.67 (not scored),
six heads repair 96–100%.

### 4.4 On ordinary text, the clock is used more widely, and how widely depends on the model

| model | text loss normal → slowed | 6 clock heads | family | 6 random |
|---|---|---|---|---|
| Qwen3-1.7B | 3.32 → 3.83 | 80.7% | 90.2% | 5.1% |
| SmolLM2-1.7B | 2.71 → 3.30 | **38.4%** | **66.7%** | 2.0% |
| Pythia-1b | 3.13 → 3.53 | 74.7% | 83.8% | 9.6% |

The five Pythia random draws repair 8.2%–12.1% of the text loss increase, averaging 9.6%.
Six heads account for 4.7% of Pythia's heads, versus 0.8% in SmolLM2. In Pythia layer 1, five of
eight heads belong to the clock family. Each layer-matched draw therefore includes the same three
eligible heads (indices 1, 5 and 7). This limits variation across controls. The experiment does not
isolate the cause of the higher random repair rate.

The text prediction (family ≥ 70%, six heads ≥ 40%, in every model) **failed** in SmolLM2 and held in the other
two. In SmolLM2, restoring all 30 previous-token heads undoes only two thirds of the damage on text, while the
same heads repair 96% of induction. The offset-1 rule therefore captures less of the recoverable text effect in SmolLM2. The experiment does not identify which architectural or training differences explain the gap.

An independent measurement on natural text agrees for Qwen3 (CoolingTheLens). Slowing the clock changes the
model's Jacobian lens, the map from a hidden state to the output words it pushes toward, mostly in the part that
acts on later tokens. Slowing only the 27 clock groups gives 94% of that change in the early layers. Slowing 27
random groups, matched per layer, gives 19%. Deep in the network, the next-token part of the lens barely moves
(1 − cos 0.004) while the later-token part still does.

### 4.5 Position interpolation: what clock heads need

If clock heads are where position is read, one might spare them when squeezing positions to read past the
trained length (position interpolation, PI). In Pythia-410m at 4,096 tokens (trained on 2,048), that was the worst
choice. Squeezing all heads gave a loss of 3.35. Sparing the 30 clock heads gave 6.27 (+87%), and sparing 30
random heads gave 4.79 (+43%). It was worse on all 9 texts at both lengths tested. The reading we gave after the
fact: a spared clock head keeps its true angles but also sees query-key distances beyond anything in training, and
the clock heads are the heads most sensitive to angle.

We then tested that reading with new preregistered predictions (ClockHeadInterpolation part 2). The clock heads
keep their real rotation but may attend only to the last 2,048 tokens, so they never meet an unseen distance;
every other head is squeezed as in PI.

| mean loss, 9 texts | T = 4,096 | T = 6,144 |
|---|---|---|
| PI, all heads | 3.35 | 4.57 |
| clock heads real rotation + 2,048-token window, rest PI | **2.48 (−26%)** | **2.83 (−38%)** |
| the same for 30 layer-matched random heads (3 draws) | 3.54 | 4.76 |
| last 2,048 tokens only | 2.45 | 2.68 |

The windowed clock heads beat PI on all 9 texts at both lengths, and the same treatment of random heads is worse
than PI (both predictions held). An exploratory arm run afterwards separates the two ingredients. Windowed but still
squeezed clock heads give 3.38, no better than PI; real rotation without a window gives 6.27. Only both together
help. Windows of 64 and 8 tokens give 2.51 and 2.56, so the clock heads need very little context. Keeping token 0
visible to them (an attention sink) hurts (3.21), as an unseen distance should. The limit: dropping the far past
entirely is still about as good on average, so in this small model the fix removes PI's damage but does not yet
make the extra context useful. Localization tells you where the clock is read; what those heads need is their true
local angles and no unseen distances.

## 5. Discussion

**What is shown.** In three pretrained RoPE families, a handful of heads chosen by a simple rule are sufficient
to restore induction after the whole model's clock has been disturbed, while matched random heads restore almost
nothing. In Qwen3, the damage is localized to the groups holding those heads, and the downstream induction heads
show no measurable loss on the selective slowing test. The mechanism suggested by the weights is that time is read once and written
as content.

**What is not shown.** The clean form of the claim holds for induction. On ordinary text, it holds approximately
in two models and fails in the third. The difference between families is real and unexplained. SmolLM2 has a
higher rotary base (130,000 against 10,000 in Pythia) and more, smaller heads, but we have not tested which
matters. Patching a later head replaces its entire output before the output projection. That can bypass
effects of upstream slowing on queries, keys and values. The selective Qwen3 experiment in Section 4.1
provides complementary evidence because it changes only rotary frequencies in chosen groups and
injects no clean activations. It does not isolate a unique pathway or establish that all six heads are
necessary. The other two families have rescue results only for this comparison.

**Why it matters.** If time is read in a few places and passed on as content, the rest of the network can in
principle run without a clock. Production models that leave out rotary encoding in some layers are consistent
with this. The rescue protocol gives a direct, training-free way to measure how much of a given model depends
on the clock, and where. It also says something practical about long-context methods. The clock heads are the
sensitive point. Giving them their true rotation inside a short window, while interpolating every other head,
cut the loss of plain position interpolation by 26–38% in Pythia-410m (Section 4.5). Whether this improves stronger
methods such as YaRN, or helps models that make good use of long context, is untested.

## 6. Limitations

- Models of 1–1.7B parameters only, three families, two clock speeds. The interpolation test (4.5) used one
  410M model, plain PI and 9 texts.
- Induction is a synthetic task. The text measure is mean next-token loss on 32 passages of 128 tokens.
- The original Qwen3 localization (4.1) and the read-cold/write-warm test (4.2) were run before the replication
  and used heads from an earlier analysis. The automatic rule later chose the same six Qwen3 heads.
- Selective rescaling in Qwen3 affects pairs of query heads that share a key head.
- No confidence intervals on the repair fractions. The random-head controls (5 draws) are the main reference.
- The weight analysis (4.2) had a failed control on the query side.
- Novelty beyond the work cited has not been fully checked.

## 7. Reproducibility

The cross-family rescue experiment uses this repository. Run these commands from its root after
caching the models and tokenizers specified in generalise.py. The script downloads the pinned WikiText
validation file unless WIKITEXT_PARQUET points to a local copy. Save any existing results first because
the commands overwrite the corresponding result files.

```sh
python generalise.py qwen
python generalise.py smol
python generalise.py pythia
python make_figure.py
```

The earlier experiments have separate repositories. Section 4.1 uses [ClockToContent](https://github.com/anttiluode/ClockToContent).
Section 4.2 uses [CoolingProbe](https://github.com/anttiluode/CoolingProbe), parts 3–7.
Sections 4.4 and 4.5 also draw on [CoolingTheLens](https://github.com/anttiluode/CoolingTheLens) and
[ClockHeadInterpolation](https://github.com/anttiluode/ClockHeadInterpolation).

## Contributions

Antti Luode chose the questions, the songbird framing and the rule that predictions are committed before each
run, and directed the work. The experiments were designed, coded and run with AI research assistants working in
separate sessions: Claude (Anthropic), and Astra (an OpenAI Codex session). Astra proposed
controls, checked Gu et al.’s ablation figures and supplementary text, and caught errors in several analyses. Gemini (Google) contributed mathematical
criticism.

## References

- Barbero, F. et al. (2024). Round and round we go! What makes rotary positional encodings useful? arXiv 2410.06205.
- Gu, Chen, Zhang, Zhang and Hu (2026). Deconstructing positional information: from attention logits to training biases. ICLR 2026, arXiv 2505.13027.
- Hong, X., Jiang, C., Qi, B., Meng, F., Yu, M., Zhou, B. and Zhou, J. (2024). [On the token distance modeling ability of higher RoPE attention dimension](https://arxiv.org/abs/2410.08703).
- Long, M. A. and Fee, M. S. (2008). Using temperature to analyse temporal dynamics in the songbird motor pathway. Nature 456, 189–194.
- Olsson, C. et al. (2022). In-context learning and induction heads. Transformer Circuits Thread.
- Xiao, G. et al. (2024). DuoAttention: efficient long-context LLM inference with retrieval and streaming heads. arXiv 2410.10819.
- Tang, H. et al. (2024). RazorAttention: efficient KV cache compression through retrieval heads. arXiv 2407.15891.
- Yang, B., Venkitesh, B., Talupuru, D., Lin, H., Cairuz, D., Blunsom, P. and Locatelli, A. (2025). [Rope to Nope and Back Again: A New Hybrid Attention Strategy](https://arxiv.org/abs/2501.18795).
- Bayram, C. (2026). [Does RoPE Prevent or Degrade Retrieval Heads? A Mechanistic Analysis Across Model Families](https://arxiv.org/abs/2606.21249).
- Fittschen, E., Messner, C., Choshen, L. and Lippincott, T. (2026). [What Survives the Reset: Induction Circuits in Natural-Language Pre-Pretraining](https://arxiv.org/abs/2611.35333).
