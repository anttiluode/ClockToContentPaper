# Prior art found before writing (Observer Claude, 28 Dec 2026)

From web search only; abstracts and excerpts, full papers not yet read. Read the first two in full before any
novelty claim.

- **Gu et al., "Deconstructing Positional Information: From Attention Logits to Training Biases"**, arXiv
  2505.13027. Closest match. With RoPE, positional processing in shallow layers collects into one "deposit head";
  ablating it collapses accuracy, other heads matter little; ALiBi and relative encodings spread position out.
  This is ClockToContent's main claim, found earlier, probably in small trained models. What may still be ours:
  a pretrained production model, rescaling the clock instead of ablating heads, restoration as the test, the
  immunity of downstream heads, and the generalisation run in this folder.
- **Hong et al., "On the token distance modeling ability of higher RoPE attention dimension"**, arXiv 2410.08703.
  Defines "positional heads" by a dimension-level metric in length-extrapolated models.
- **Barbero et al. 2024**, arXiv 2410.06205: fast rotary frequencies carry position, slow ones meaning. Already
  cited by WhereTimeBecomesContent.
- **"Does RoPE prevent or degrade retrieval heads?"**, arXiv 2606.21249: patching along RoPE's frequency axis in
  OLMo-2; low-frequency dimensions matter for recall.
- **"What Survives the Reset: Induction Circuits in Natural-Language Pre-Pretraining"**, arXiv 2611.35333: zeroing
  fast rotary pairs breaks previous-token heads.
- **Interleaved RoPE/NoPE in production models** (Llama 4 iRoPE, NoPE every 4th layer per secondary sources;
  Cohere, "Rope to Nope and Back Again", arXiv 2501.18795). Industry already builds "clock in some layers, content
  in others". Supports the picture, lowers its novelty.
- Head-level KV policies: DuoAttention (2410.10819), RazorAttention (2407.15891). Relevant to 004/005.

Consequence for the paper: frame it as a replication and extension of the RoPE "deposit head" finding in
pretrained models, with a new intervention (clock rescaling plus restoration). Do not claim discovery of the
concentration itself.
