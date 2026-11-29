# 🧠 LLM Neuro-Surgery 001

**Cracking open a Llama 3.2 1B Instruct GGUF, rewiring one attention matrix with PyTorch, and watching the model shrug it off.**

> We hit the **layer-0 query projection** with noise **1.5× the size of the matrix itself**. Every one of 10 factual and reasoning probes still produced the **same top-1 answer**.
>
> And the most interesting twist: on *"The largest animal in the ocean is the"*, the surgery pushed **`whale` up by ~70%** (9.52% → 16.25%) while **`blue` dropped** (89.08% → 81.74%). See section 3 under Results.

---

## ✨ Highlights

| | |
|---|---|
| 🩻 **Patient** | `llama3.2:1b`, Llama 3.2 1B Instruct, Q8_0 (~1.32 GB on disk) |
| 🔬 **Procedure** | Gaussian noise injected into `model.layers[0].self_attn.q_proj.weight` (2048 × 2048) |
| 💥 **Severity** | Relative weight change of **1.4999** (the matrix norm went from 74.57 to 134.47) |
| ✅ **Outcome** | **10 / 10 prompts kept the same top-1 prediction** |
| 📉 **Typical shift** | Mean absolute top-1 confidence change of about **3.4 percentage points** |
| 🖥️ **Hardware** | A single free-tier Colab Tesla T4 |

---

## 🗺️ What the notebook does

1. **Inspects the GGUF** with the `gguf` reader: 147 tensors, 33 metadata fields, about 1.236 B parameters (113 × `Q8_0`, 34 × `F32`).
2. **Loads it into 🤗 Transformers** (`gguf_file=...`), de-quantizing Q8_0 to fp32 so every weight is a plain, editable PyTorch tensor.
3. **Baselines the model.** It records the layer-0 `q_proj` weights, per-layer hidden-state statistics, and the final-token logits.
4. **Performs the surgery** with a reusable `modify_weights()` helper supporting `noise`, `scale`, and `ablation`.
5. **Measures the damage** through activation drift per layer, logit deltas, top-token distributions, and entropy.
6. **Runs a 10-prompt A/B test** of original against operated-on weights, restoring and re-applying the weights in place.

---

## 🔬 Results

### The model's architecture

| Layers | Hidden size | Heads (Q / KV) | Context | Vocab | RoPE base |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 16 | 2048 | 32 / 8 (GQA) | 131,072 | 128,256 | 500,000 |

### 1. The disturbance is felt, and then absorbed

![Propagation of the query-weight intervention across layers](assets/propagation.png)

The relative activation difference at the last token jumps to **0.28** after block 0 and peaks at **0.37** at layer 2. It then **decays steadily to about 0.22** by layer 10 and stays flat through layer 15. The network is dampening the perturbation as depth increases rather than amplifying it. The final bump to 0.31 at layer 16 is the output of the last (normalized) hidden state.

At the logit level, the **maximum absolute change is 3.48** and the **mean absolute change is 0.66** across the 128,256-token vocabulary.

### 2. Same answer, slightly different confidence

For the prompt *"The Quick Brown Fox Jumped Over The Lazy"*:

| Token | Original | After surgery |
|---|:--:|:--:|
| ` Dog` | 22.75% | **40.60%** |
| ` Bunny` | 3.69% | 7.84% |
| ` Brown` | 2.96% | 4.58% |

The top answer is unchanged, and the operated-on model is actually *more* confident about it.

### 3. 🐋 The blue ↔ whale shift

**Prompt:** `The largest animal in the ocean is the`

| Token | Original | After surgery | Change |
|---|:--:|:--:|:--:|
| ` blue` | 89.08% | 81.74% | ▼ 7.34 pts (−8.2% relative) |
| ` whale` | 9.52% | 16.25% | ▲ 6.73 pts (**+70.7% relative**) |

```
blue   original  ████████████████████████████████████████████▌  89.08%
       modified  ████████████████████████████████████████▉      81.74%

whale  original  ████▊                                           9.52%
       modified  ████████▏                                      16.25%
```

The surgery made `whale` about **1.7× more likely** while making `blue` less likely. Both tokens are halves of the same correct answer, "**blue whale**", and their combined probability barely moved:

| | blue + whale |
|---|:--:|
| Original | 98.60% |
| Modified | 97.99% |

So the probability mass **moved *within* the correct answer** instead of leaking to wrong ones. The model did not forget what the largest ocean animal is. It changed *how* it commits to the answer: slightly less eager to open with the adjective `blue`, noticeably more willing to jump straight to the noun `whale`. Entropy rose from 0.431 to 0.611, which fits a model that is now hedging a little more between two phrasings.


### 4. The 10-prompt A/B test

| Prompt | Top-1 (both models) | Original → Modified | Δ pts |
|---|:--:|:--:|:--:|
| The fastest land animal in the world is the | ` che`(etah) | 94.30% → 94.86% | +0.55 |
| A cat usually likes to drink | ` water` | 27.09% → 27.45% | +0.37 |
| **The largest animal in the ocean is the** | ` blue`(whale) | 89.08% → 81.74% | −7.33 |
| The chemical formula of water is | ` H`(₂O) | 83.93% → 78.82% | −5.12 |
| The Earth revolves around the | ` Sun` | 78.78% → 75.91% | −2.87 |
| Neural networks learn by adjusting their | ` weights` | 24.90% → 24.82% | −0.08 |
| A doctor works in a | ` hospital` | 21.95% → 25.29% | +3.34 |
| It was raining heavily, so Mary opened her | ` umbrella` | 57.93% → 48.08% | −9.85 |
| The programmer found a bug, so she started | ` to` | 22.10% → 22.86% | +0.76 |
| The scientist opened the laboratory door and discovered | ` that` | 51.62% → 47.65% | −3.98 |

**Prediction changed: 0 / 10.** In several cases (cheetah, cat, doctor, programmer) the model got *more* confident.

---

## 💡 Takeaways

- **Robustness is real.** A perturbation larger than the weights it hits, applied at the very first attention layer, did not flip a single top-1 prediction in this test set.
- **Probability can move *within* a correct answer.** On the ocean prompt, `whale` gained ~70% while `blue` lost confidence, and the pair together stayed at ~98%.
- **The network damps rather than amplifies.** Activation drift peaks within the first few layers and shrinks with depth.
- **Surgery is detectable even when behavior isn't.** Logits and entropy moved measurably (entropy rose on 6 of 10 prompts), which is a useful reminder that "same top-1" does not mean "same model".
- **GGUF is a perfectly good surgical table.** Q8_0 weights de-quantize cleanly into editable PyTorch tensors, so no conversion back to safetensors is needed to experiment.

---

**Stack:** PyTorch 2.15 · Transformers 5.24 · gguf 0.19 · Python 3.13 · Colab Tesla T4

---

## 📜 License and credits

Model weights are derived from **Meta's Llama 3.2 1B Instruct** and are subject to the [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/). Notebook code is yours to license as you see fit.