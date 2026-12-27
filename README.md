# ConceptDesk

A mixing desk for a language model's residual stream. Every word in the vocabulary is a knob. Turn up
`ocean`, turn down `corporate`, add a cloud like `terse,brief,blunt`, and the model's generation follows. You can do
this live in a chat, or export the mix as a llama.cpp control vector and run it at full inference speed.

```
python desk.py chat --model unsloth/Qwen3-14B-bnb-4bit --layer 20
[no knobs] > :knob sad,melancholy,lonely 0.25
[sad,melancholy,lonely +0.25] > Describe a city you would like to visit.
```

No gradients, no contrastive prompt pairs, no training. It runs on a 12 GB RTX 3060 with a 14B model in 4-bit,
which can't be backpropagated on that card.

## How a knob works

For a word w with unembedding row u_w (times the final-norm gain), the knob direction at layer l is

    d_w = unit( u_w - mean_{2000 common words} u )                        (lens u, the default)
    d_w = unit( u_w W_l - mean_{2000 common words} u W_l )                (lens W)

and a knob at strength s adds `s * median|h_l| * d_w` to the input of block l at every position. Knobs add.
A cloud `a,b,c` averages the unit directions of its words.

`W_l = Cov(h_L, h_l) (Sigma_l + lambda I)^{-1}` is the forward-only regression lens: by Stein's lemma it is the
average Jacobian dh_L/dh_l when h_l is Gaussian, and it can be fitted from forward passes alone
(`python desk.py fit`, 11 minutes for Qwen3-14B in 4-bit on an RTX 3060, peak 10.7 GB). The evidence for both lenses is in
[BlackBoxLens](https://github.com/anttiluode/BlackBoxLens) (Qwen3-1.7B, 24 words, 6 prompts, a chance-controlled
topic judge):

| steering success, best strength | layer 14 | layer 20 |
|---|---|---|
| backprop Jacobian lens J | 0.70 | 0.86 |
| **lens u** (no fit) | 0.60 | **0.91** |
| lens W (forward fit) | 0.49 | 0.82 |
| random direction | 0.01 | 0.03 |

So for single words the free lens u is as good as anything tested, and it's the default. Subtracting the
vocabulary mean does most of the work: it removes the shared "say a common word" component.

## The thermostat

W does have one thing u lacks: a calibrated readout. `(u W) . h_l` is W's linear prediction of the concept's
logit contribution, and `d' Sigma d` is its variance on ordinary text. So

    z_t = d_W . (h_t - mu) / sqrt(d_W' Sigma d_W)

measures how much of the concept is present at each token, in standard deviations of normal text. `:hold ocean 2`
runs a PI controller on z_t, pushing harder when the model drifts off the concept and backing off when it's there,
instead of pushing at one fixed strength.

## Style clouds on Qwen3-14B (4-bit)

Contrasts as normalised knobs `pos|neg` at strength s (so u and W push with equal norm), 4 chat prompts, judged by
the unsteered model as an A/B choice in both orders (nats, positive = toward the target). Change from unsteered at
s 0.3:

| | terse | sad | skeptic | pirate |
|---|---|---|---|---|
| 14B layer 28 (70%), u / W | -0.1 / +1.8 | +1.8 / +5.7 | +2.4 / +7.0 | +2.8 / +4.3 |
| 14B layer 20 (50%), u / W | +1.0 / -1.2 | +1.0 / +4.3 | +1.2 / +2.2 | +1.7 / +3.7 |
| 1.7B layer 20 (70%), u / W | -4.2 / -1.4 | +16.2 / +16.1 | +0.4 / +7.8 | +6.7 / +5.5 |
| 1.7B layer 14 (50%), u / W | -2.4 / +0.1 | +8.1 / +22.2 | +2.7 / +7.3 | +1.1 / +2.0 |

Style moves little at s <= 0.3 on 14B, and W tends to move it more than u (most cells), the reverse of
single-word steering. Four prompts per cell: a lead, not a result. Larger strengths are untested.

## What the desk can change besides words

Two experiments in [BlackBoxLens](https://github.com/anttiluode/BlackBoxLens) (stages 6-7) used these knobs on
Qwen3-14B:

- **Concept swap.** On "The capital of the country where the Eiffel Tower stands is", swapping the unspoken
  *France* for *Japan* at layer 20 (read the old concept's amount, write it as the new one) makes the model answer
  "Tokyo". Over 20 two-hop prompts the answer flips on up to 89% (0.69 by the strict top-1 rule) without the model
  saying the swapped word. Lens u, no fit needed.
- **Depth decides saying vs doing.** At ~70% depth pushes tend to turn into words (the bridge word in the swap,
  "Actually, ..." on false premises); at ~50% the swap changes the answer without the word appearing. (A claimed
  gain in skepticism at 50% turned out to be a scoring bug and is withdrawn; see BlackBoxLens stage 7.)

## Thermostat on 14B

Concept *ocean*, layer 28, 4 prompts, 80 tokens:

| | sensor z (median) | push (median) | "ocean" said |
|---|---|---|---|
| none | -0.16 | 0 | 0/4 |
| fixed 0.15 / 0.30 | -0.09 / +0.34 | 0.15 / 0.30 | 0/4, 4/4 |
| hold z = 2 / 4 | +1.31 / +3.33 | 0.53 / 0.83 | 4/4, 4/4 |

The W sensor rises with the push, and the controller finds its own strength (stronger than the fixed values tried).
It lands near z = 4 and undershoots z = 2. At hold 4 the model changed its answer from Kyoto to "the oceanic ...
city of Sydney". The push cap is 1.0 by default; at high holds text can degrade, lower it (`desk.pi['amax']`).

## Commands

```
python desk.py fit    --model M --layers 20,28           # once per model: W, Sigma, mean state, median |h|
python desk.py gen    --model M --layer 20 --knobs "ocean=0.3" --prompt "..." --scales 0,1
python desk.py chat   --model M --layer 20 [--lens W] [--raw]
python desk.py export --model M --layer 20 --knobs "terse,brief=0.3 verbose,lengthy=-0.3" --out terse.gguf
python clouds.py      --model M --layer 28                # the style-cloud check above
python thermo.py      --model M --layer 28 --word ocean   # the thermostat check above
```

Chat commands: `:knob WORDS S`, `:knobs`, `:clear`, `:hold WORDS Z` / `:hold off`, `:lens u|W`, `:raw`,
`:reset`, `:new N`, `:export FILE.gguf`, `:q`.

Lens u needs no fit: without one, the desk calibrates `median|h_l|` (the strength unit) from 32 passages on first use.
The thermostat and lens W need the full fit.

llama.cpp: the exported GGUF holds one tensor `direction.{l-1}`. llama.cpp adds it to the output of block l-1,
which is the input of block l, the same place the desk pushes. It's already scaled, so
`llama-cli -m model.gguf --control-vector terse.gguf` uses it as is. Checked against llama.cpp's source (the loader reads tensors
by name; `build_cvec(cur, il)` adds `direction.il` after 0-based block il) and by reading the written file back;
not yet run inside llama.cpp.

## Requirements

PyTorch with CUDA, transformers, bitsandbytes (for 4-bit checkpoints), datasets (WikiText-103 for the fit), gguf
(export). Tested with Qwen3-1.7B (bf16) and unsloth/Qwen3-14B-bnb-4bit on an RTX 3060 12 GB.

## Limits

- Lens u and lens W were compared on single concrete nouns on one 1.7B model. On 14B and for style clouds, the
  comparison above is exploratory, with no predictions committed in advance.
- Steering with unembedding directions is not new in itself. What's new here is the measurement: it beats the
  forward-fit and matches the backprop lens once the vocabulary mean is removed. The W-based thermostat is
  also new.
- Push strengths above about 0.5 x median|h| break fluency at layer 14, and above about 0.3 at layer 20.

Antti Luode with Claude (Opus 5.5), December 2026. MIT License.
