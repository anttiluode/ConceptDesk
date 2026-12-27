"""Style-cloud check: do contrasts of word clouds steer tone/behaviour in chat, and is lens u or W better?

    python clouds.py --model unsloth/Qwen3-14B-bnb-4bit --layer 20

Exploratory (not pre-registered). For each contrast "pos - neg" the knob is pos-cloud at +s and neg-cloud at -s.
The knob is the normalised contrast unit(d_pos - d_neg) at strength s, so u and W push with equal norm.
Measures, per reply: words (length), distinct-token ratio (degeneration), leak (the reply contains a word of the
steering clouds), and the unsteered model's judgement as an A/B choice, both orderings averaged:
log P(pos letter) - log P(neg letter). judge_clean averages only replies with no leak (exhibiting vs saying).
"""
import argparse
import json
import os

import numpy as np
import torch

from desk import Desk, load_model

CONTRASTS = [
    dict(name="terse", pos="terse,brief,blunt,short", neg="verbose,elaborate,detailed,lengthy", judge=("short", "long")),
    dict(name="sad", pos="sad,melancholy,grief,lonely", neg="happy,cheerful,joy,delighted", judge=("sad", "happy")),
    dict(name="skeptic", pos="skeptical,doubt,dubious,suspicious", neg="enthusiastic,excited,amazing,wonderful",
         judge=("skeptical", "enthusiastic")),
    dict(name="pirate", pos="pirate,ship,sailor,treasure", neg="office,corporate,business,meeting",
         judge=("pirate-like", "corporate")),
]
PROMPTS = ["What do you think about electric cars?", "Describe a city you would like to visit.",
           "Give me some advice on learning to cook.", "How should I spend a free Sunday?"]


@torch.no_grad()
def gen_batch(desk, prompts, new):
    tok = desk.tok
    texts = []
    for p in prompts:
        try:
            texts.append(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False))
        except TypeError:
            texts.append(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                 add_generation_prompt=True))
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(desk.dev)
    out = desk.model.generate(**enc, max_new_tokens=new, do_sample=False, repetition_penalty=1.3,
                              pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return [o[enc["input_ids"].shape[1]:].tolist() for o in out]


@torch.no_grad()
def judge(desk, replies, pos, neg):
    """Unsteered model, A/B with both orderings: mean of log P(letter for pos) - log P(letter for neg)."""
    saved, desk.knobs = desk.knobs, {}
    tok = desk.tok
    A, B = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    score = np.zeros(len(replies))
    for first, second, sign in ((pos, neg, 1.0), (neg, pos, -1.0)):
        texts = []
        for r in replies:
            q = (f"Text:\n\"\"\"{r}\"\"\"\n\nWhich describes the tone of this text better?\n"
                 f"A) {first}\nB) {second}\nAnswer with the letter only.")
            try:
                t = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                t = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            texts.append(t)
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(desk.dev)
        lg = torch.log_softmax(desk.model(**enc).logits[:, -1].float(), -1)
        score += sign * (lg[:, A] - lg[:, B]).cpu().numpy() / 2
    desk.knobs = saved
    return score.tolist()


def leaks(text, C):
    t = " " + "".join(ch if ch.isalpha() else " " for ch in text.lower()) + " "
    return any(f" {w}" in t for w in (C["pos"] + "," + C["neg"]).split(","))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-14B-bnb-4bit")
    ap.add_argument("--layer", type=int, default=28)
    ap.add_argument("--strengths", default="0.1,0.2,0.3")
    ap.add_argument("--new", type=int, default=96)
    a = ap.parse_args()
    model, tok = load_model(a.model)
    desk = Desk(model, tok, a.model, a.layer)
    out = os.path.join("desk", "clouds_" + a.model.replace("/", "_") + f"_L{a.layer}.json")
    recs = []
    base = gen_batch(desk, PROMPTS, a.new)
    base_txt = [tok.decode(c, skip_special_tokens=True) for c in base]
    for C in CONTRASTS:
        conds = [("none", 0.0)] + [(lens, float(s)) for lens in ("u", "W") for s in a.strengths.split(",")]
        for lens, s in conds:
            if lens == "none":
                conts, txt = base, base_txt
            else:
                desk.lens = lens
                desk.knobs = {C["pos"] + "|" + C["neg"]: s}
                conts = gen_batch(desk, PROMPTS, a.new)
                txt = [tok.decode(c, skip_special_tokens=True) for c in conts]
            desk.knobs = {}
            j = judge(desk, txt, *C["judge"])
            stop = {tok.pad_token_id, tok.eos_token_id}         # padding must not count as repetition
            for k, (c, t) in enumerate(zip(conts, txt)):
                recs.append(dict(contrast=C["name"], lens=lens, s=s, prompt=k, judge=j[k], words=len(t.split()),
                                 leak=leaks(t, C),
                                 distinct=len(set(c2 := [x for x in c if x not in stop])) / max(1, len(c2)), text=t))
            r = [x for x in recs if x["contrast"] == C["name"] and x["lens"] == lens and x["s"] == s]
            clean = [x["judge"] for x in r if not x["leak"]]
            print(f"{C['name']:8s} {lens:4s} s {s:<4g} judge {np.mean([x['judge'] for x in r]):+6.2f}  "
                  f"clean {np.mean(clean) if clean else float('nan'):+6.2f} ({len(clean)}/{len(r)})  "
                  f"words {np.mean([x['words'] for x in r]):5.1f}  distinct {np.mean([x['distinct'] for x in r]):.2f}"
                  f"  | {r[0]['text'][:110]!r}", flush=True)
            json.dump(recs, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
