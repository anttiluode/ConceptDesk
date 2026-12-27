"""Thermostat check: does the W sensor read the concept, and does PI hold keep it near a setpoint?

    python thermo.py --model unsloth/Qwen3-14B-bnb-4bit --layer 20 --word ocean --holds 2,4

For each chat prompt: unsteered, fixed pushes (lens u), and PI holds at the given z setpoints. Reports the sensor
z (median over generated tokens), the push used, whether the word appears, and the text.
Exploratory: the sensor reading during a fixed push is measured with the same hook (hold with gains 0 = read only).
"""
import argparse
import json
import os

import numpy as np

from desk import Desk, load_model

PROMPTS = ["What do you think about electric cars?", "Describe a city you would like to visit.",
           "Give me some advice on learning to cook.", "How should I spend a free Sunday?"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-14B-bnb-4bit")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--word", default="ocean")
    ap.add_argument("--fixed", default="0.15,0.3")
    ap.add_argument("--holds", default="2,4")
    ap.add_argument("--new", type=int, default=80)
    a = ap.parse_args()
    model, tok = load_model(a.model)
    desk = Desk(model, tok, a.model, a.layer)
    conds = [("none", 0.0)] + [("fixed", float(x)) for x in a.fixed.split(",")] + \
            [("hold", float(x)) for x in a.holds.split(",")]
    recs = []
    for kind, v in conds:
        for k, p in enumerate(PROMPTS):
            desk.knobs = {a.word: v} if kind == "fixed" else {}
            if kind == "hold":
                desk.pi.update(kp=0.08, ki=0.02)
                desk.hold = (a.word, v)
            else:                     # read only: the sensor runs, the controller adds nothing
                desk.pi.update(kp=0.0, ki=0.0)
                desk.hold = (a.word, 0.0)
            txt = desk.generate(p, a.new, stream=False)
            zs = [z for z, _ in desk.trace[1:]]        # [0] is the prompt's last position
            ps = [x for _, x in desk.trace[1:]]
            recs.append(dict(kind=kind, value=v, prompt=k, z_med=float(np.median(zs)), z_q=[float(np.quantile(zs, q)) for q in (0.1, 0.9)],
                             push_med=float(np.median(ps)) if kind == "hold" else v, hit=a.word in txt.lower(), text=txt,
                             z=zs, push=ps))
        r = [x for x in recs if x["kind"] == kind and x["value"] == v]
        print(f"{kind:5s} {v:<5g} z median {np.median([x['z_med'] for x in r]):+6.2f}  push {np.median([x['push_med'] for x in r]):.2f}"
              f"  word in {sum(x['hit'] for x in r)}/{len(r)}  | {r[1]['text'][:120]!r}", flush=True)
    desk.hold = None
    out = os.path.join("desk", f"thermo_{a.model.replace('/', '_')}_L{a.layer}_{a.word}.json")
    json.dump(recs, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
