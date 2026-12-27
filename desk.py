"""Concept mixing desk: gradient-free steering knobs for every word, from one forward-only fit.

    python desk.py fit    --model unsloth/Qwen3-14B-bnb-4bit --layers 20,28
    python desk.py gen    --model ... --layer 20 --knobs "ocean=0.3" --prompt "The best thing about my job is that"
    python desk.py chat   --model ... --layer 20            # live REPL, knobs adjustable mid-conversation
    python desk.py export --model ... --layer 20 --knobs "terse,blunt=0.3 verbose,polite=-0.3" --out terse.gguf

fit: W_l = Cov(h_{L,t}, h_{l,t}) (Sigma_l + lambda I)^{-1} under torch.no_grad(), 2 folds of WikiText train
passages, ridge by cross-fold R2 (stage 4 of this repo). Works on a 4-bit model that cannot be backpropagated on a
12 GB card. Saved per layer: W, Sigma, mean state, median |h_l|, the reference-vocabulary mean of u W.

A knob is a word (or a comma-separated cloud of words, averaged) with a strength a: it adds
a * median|h_l| * d to the input of block l at every position, where d = unit(u W - mean_ref(u W)).
Knobs add up, so "ocean=0.3 melancholy=0.2 modern=-0.2" is a mix.

Thermostat (chat, :hold z): the same d is also a sensor. d . h_l is W's linear prediction of the concept's logit
contribution; z_t = d . (h_t - mu) / sqrt(d' Sigma d) is that in calibration standard deviations. A PI controller
sets the push at each new token to keep z_t near the setpoint instead of pushing at a fixed strength.

export: llama.cpp control-vector GGUF (tensor direction.{l-1}, added to the output of block l-1 = input of block l,
same place as here), already scaled, usable with llama-cli --control-vector file.gguf.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T, T0 = 144, 16          # passage length; first 16 positions (attention-sink region) left out of the fit


def passages(tok, n, seed=0):
    """n WikiText-103 train paragraphs, first T tokens each (fixed seed)."""
    import random
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    paras = [t.strip() for t in ds["text"] if len(t.strip()) >= 1000 and not t.strip().startswith("=")]
    random.Random(seed).shuffle(paras)
    out = []
    for p in paras:
        ids = tok.encode(p, add_special_tokens=False)
        if len(ids) >= T:
            out.append(ids[:T])
        if len(out) == n:
            break
    return out


def parts(model):
    """base model, decoder layers, input embedding, final norm, output head (Qwen / Llama layout)."""
    base = model.model
    return base, base.layers, model.get_input_embeddings(), base.norm, model.get_output_embeddings()


def out_tensor(o):
    return o[0] if isinstance(o, tuple) else o


def replace_out(o, new):
    return (new,) + tuple(o[1:]) if isinstance(o, tuple) else new


def pick_words(tok, n, minlen=3, maxlen=12):
    """First n single-token lowercase ASCII words with a leading space: the reference vocabulary."""
    ids, words, seen = [], [], set()
    for i in range(len(tok)):
        s = tok.decode([i])
        if not s.startswith(" "):
            continue
        w = s[1:]
        if minlen <= len(w) <= maxlen and w.isascii() and w.isalpha() and w.islower() and w not in seen:
            seen.add(w)
            ids.append(i)
            words.append(w)
            if len(ids) >= n:
                break
    return ids, words
RIDGE = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def slug(model_id):
    return re.sub(r"[^A-Za-z0-9.-]+", "_", model_id)


def store(model_id):
    p = os.path.join(HERE, "desk", slug(model_id))
    os.makedirs(p, exist_ok=True)
    return p


def load_model(model_id, dev="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    kw = dict(dtype=torch.bfloat16, use_kernels=False)
    if "bnb" in model_id or "4bit" in model_id:
        kw["device_map"] = {"": 0}      # quantization config ships with the checkpoint
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    except TypeError:
        kw["torch_dtype"] = kw.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    if "device_map" not in kw:
        model.to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


class HeadRows:
    """Unembedding rows times the final-norm gain, fetched row by row: head[ids] -> (len(ids), d) fp32 on CPU.
    Never materialises the whole fp32 head (3.1 GB for a 152k x 5120 vocabulary)."""
    def __init__(self, weight, gain):
        if hasattr(weight, "quant_state"):          # 4-bit head: dequantize once, keep in bf16
            import bitsandbytes.functional as F
            weight = F.dequantize_4bit(weight.data, weight.quant_state).to(torch.bfloat16)
        self.w, self.g = weight, gain.float().cpu()
        self.shape = (weight.shape[0], weight.shape[1])

    def __getitem__(self, ids):
        single = isinstance(ids, int)
        ids = [ids] if single else list(ids)
        r = self.w[torch.tensor(ids, device=self.w.device)].float().cpu() * self.g[None]
        return r[0] if single else r


def head_weight(model):
    _, _, _, norm, head = parts(model)
    return HeadRows(head.weight, norm.weight)


# ---------------------------------------------------------------- fit

@torch.no_grad()
def moments(model, tok, layers_l, per_fold, dev, batch, log, quick=False):
    base, layers, emb, _, _ = parts(model)
    d = model.config.hidden_size
    P = passages(tok, 2 * per_fold)
    folds = [P[0::2], P[1::2]]
    grab = {}
    want = sorted(set([l - 1 for l in layers_l] + [len(layers) - 1]))
    hk = [layers[i].register_forward_hook(lambda m, inp, o, i=i: grab.__setitem__(i, out_tensor(o))) for i in want]
    acc, shift, norms = [], None, {l: [] for l in layers_l}
    t0 = time.time()
    for f in range(2):
        a = {l: dict(XX=None if quick else torch.zeros(d, d, device=dev),
                     ZX=None if quick else torch.zeros(d, d, device=dev), sx=torch.zeros(d, device=dev))
             for l in layers_l}
        sz, zz, n = torch.zeros(d, device=dev), 0.0, 0
        for i in range(0, len(folds[f]), batch):
            ids = torch.tensor(folds[f][i:i + batch], device=dev)
            grab.clear()
            base(input_ids=ids, use_cache=False)
            Z = grab[len(layers) - 1][:, T0:].float().reshape(-1, d)
            Xs = {l: grab[l - 1][:, T0:].float().reshape(-1, d) for l in layers_l}
            if shift is None:
                shift = ({l: Xs[l].mean(0) for l in layers_l}, Z.mean(0))
            Z = Z - shift[1]
            for l in layers_l:
                X = Xs[l]
                if f == 0:
                    norms[l].append(X.norm(dim=1).cpu())
                X = X - shift[0][l]
                a[l]["sx"] += X.sum(0)
                if quick:
                    continue
                a[l]["XX"].addmm_(X.T, X)
                a[l]["ZX"].addmm_(Z.T, X)
            sz += Z.sum(0)
            zz += float((Z * Z).sum())
            n += Z.shape[0]
            if quick:
                continue
            if (i // batch) % 16 == 0:
                log(f"  fold {f} passage {i + batch}/{len(folds[f])} ({time.time() - t0:.0f}s)")
        for l in layers_l:
            mx, mz = a[l]["sx"] / n, sz / n
            if quick:
                a[l] = dict(mx=(mx + shift[0][l]).cpu())
                continue
            a[l] = dict(S=(a[l]["XX"] / n - torch.outer(mx, mx)).cpu().double(),
                        C=(a[l]["ZX"] / n - torch.outer(mz, mx)).cpu().double(),
                        czz=zz / n - float((mz * mz).sum()), mx=(mx + shift[0][l]).cpu())
        acc.append(a)
    for h in hk:
        h.remove()
    med = {l: float(torch.cat(norms[l]).median()) for l in layers_l}
    return acc, med


def ridge(S, C, al):
    d = S.shape[0]
    A = S + al * torch.diagonal(S).sum() / d * torch.eye(d, dtype=S.dtype, device=S.device)
    return torch.cholesky_solve(C.T.contiguous(), torch.linalg.cholesky(A)).T


def cmd_fit(a):
    dev = "cuda"
    out = store(a.model)
    log = logger(os.path.join(out, "log.txt"))
    model, tok = load_model(a.model, dev)
    L = model.config.num_hidden_layers
    layers_l = [int(x) for x in a.layers.split(",")]
    if a.quick:
        a.per_fold = 16
    log(f"fit {a.model}: {L} layers, d {model.config.hidden_size}, layers {layers_l}, 2 x {a.per_fold} passages, "
        f"VRAM {torch.cuda.memory_allocated() / 1e9:.1f} GB after load")
    t0 = time.time()
    acc, med = moments(model, tok, layers_l, a.per_fold, dev, a.batch, log, quick=a.quick)
    log(f"moments done in {time.time() - t0:.0f}s, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    meta = dict(n_layers=L, model_type=model.config.model_type, model=a.model)
    del model
    torch.cuda.empty_cache()
    if a.quick:            # lens u only: strength unit and mean state, no W, no Sigma, no thermostat
        for l in layers_l:
            torch.save(dict(W=None, S=None, mu=(acc[0][l]["mx"] + acc[1][l]["mx"]) / 2, med=med[l], **meta),
                       os.path.join(out, f"L{l}.pt"))
            log(f"layer {l} (quick): median |h| {med[l]:.1f}")
        return
    for l in layers_l:
        cv = {}
        for al in RIDGE:
            r2 = []
            for f in range(2):
                W = ridge(acc[f][l]["S"], acc[f][l]["C"], al)
                S2, C2, c2 = acc[1 - f][l]["S"], acc[1 - f][l]["C"], acc[1 - f][l]["czz"]
                mse = c2 - 2 * float((W * C2).sum()) + float(((W @ S2) * W).sum())
                r2.append(1 - mse / c2)
            cv[al] = float(np.mean(r2))
        best = max(cv, key=cv.get)
        S = (acc[0][l]["S"] + acc[1][l]["S"]) / 2
        C = (acc[0][l]["C"] + acc[1][l]["C"]) / 2
        W = ridge(S, C, best).float().cpu()
        # Sigma stays fp32: variances of the massive residual coordinates overflow fp16 (> 65504)
        torch.save(dict(W=W.half(), S=S.float(), mu=((acc[0][l]["mx"] + acc[1][l]["mx"]) / 2).float(),
                        med=med[l], alpha=best, cv_r2=cv, **meta),
                   os.path.join(out, f"L{l}.pt"))
        log(f"layer {l}: ridge alpha {best:g}, cross-fold R2 {cv[best]:.3f}, median |h| {med[l]:.1f}")
    log(f"fit total {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- knobs

def logger(path):
    f = open(path, "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()
    return log


def load_layer(model_id, l, model=None, tok=None):
    p = os.path.join(store(model_id), f"L{l}.pt")
    if not os.path.exists(p) and model is not None:
        # lens u needs no fit: only the strength unit median|h_l| and the mean state, from 32 passages
        print(f"no fit for layer {l}: quick calibration (32 passages) for lens u")
        acc, med = moments(model, tok, [l], 16, next(model.parameters()).device, 4, print, quick=True)
        torch.save(dict(W=None, S=None, mu=(acc[0][l]["mx"] + acc[1][l]["mx"]) / 2, med=med[l],
                        n_layers=model.config.num_hidden_layers, model_type=model.config.model_type, model=model_id), p)
    if not os.path.exists(p):
        sys.exit(f"no fit for layer {l}: run  python desk.py fit --model {model_id} --layers {l} [--quick]")
    D = torch.load(p)
    for k in ("W", "S"):
        D[k] = None if D[k] is None else D[k].float()
    return D


FORMS = (lambda w: " " + w, lambda w: " " + w.capitalize(), lambda w: w)


def word_rows(tok, word):
    """[(token id, form index)] for the single-token forms ' word', ' Word', 'word'; falls back to the first
    sub-token of ' word' (form 0)."""
    rows = []
    for k, f in enumerate(FORMS):
        ids = tok.encode(f(word), add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in [r for r, _ in rows]:
            rows.append((ids[0], k))
    if not rows:
        ids = tok.encode(" " + word, add_special_tokens=False)
        print(f"  note: '{word}' is {len(ids)} tokens, using its first piece '{tok.decode(ids[:1])}'")
        rows = [(ids[0], 0)]
    return rows


def ref_means(head, tok, n_ref=2000):
    """Mean readout vector of the 2000 reference words, separately for each form, so a form is centred against
    its own kind ('ocean' with no leading space against other no-space tokens)."""
    _, words = pick_words(tok, n_ref)
    out = []
    for f in FORMS:
        ids = [i[0] for i in (tok.encode(f(w), add_special_tokens=False) for w in words) if len(i) == 1]
        out.append(head[ids].mean(0))
    return torch.stack(out)


def parse_knobs(spec):
    """'ocean=0.3 terse,blunt=0.2 modern=-0.2 terse|verbose=0.2' -> [(['ocean'], 0.3), ...]
    ('a|b' is a contrast knob, kept whole)"""
    out = []
    for term in spec.split():
        w, _, s = term.partition("=")
        out.append(([x for x in w.split(",") if x], float(s) if s else 0.3))
    return out


def knob_vector(head, tok, D, spec, lens, ref_u):
    """spec 'a,b,c' -> cloud direction; 'a,b|c,d' -> contrast unit(d_ab - d_cd), so a contrast at strength s
    pushes with norm s whatever the angle between its two sides."""
    if isinstance(spec, (list, tuple)):
        spec = ",".join(spec)
    if "|" in spec:
        p, n = spec.split("|", 1)
        d = cloud_vector(head, tok, D, p.split(","), lens, ref_u) - cloud_vector(head, tok, D, n.split(","), lens, ref_u)
        return d / d.norm()
    return cloud_vector(head, tok, D, spec.split(","), lens, ref_u)


def cloud_vector(head, tok, D, words, lens, ref_u):
    """Unit direction for a word cloud. lens 'u': u - mean_ref(u) (no fit needed; best single-word steering in
    BlackBoxLens stage 5). lens 'W': (u - mean_ref(u)) W = u W - mean_ref(u W) (forward-only regression lens)."""
    if lens == "W" and D["W"] is None:
        sys.exit("lens W needs a full fit (this layer has a quick fit only)")
    ds = []
    for w in words:
        for r, k in word_rows(tok, w):
            d = head[r] - ref_u[k]
            d = d if lens == "u" else d @ D["W"]
            ds.append(d / d.norm())
    d = torch.stack(ds).mean(0)
    return d / d.norm()


class Desk:
    def __init__(self, model, tok, model_id, l, lens="u"):
        self.model, self.tok, self.l, self.lens = model, tok, l, lens
        self.D = load_layer(model_id, l, model, tok)
        self.head = head_weight(model)
        self.ref_u = ref_means(self.head, tok)
        self.UW_cache = {}
        self._push = (None, None)             # (key, device tensor)
        self._sensor = {}
        self.knobs = {}                       # name -> strength
        self.hold = None                      # (name, z_target) for the thermostat
        self.pi = dict(kp=0.08, ki=0.02, amax=1.0, integ=0.0)
        self.trace = []
        self.h = parts(model)[1][l - 1].register_forward_hook(self.hook)
        self.dev = next(model.parameters()).device

    def direction(self, words, lens=None):
        key = (lens or self.lens, ",".join(words))
        if key not in self.UW_cache:
            self.UW_cache[key] = knob_vector(self.head, self.tok, self.D, key[1], key[0], self.ref_u)
        return self.UW_cache[key]

    def push(self, h):
        key = (self.lens, tuple(sorted(self.knobs.items())))
        if self._push[0] != key:
            v = torch.zeros(self.head.shape[1])
            for name, s in self.knobs.items():
                v += s * self.D["med"] * self.direction(name.split(","))
            self._push = (key, v.to(h.device, h.dtype))
        return self._push[1]

    def sensor(self, words, device):
        """Readout: the W filter (u W, mean-removed) predicts the concept's logit contribution from h_l.
        Returns (filter, mean state, push direction, sd of the readout on calibration text), cached."""
        key = (self.lens, ",".join(words))
        if key not in self._sensor:
            if self.D["S"] is None:
                sys.exit(":hold needs a full fit (W and Sigma), not a quick one")
            d = self.direction(words, "W")
            sd = float(torch.sqrt(d @ self.D["S"] @ d))
            self._sensor[key] = (d.to(device), self.D["mu"].to(device), self.direction(words).to(device), sd)
        return self._sensor[key]

    def hook(self, m, i, o):
        h = out_tensor(o)
        v = self.push(h)
        if self.hold is not None:
            name, zt = self.hold
            d_dev, mu, p_dev, sd = self.sensor(name.split(","), h.device)
            z = float(((h[:, -1].float() - mu) @ d_dev).mean()) / sd
            e = zt - z
            self.pi["integ"] = float(np.clip(self.pi["integ"] + e, 0.0, 50.0))   # one-sided: no windup below 0
            a = float(np.clip(self.pi["kp"] * e + self.pi["ki"] * self.pi["integ"], 0.0, self.pi["amax"]))
            self.trace.append((z, a))
            add = torch.zeros_like(h)
            add[:, -1] = (a * self.D["med"] * p_dev).to(h.dtype)   # each new position gets its own push
            return replace_out(o, h + v + add)
        return replace_out(o, h + v) if self.knobs else o

    @torch.no_grad()
    def generate(self, text, new=80, chat=True, history=None, stream=True):
        tok = self.tok
        if chat:
            msgs = (history or []) + [{"role": "user", "content": text}]
            try:
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            prompt = text
        enc = tok(prompt, return_tensors="pt", add_special_tokens=not chat).to(self.dev)
        self.trace, self.pi["integ"] = [], 0.0
        kw = dict(max_new_tokens=new, do_sample=False, repetition_penalty=1.3, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        if stream:
            from transformers import TextStreamer
            kw["streamer"] = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        out = self.model.generate(**enc, **kw)
        return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


# ---------------------------------------------------------------- commands

def cmd_gen(a):
    model, tok = load_model(a.model)
    desk = Desk(model, tok, a.model, a.layer, a.lens)
    knobs = parse_knobs(a.knobs) if a.knobs else []
    scales = [float(x) for x in a.scales.split(",")]
    for sc in scales:
        desk.knobs = {",".join(w): s * sc for w, s in knobs}
        print(f"\n=== layer {a.layer}, knobs x{sc:g}: {desk.knobs or 'none'}")
        desk.generate(a.prompt, a.new, chat=not a.raw)


def cmd_export(a, head=None, tok=None):
    import gguf
    D = load_layer(a.model, a.layer)
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    head = head if head is not None else load_head(a.model)
    ref_u = ref_means(head, tok)
    v = torch.zeros(head.shape[1])
    for words, s in parse_knobs(a.knobs):
        v += s * D["med"] * knob_vector(head, tok, D, ",".join(words), a.lens, ref_u)
    arch = "controlvector"
    w = gguf.GGUFWriter(a.out, arch)
    w.add_string(f"{arch}.model_hint", D["model_type"])
    w.add_uint32(f"{arch}.layer_count", D["n_layers"])
    # llama.cpp: direction.k is added after (0-based) block k (build_cvec(cur, il)); we push after block l-1
    w.add_tensor(f"direction.{a.layer - 1}", v.numpy().astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: direction.{a.layer - 1}, |v| {float(v.norm()):.2f} (median |h_l| {D['med']:.1f}); "
          f"llama-cli -m <{D['model']} as GGUF> --control-vector {a.out}")


def load_head(model_id):
    """Unembedding x final-norm gain from the checkpoint files, without building the model."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    p = snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json"])
    head = norm = emb = None
    for f in sorted(os.listdir(p)):
        if not f.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(p, f), "pt") as s:
            for k in s.keys():
                if k == "lm_head.weight":
                    head = s.get_tensor(k)
                elif k == "model.norm.weight":
                    norm = s.get_tensor(k)
                elif k == "model.embed_tokens.weight":
                    emb = s.get_tensor(k)
    head = head if head is not None else emb
    if head.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        sys.exit("the checkpoint's lm_head is quantized; export from an unquantized or head-unquantized checkpoint")
    return HeadRows(head, norm)


HELP = """commands:
  :knob A,B|C,D S         contrast knob: unit(cloud A,B - cloud C,D)
  :knob WORD[,WORD..] S   set a knob (S = strength in median |h| units, 0 removes)   e.g. :knob ocean 0.3
  :knobs                  list knobs            :clear   remove all knobs
  :hold WORD[,WORD..] Z   thermostat: keep the concept at Z calibration SDs   :hold off
  :lens u|W               u = unembedding (default, no fit), W = forward-fit regression lens
  :raw                    toggle raw completion (no chat template, good for base-model style text)
  :reset                  forget the conversation        :new N   max new tokens
  :export FILE.gguf       write the current knobs as a llama.cpp control vector
  :q                      quit"""


def cmd_chat(a):
    model, tok = load_model(a.model)
    desk = Desk(model, tok, a.model, a.layer, a.lens)
    if a.knobs:
        desk.knobs = {",".join(w): s for w, s in parse_knobs(a.knobs)}
    hist, raw, new = [], a.raw, a.new
    print(HELP)
    while True:
        try:
            line = input(f"\n[{', '.join(f'{k} {v:+g}' for k, v in desk.knobs.items()) or 'no knobs'}"
                         f"{' | hold ' + desk.hold[0] + ' ' + str(desk.hold[1]) if desk.hold else ''}] > ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line.startswith(":"):
            c = line[1:].split()
            if c[0] == "q":
                break
            elif c[0] == "knob" and len(c) == 3:
                s = float(c[2])
                if s == 0:
                    desk.knobs.pop(c[1], None)
                else:
                    desk.knobs[c[1]] = s
            elif c[0] == "knobs":
                print(desk.knobs)
            elif c[0] == "clear":
                desk.knobs = {}
            elif c[0] == "hold":
                desk.hold = None if c[1] == "off" else (c[1], float(c[2]))
            elif c[0] == "lens":
                desk.lens = c[1]
            elif c[0] == "raw":
                raw = not raw
                print("raw completion" if raw else "chat")
            elif c[0] == "reset":
                hist = []
            elif c[0] == "new":
                new = int(c[1])
            elif c[0] == "export":
                ns = argparse.Namespace(model=a.model, layer=a.layer, out=c[1], lens=desk.lens,
                                        knobs=" ".join(f"{k}={v}" for k, v in desk.knobs.items()))
                cmd_export(ns, desk.head, tok)
            else:
                print(HELP)
            continue
        reply = desk.generate(line, new, chat=not raw, history=hist)
        if desk.trace:
            zs = [z for z, _ in desk.trace]
            print(f"  [thermostat: z median {np.median(zs):+.2f}, push median {np.median([p for _, p in desk.trace]):.2f}]")
        if not raw:
            hist += [{"role": "user", "content": line}, {"role": "assistant", "content": reply}]


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "gen", "chat", "export"):
        p = sp.add_parser(name)
        p.add_argument("--model", default="unsloth/Qwen3-14B-bnb-4bit")
        if name == "fit":
            p.add_argument("--layers", default="20,28")
            p.add_argument("--per_fold", type=int, default=1024)
            p.add_argument("--quick", action="store_true", help="lens u only: strength unit, no W (16 passages)")
            p.add_argument("--batch", type=int, default=8)
        else:
            p.add_argument("--layer", type=int, default=20)
            p.add_argument("--knobs", default="")
            p.add_argument("--lens", choices=["u", "W"], default="u")
        if name in ("gen", "chat"):
            p.add_argument("--raw", action="store_true")
            p.add_argument("--new", type=int, default=80)
        if name == "gen":
            p.add_argument("--prompt", required=True)
            p.add_argument("--scales", default="0,1")
        if name == "export":
            p.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    {"fit": cmd_fit, "gen": cmd_gen, "chat": cmd_chat, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
