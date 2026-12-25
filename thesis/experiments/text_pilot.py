"""Pilot on real text (Multi30k captions): does the signal pipeline survive dense tokens?

    python experiments/text_pilot.py --data DIR --stage codec
    python experiments/text_pilot.py --data DIR --stage gen --task copy --model signal

DIR holds the raw Multi30k task 1 files. Output length is given (the reference length) to
every model, so scores measure generation and not length prediction.
"""
import argparse, collections, json, math, random, sys, time
from pathlib import Path

import sacrebleu
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from tokenizers.trainers import BpeTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.baselines import IndexSeq2Seq, MaskedCanvas
from model.diffusion import CoeffDenoiser, GaussianDiffusion, sample_coefficients
from model.signal_codec import SignalCodec


class VarCanvas(MaskedCanvas):
    """The masked canvas with the length given per batch, up to its maximum."""
    def loss(self, s, t): self.k_canvas = t.shape[1]; return super().loss(s, t)
    def generate(self, s, K, steps=8): self.k_canvas = K; return super().generate(s, steps)


def load(a):
    rd = lambda n: [l.strip().lower() for l in open(Path(a.data) / n, encoding="utf8")]
    raw = {s: (rd(f + ".en"), rd(f + ".de")) for s, f in
           (("train", "train"), ("val", "val"), ("test", "test_2016_flickr"))}
    tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre_tokenizers.ByteLevel(); tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(raw["train"][0] + raw["train"][1],
                            BpeTrainer(vocab_size=a.vocab, show_progress=False,
                                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    data = {}
    for s, (en, de) in raw.items():
        S = [e.ids for e in tok.encode_batch(en)]
        T = S if a.task == "copy" else [x[::-1] for x in S] if a.task == "rev" else [e.ids for e in tok.encode_batch(de)]
        data[s] = [(x, y) for x, y in zip(S, T) if 6 <= len(x) <= a.max_len and 6 <= len(y) <= a.max_len]
    return tok, data


def buckets(pairs):
    b = collections.defaultdict(list)
    for x, y in pairs: b[len(x), len(y)].append((x, y))
    return {k: (torch.tensor([p[0] for p in v]), torch.tensor([p[1] for p in v])) for k, v in b.items()}


def stream(bk, bs, seed):
    r = random.Random(seed); keys = list(bk); w = [len(bk[k][0]) for k in keys]
    g = torch.Generator(device="cpu").manual_seed(seed)
    while True:
        s, t = bk[r.choices(keys, w)[0]]
        i = torch.randint(0, len(s), (bs,), generator=g, device="cpu")
        yield s[i], t[i]


def set_dropout(m, p):
    """Set every dropout rate in m to p, attention-weight dropout included."""
    for x in m.modules():
        if isinstance(x, torch.nn.Dropout): x.p = p
        if isinstance(x, torch.nn.MultiheadAttention): x.dropout = p
    return m


def ce(lg, y): return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))


def sched(opt, step, steps, lr):
    for p in opt.param_groups: p["lr"] = lr * min(1, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))


def fit(params, lossf, steps, lr, tag):
    params = list(params); opt = torch.optim.AdamW(params, lr=lr); t0 = time.time()
    for i in range(steps):
        sched(opt, i, steps, lr); l = lossf()
        opt.zero_grad(set_to_none=True); l.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if i % 500 == 0 or i == steps - 1: print(f"  {tag} {i} loss {l.item():.3f} {time.time()-t0:.0f}s", flush=True)


@torch.no_grad()
def score(tok, bk, gen, n=None):
    ok = tot = ex = N = 0; H, R, S = [], [], []; byl = collections.defaultdict(lambda: [0, 0, 0, 0])
    for (ks, kt), (s, t) in sorted(bk.items()):
        p = gen(s, t); e = p == t
        ok += e.sum().item(); tot += e.numel(); ex += e.all(1).sum().item(); N += len(s)
        b = byl["6-12" if kt <= 12 else "13-18" if kt <= 18 else "19+"]
        b[0] += e.sum().item(); b[1] += e.numel(); b[2] += e.all(1).sum().item(); b[3] += len(s)
        H += tok.decode_batch(p.tolist()); R += tok.decode_batch(t.tolist()); S += tok.decode_batch(s.tolist())
    shuf = R[:]; random.Random(0).shuffle(shuf)
    return dict(n=N, token=ok / tot, exact=ex / N, bleu=sacrebleu.corpus_bleu(H, [R]).score,
                bleu_shuffled_refs=sacrebleu.corpus_bleu(H, [shuf]).score,
                by_len={k: dict(token=v[0] / v[1], exact=v[2] / v[3], n=v[3]) for k, v in byl.items()}), (S, R, H)


def main():
    p = argparse.ArgumentParser(); A = p.add_argument
    A("--data", required=True); A("--stage", default="gen"); A("--task", default="copy"); A("--model", default="signal")
    A("--vocab", type=int, default=2000); A("--max_len", type=int, default=24); A("--d", type=int, default=128)
    A("--nb", type=int, default=32); A("--steps", type=int, default=6000); A("--codec_steps", type=int, default=2000)
    A("--bs", type=int, default=64); A("--lr", type=float, default=1e-3); A("--seed", type=int, default=0)
    A("--norm", type=int, default=0, help="1: freeze the codec and standardise coefficients (latent diffusion)")
    A("--sc", type=int, default=0, help="1: self-conditioning on the previous x0 estimate")
    A("--shift", type=float, default=1.0, help="noise scale: >1 moves every step to lower SNR")
    A("--T", type=int, default=40, help="diffusion steps")
    A("--tag", default="")
    A("--tskew", type=float, default=1.0, help="<1 samples diffusion steps toward high noise: k = T * u**tskew")
    A("--srcmem", type=int, default=0, help="1: the denoiser also cross-attends to token-level source states")
    A("--load", default="", help="saved signal model: skip training, compare samplers")
    A("--density", default="query", choices=["query", "keys", "none"], help="codec attention density")
    A("--dropout", type=float, default=0.0, help="dropout in the denoiser and the baselines (not the codec)")
    A("--precond", type=int, default=0, help="1: skip connection scaled by the noise level (Karras et al. 2022)")
    A("--ce_weight", type=float, default=1.0, help="weight of the token cross-entropy next to the coefficient error")
    A("--codec_layers", type=int, default=2, help="continuous-attention layers in the codec")
    A("--sweep", type=int, default=1, help="0: skip the noise sweep")
    A("--cfg_drop", type=float, default=0.0, help="training: drop the source with this probability (classifier-free guidance)")
    A("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    A("--out", default="runs/text_pilot"); a = p.parse_args()
    if a.load:   # the architecture comes from the checkpoint, not from the command line
        old = torch.load(a.load, map_location="cpu")["args"]
        for k in ("nb", "d", "norm", "sc", "shift", "T", "srcmem", "density", "precond", "codec_layers", "cfg_drop"):
            if k in old: setattr(a, k, old[k])
    torch.manual_seed(a.seed)
    if a.device != "cpu": torch.set_default_device(a.device)
    print("device", a.device, flush=True)
    tok, data = load(a); V = tok.get_vocab_size()
    tr, te = buckets(data["train"]), buckets(data["test"]); it = stream(tr, a.bs, a.seed)
    L = [len(y) for _, y in data["train"]]
    print({k: len(v) for k, v in data.items()}, "vocab", V, "mean target length", sum(L) / len(L), flush=True)
    res = dict(vars(a))
    if a.model == "signal":
        c = SignalCodec(V, a.d, a.nb, a.codec_layers, 4, density=a.density)
        def lc():
            s, t = next(it); l = ce(c.reconstruct_logits(t), t)
            return l if a.task == "copy" else l + ce(c.reconstruct_logits(s), s)
        if not a.load: fit(c.parameters(), lc, a.codec_steps, a.lr, f"codec nb={a.nb}")
        else: ck = torch.load(a.load, map_location=a.device); c.load_state_dict(ck["codec"])
        res["codec"], _ = score(tok, te, lambda s, t: c.decode(c.encode(t), t.shape[1]))
        with torch.no_grad():
            B = torch.cat([c.encode(next(it)[1]) for _ in range(40)])
        res["coef_std"] = B.std().item(); res["coef_absmax"] = B.abs().max().item()
        print("codec", res["codec"], "std", res["coef_std"], "max", res["coef_absmax"], flush=True)
    if a.stage == "gen":
        if a.model == "signal":
            dn, df = CoeffDenoiser(a.nb, a.d, 3, 4), GaussianDiffusion(a.T)
            if a.shift != 1.0:   # same cosine shape, log-SNR lowered by 2 log(shift)
                ab = df.alpha_bar / (df.alpha_bar + (1 - df.alpha_bar) * a.shift ** 2)
                df.alpha_bar.copy_(ab); df.sqrt_ab.copy_(ab.sqrt()); df.sqrt_1mab.copy_((1 - ab).sqrt())
            sc_in = torch.nn.Linear(a.d, a.d); torch.nn.init.zeros_(sc_in.weight); torch.nn.init.zeros_(sc_in.bias)
            srcenc = torch.nn.ModuleDict(dict(emb=torch.nn.Embedding(V, a.d), pos=torch.nn.Embedding(a.max_len + 1, a.d),
                enc=torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(a.d, 4, 4 * a.d, 0.0, batch_first=True, activation="gelu"), 2)))
            set_dropout(dn, a.dropout); set_dropout(srcenc, a.dropout)
            cur = {}
            def net(xt, k, srcc, prev=None):
                if not a.precond: return raw(xt, k, srcc, prev)
                # x0 = skip * xt + out * F. At low noise the input passes through; at pure noise F predicts x0.
                skip, out = scales(k)
                return skip * xt + out * raw(xt, k, srcc, prev)
            def scales(k):
                ab = df.alpha_bar[k][:, None, None]; v = ab * var0 + 1 - ab
                return ab.sqrt() * var0 / v, (var0 * (1 - ab) / v).sqrt()
            def raw(xt, k, srcc, prev=None):
                if a.sc: xt = xt + sc_in(torch.zeros_like(xt) if prev is None else prev)
                keep = cur.get("keep")
                if keep is not None: srcc = srcc * keep[:, None, None]
                if not a.srcmem: return dn(xt, k, srcc)
                # CoeffDenoiser internals, with token states appended to the cross-attention memory
                pos = dn.pos(dn.centers.to(dtype=xt.dtype))[None]; src = dn.src_in(srcc) + pos
                tgt = dn.fuse(torch.cat([dn.tgt_in(xt), src], -1)) + pos + dn._time(k)[:, None]
                toks = cur["src"]; e = srcenc["emb"](toks)
                if keep is not None: e = e * keep[:, None, None]
                mem = srcenc["enc"](e + srcenc["pos"](torch.arange(toks.shape[1]))[None])
                return dn.out(dn.dec(tgt, torch.cat([src, mem], 1)))
            @torch.no_grad()
            def sample(srcc, start=None, k0=None):
                """Ancestral sampling; from pure noise, or from a given x_k (start, k0)."""
                x = torch.randn_like(srcc) if start is None else start; prev = None
                for step in reversed(range(df.steps if k0 is None else k0 + 1)):
                    q = torch.full((len(x),), step); x0 = net(x, q, srcc, prev).clamp(-8, 8); prev = x0
                    if step == 0: return x0
                    at, ap = df.alpha_bar[step], df.alpha_bar[step - 1]; al = at / ap; be = 1 - al
                    mean = (ap.sqrt() * be / (1 - at)) * x0 + (al.sqrt() * (1 - ap) / (1 - at)) * x
                    x = mean + ((1 - ap) / (1 - at) * be).clamp_min(0).sqrt() * torch.randn_like(x)
            m, sd = (B.mean(0), B.std(0).clamp_min(1e-4)) if a.norm else (0., 1.)
            if a.norm: [q.requires_grad_(False) for q in c.parameters()]
            var0 = 1.0 if a.norm else B.var().item()
            def enc(x, is_src=False):
                if is_src: cur["src"] = x
                return (c.encode(x) - m) / sd
            dec = lambda z, K: c.decode_logits(z * sd + m, K)
            def ld():
                s, t = next(it); sc = enc(s, True)
                with torch.no_grad(): x0 = enc(t)
                k = (df.steps * torch.rand(len(s)) ** a.tskew).long().clamp(max=df.steps - 1); xt = df.q_sample(x0, k, torch.randn_like(x0)); prev = None
                if a.sc and random.random() < 0.5:
                    with torch.no_grad(): prev = net(xt, k, sc)
                if a.cfg_drop: cur["keep"] = (torch.rand(len(s)) >= a.cfg_drop).float()
                h = net(xt, k, sc, prev); cur.pop("keep", None)
                if a.precond:   # unit weight on F's own error, capped so that low noise does not dominate
                    w = (1 / scales(k)[1] ** 2).clamp(max=5.0); mse = (w * (h - x0) ** 2).mean()
                else: mse = F.mse_loss(h, x0)
                l = mse + (a.ce_weight * ce(dec(h, t.shape[1]), t) if a.ce_weight else 0.0)
                return l if a.norm else l + ce(c.reconstruct_logits(s), s) + ce(c.reconstruct_logits(t), t)
            if a.load:
                dn.load_state_dict(ck["dn"]); sc_in.load_state_dict(ck["sc_in"]); ck.get("srcenc") and srcenc.load_state_dict(ck["srcenc"]); srcenc.eval(); df.alpha_bar.copy_(ck["alpha_bar"])
                df.sqrt_ab.copy_(df.alpha_bar.sqrt()); df.sqrt_1mab.copy_((1 - df.alpha_bar).sqrt()); m, sd = ck["m"], ck["sd"]
                [q.requires_grad_(False) for q in list(dn.parameters()) + list(sc_in.parameters())]
                dn.eval(); c.eval()
                @torch.no_grad()
                def guided(x, q, srcc, prev, w):
                    x0 = net(x, q, srcc, prev)
                    if w == 1.0: return x0
                    cur["keep"] = torch.zeros(len(x)); x0n = net(x, q, srcc, prev); cur.pop("keep")
                    return x0n + w * (x0 - x0n)
                def samp(srcc, K, eta=1.0, snap=False, every=1, renoise=False, w=1.0):
                    """eta 1: ancestral-like DDIM; 0: deterministic. snap: re-encode the argmax tokens of x0 (Diffusion-LM clamping)."""
                    x = torch.randn_like(srcc); prev = None; steps = list(reversed(range(0, df.steps, every)))
                    for i, step in enumerate(steps):
                        q = torch.full((len(x),), step); x0 = guided(x, q, srcc, prev, w).clamp(-8, 8)
                        if snap: x0 = enc(dec(x0, K).argmax(-1))
                        prev = x0
                        if i == len(steps) - 1: return x0
                        at = df.alpha_bar[step]; ap = df.alpha_bar[steps[i + 1]]
                        if renoise:   # re-noise the prediction: the next input matches what training saw
                            x = ap.sqrt() * x0 + (1 - ap).sqrt() * torch.randn_like(x); continue
                        eps = (x - at.sqrt() * x0) / (1 - at).sqrt()
                        sig = eta * ((1 - ap) / (1 - at) * (1 - at / ap)).clamp_min(0).sqrt()
                        x = ap.sqrt() * x0 + (1 - ap - sig ** 2).clamp_min(0).sqrt() * eps + sig * torch.randn_like(x)
                # Does the denoiser use the source? One step from the noised truth, with the right or a shuffled source.
                res["source_ablation"] = []
                for k in [round(f * (df.steps - 1)) for f in (0.4, 0.55, 0.7, 0.85, 1.0)]:
                    row = dict(step=k, snr=(df.alpha_bar[k] / (1 - df.alpha_bar[k])).item())
                    for nm, perm in (("right", False), ("shuffled", True)):
                        @torch.no_grad()
                        def g(s, t, k=k, perm=perm):
                            torch.manual_seed(1); x0 = enc(t); q = torch.full((len(s),), k); sc_ = enc(s, True)
                            if perm:
                                pi = torch.randperm(len(s)); sc_ = sc_[pi]; cur["src"] = cur["src"][pi]
                            return dec(net(df.q_sample(x0, q, torch.randn_like(x0)), q, sc_), t.shape[1]).argmax(-1)
                        row[nm] = score(tok, te, g)[0]["bleu"]
                    res["source_ablation"].append(row); print("  source", row, flush=True)
                if a.tag == "ablate_only":
                    json.dump(res, open(Path(a.out) / f"ablation_{Path(a.load).stem}.json", "w"), indent=1); return
                res["samplers"] = {}
                for name, kw in [("ddim_eta1", dict(eta=1.0)), ("ddim_eta0", dict(eta=0.0)), ("snap_eta1", dict(eta=1.0, snap=True)),
                                 ("snap_eta0", dict(eta=0.0, snap=True)), ("snap_eta0_10steps", dict(eta=0.0, snap=True, every=max(1, df.steps // 10))),
                                 ("renoise_snap", dict(renoise=True, snap=True))] + ([(f"renoise_snap_cfg{w}", dict(renoise=True, snap=True, w=w)) for w in (1.5, 2.0, 3.0)] if a.cfg_drop else []):
                    t0 = time.time(); torch.manual_seed(0)
                    r, (S, R, H) = score(tok, te, lambda s, t, kw=kw: dec(samp(enc(s, True), t.shape[1], **kw), t.shape[1]).argmax(-1))
                    r["examples"] = [(S[i], R[i], H[i]) for i in (0, 1, 2, 3)]; res["samplers"][name] = r
                    print(f"  {name:18s} bleu {r['bleu']:5.1f} token {r['token']:.3f} exact {r['exact']:.3f} ({time.time()-t0:.0f}s)", flush=True)
                Path(a.out).mkdir(parents=True, exist_ok=True)
                json.dump(res, open(Path(a.out) / f"samplers_{Path(a.load).stem}.json", "w"), indent=1, ensure_ascii=False); return
            dn.train(); srcenc.train()
            fit(list(dn.parameters()) + list(sc_in.parameters()) + (list(srcenc.parameters()) if a.srcmem else []) + ([] if a.norm else list(c.parameters())), ld, a.steps, a.lr, "diff")
            dn.eval(); srcenc.eval()
            @torch.no_grad()
            def one(s, t, k=2):
                x0 = enc(t); q = torch.full((len(s),), k)
                return dec(net(df.q_sample(x0, q, torch.randn_like(x0)), q, enc(s, True)), t.shape[1]).argmax(-1)
            res["codec_after"], _ = score(tok, te, lambda s, t: dec(enc(t), t.shape[1]).argmax(-1))
            res["one_step"], _ = score(tok, te, one)
            gen = lambda s, t: dec(sample(enc(s, True)), t.shape[1]).argmax(-1)
            # Step 0: where along the noise levels does the model lose the sentence?
            # one_step: predict x0 once from the noised truth. resume: sample down from it.
            res["noise_sweep"] = []
            for f in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0) if a.sweep else ():
                k = min(df.steps - 1, round(f * (df.steps - 1)))
                o, _ = score(tok, te, lambda s, t, k=k: one(s, t, k))
                @torch.no_grad()
                def resume(s, t, k=k):
                    x0 = enc(t); q = torch.full((len(s),), k)
                    return dec(sample(enc(s, True), df.q_sample(x0, q, torch.randn_like(x0)), k), t.shape[1]).argmax(-1)
                r, _ = score(tok, te, resume)
                snr = (df.alpha_bar[k] / (1 - df.alpha_bar[k])).item()
                res["noise_sweep"].append(dict(step=k, frac=f, snr=snr, one_step_bleu=o["bleu"], one_step_exact=o["exact"], resume_bleu=r["bleu"], resume_exact=r["exact"]))
                print(f"  sweep k={k:3d} snr={snr:9.4f} one-step bleu {o['bleu']:5.1f} exact {o['exact']:.2f} | resume bleu {r['bleu']:5.1f} exact {r['exact']:.2f}", flush=True)
            # The same denoised signal read at another length than the reference.
            def other(s, r):
                z = sample(enc(s, True)); K = s.shape[1]
                return [dec(z, max(2, round(K * f))).argmax(-1) for f in r]
        elif a.model == "masked":
            net = set_dropout(VarCanvas(V, a.max_len, a.d, 3, 4), a.dropout); gen = lambda s, t: net.generate(s, t.shape[1])
            fit(net.parameters(), lambda: net.loss(*next(it)), a.steps, a.lr, "masked"); net.eval()
        else:
            net = set_dropout(IndexSeq2Seq(V, a.max_len, a.d, 3, 4), a.dropout); gen = lambda s, t: net.generate(s, t.shape[1])
            fit(net.parameters(), lambda: net.loss(*next(it)), a.steps, a.lr, "index"); net.eval()
        res["sampled"], (S, R, H) = score(tok, te, gen)
        ix = random.Random(1).sample(range(len(S)), 8); res["examples"] = [(S[i], R[i], H[i]) for i in ix]
        if a.model == "signal":
            s = te[max(te, key=lambda k: len(te[k][0]))][0][:3]
            with torch.no_grad(): res["other_lengths"] = [tok.decode_batch(o.tolist()) for o in [s] + other(s, (1, .75, 1.25))]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.stage == "gen" and a.model == "signal":
        torch.save(dict(codec=c.state_dict(), dn=dn.state_dict(), sc_in=sc_in.state_dict(), srcenc=srcenc.state_dict(), alpha_bar=df.alpha_bar, m=m, sd=sd, args=vars(a)),
                   Path(a.out) / f"model_{a.task}_{a.density}_nb{a.nb}_norm{a.norm}_sc{a.sc}_shift{a.shift}_T{a.T}{a.tag}{f'_do{a.dropout}' if a.dropout else ''}.pt")
    f = Path(a.out) / f"{a.stage}_{a.task}_{a.model}_{a.density}_nb{a.nb}_norm{a.norm}_sc{a.sc}_shift{a.shift}_T{a.T}{a.tag}{f'_do{a.dropout}' if a.dropout else ''}_s{a.seed}.json"
    json.dump(res, open(f, "w"), indent=1, ensure_ascii=False); print(json.dumps({k: v for k, v in res.items() if k in ("one_step", "sampled", "noise_sweep", "examples")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
