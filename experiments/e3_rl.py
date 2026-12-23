"""E3: train a small Architect to WRITE Level 1 world models, then ask what the RL reward changes.

  data   training worlds (families I and L, `train` split): exploration log -> true rules
  sft    supervised warm start, shared by both RL arms
  rl     group-baselined policy gradient (GRPO without the ratio: one update per batch of fresh samples)
           --reward pred    R = P                         P = balanced accuracy over all 108 activation contexts
           --reward pred3   R = P3                        P3 also balances win/loss endings: the stronger control
           --reward joint   R = 0.35 P + 0.65 U           U = wins of the CPU planner on 4 reward layouts
         advantages are standardised within a world, so the two arms get the same update scale
  eval   greedy and best-of-8 models on layouts never used for reward

Registered: primary = win(joint) - win(pred), best+robust, paired over held_combo rule graphs.
Pass >= +0.10 with 95% lower bound > 0. Kill if the upper bound < +0.05. Family T is evaluated once, last.

E3c, second warm start (registered before it was trained; run everything with LAE_EXPLORER=seek_on). The first one wrote
the same kind of finish whatever the evidence said. `sft2` streams 6000 new worlds, then repeats them with objects
renamed and reordered. On manifest_dev2 (120 worlds), against the FIRST warm start reading the same new logs:
  win, best+robust: >= +0.10 with 95% lower bound > 0
  evidence use = P(writes a latch finish | latch world) - P(... | inventory world) >= 0.30 (first warm start: -0.05)
Both needed. The rival to beat after that is library+robust on the same logs.

E3d (registered before any RL step from sft2): the same two rewards, now from a warm start that reads the evidence, on
1200 worlds it never saw (`data3`, seeds 6000+). 60 steps, manifest_dev2, best+robust, paired over graphs:
  joint - pred >= +0.05 with 95% lower bound > 0 -> task success teaches something prediction does not
  joint - sft2 >= +0.05 with 95% lower bound > 0 -> RL is worth its cost.   Either is dropped if its upper bound < +0.05.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import re
import time

import torch

BASE = os.environ.get("LAE_BASE", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
# The trained Architect needs no long instructions. A log row "r0=0 r1=1 b=0 t=0  ->  r0=1" becomes "0100 r0=1".
ASK = "Objects: {names}. Each row: values of r0 r1 b t, then what activating changed.\n{evidence}\nWrite the rules."
ROW = re.compile(r"^  r0=(\d) r1=(\d) b=(\d) t=(\d)  ->  ", re.M)


def prompt_ids(tok, ex):
    msg = [{"role": "user", "content": ASK.format(names=", ".join(ex["names"]), evidence=ROW.sub(r"\1\2\3\4 ", ex["evidence"]))}]
    return tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=False)


def load(adapter=None, train=True):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, attn_implementation="sdpa").cuda()
    if adapter:
        m = PeftModel.from_pretrained(m, adapter, is_trainable=train)
    else:
        m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    for p in m.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # adapters in fp32, frozen base in fp16
    if train and os.environ.get("LAE_GC"):  # only if memory is short; it costs about a third in speed
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.enable_input_require_grads()
    return tok, m


def logprobs(m, tok, prompts, outs):
    """Sum of completion token log-probs per row, and completion lengths."""
    n = max(len(p) + len(o) for p, o in zip(prompts, outs))
    ids = torch.full((len(outs), n), tok.pad_token_id)
    att, tgt = torch.zeros_like(ids), torch.zeros(len(outs), n, dtype=torch.bool)
    for i, (p, o) in enumerate(zip(prompts, outs)):
        ids[i, :len(p) + len(o)] = torch.tensor(p + o)
        att[i, :len(p) + len(o)] = 1
        tgt[i, len(p):len(p) + len(o)] = True
    ids, att, tgt = ids.cuda(), att.cuda(), tgt.cuda()
    k = min(len(p) for p in prompts) - 1  # only the logits we need
    with torch.autocast("cuda", dtype=torch.float16):
        h = m(input_ids=ids, attention_mask=att, use_cache=False, logits_to_keep=n - k).logits[:, :-1]
    lp = torch.log_softmax(h.float(), -1).gather(-1, ids[:, k + 1:, None])[..., 0]
    t = tgt[:, k + 1:]
    return (lp * t).sum(1), t.sum(1)


class Trainer:
    def __init__(self, m, lr, total, warm=10):
        self.p = [x for x in m.parameters() if x.requires_grad]
        self.opt = torch.optim.AdamW(self.p, lr=lr, weight_decay=0.0)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min(1, (s + 1) / warm) * max(0.1, 1 - s / total))
        self.scale = torch.amp.GradScaler("cuda", init_scale=1024)

    def step(self):
        self.scale.unscale_(self.opt)
        g = torch.nn.utils.clip_grad_norm_(self.p, 1.0).item()
        self.scale.step(self.opt)
        self.scale.update()
        self.opt.zero_grad(set_to_none=True)
        self.sched.step()
        return g


@torch.no_grad()
def generate(m, tok, prompts, n, temperature, max_new=230, chunk=48):
    """n samples per prompt, as token lists that keep the end token."""
    m.eval()
    m.config.use_cache = True
    rows, out = [p for p in prompts for _ in range(n)], []
    for i in range(0, len(rows), chunk):
        b = rows[i:i + chunk]
        w = max(map(len, b))
        ids = torch.tensor([[tok.pad_token_id] * (w - len(p)) + p for p in b]).cuda()
        att = torch.tensor([[0] * (w - len(p)) + [1] * len(p) for p in b]).cuda()
        kw = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature else dict(do_sample=False)
        with torch.autocast("cuda", dtype=torch.float16):
            g = m.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **kw)
        for r in g[:, w:].tolist():
            e = next((j for j, t in enumerate(r) if t == tok.eos_token_id), None)
            out.append(r[:e + 1] if e is not None else [t for t in r if t != tok.pad_token_id])
    m.train()
    return out


def log(path, row):
    print(json.dumps(row), flush=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def data(a):
    from lax.rewards import example
    keys = [f"train/{f}/{i}" for i in range(a.n) for f in "IL"]
    t = time.time()
    with mp.Pool(4) as pool, open(f"{a.out}/train.jsonl.tmp", "w") as f:
        for ex in pool.imap(example, keys, chunksize=8):
            f.write(json.dumps(ex) + "\n")
    os.replace(f"{a.out}/train.jsonl.tmp", f"{a.out}/train.jsonl")
    print(f"{len(keys)} examples in {time.time() - t:.0f}s")


def data2(a, name="train2", first=2000):
    """Stream new training worlds to a file, leaving out any whose meaning is in an evaluation manifest."""
    from lax.rewards import EXPLORER, example, meaning
    assert EXPLORER == "seek_on"
    held = {meaning(k) for m in ("dev", "dev2", "held_combo", "held_family") for k in json.load(open(f"{a.out}/manifest_{m}.json"))}
    t, n = time.time(), 0
    with mp.Pool(3) as pool, open(f"{a.out}/{name}.jsonl", "w") as f:
        for ex in pool.imap(example, [f"train/{f}/{i}" for i in range(first, first + a.n) for f in "IL"], chunksize=4):
            if ex["graph"] not in held:
                f.write(json.dumps(ex) + "\n")
                f.flush()
                n += 1
    open(f"{a.out}/{name}.done", "w").write(f"{n} examples in {time.time() - t:.0f}s")


def data3(a):
    data2(a, "train3", 6000)


def sft2(a):
    from lax.rewards import shuffled
    tok, m = load()
    rng, bs, rows, pool = random.Random(0), 8, [], []
    T, t = Trainer(m, 2e-4, a.steps), time.time()
    m.train()
    src = open(f"{a.out}/train2.jsonl")

    def batch():
        while len(pool) < bs:
            at, line = src.tell(), src.readline()
            if line.endswith("\n"):
                rows.append(json.loads(line))
                pool.append(rows[-1])
            elif os.path.exists(f"{a.out}/train2.done"):
                pool.extend(rng.sample(rows, len(rows)))
            else:
                src.seek(at)
                time.sleep(1)
        out = [shuffled(pool.pop(0), rng) for _ in range(bs)]
        return [(prompt_ids(tok, x), tok(f"```rules\n{x['target']}\n```")["input_ids"] + [tok.eos_token_id]) for x in out]
    for s in range(a.steps):
        b, tot = batch(), 0.0
        for j in range(0, bs, 4):
            lp, n = logprobs(m, tok, [p for p, _ in b[j:j + 4]], [o for _, o in b[j:j + 4]])
            loss = -(lp.sum() / n.sum()) / 2
            T.scale.scale(loss).backward()
            tot += loss.item()
        g = T.step()
        if s % 25 == 0 or s == a.steps - 1:
            log(f"{a.out}/sft2.jsonl", {"step": s, "loss": round(tot, 4), "grad": round(g, 2), "worlds": len(rows), "sec": round(time.time() - t)})
        if (s + 1) % 250 == 0 or s == a.steps - 1:
            m.save_pretrained(f"{a.ckpt}/sft2")
            tok.save_pretrained(f"{a.ckpt}/sft2")


def sft(a):
    X = [json.loads(x) for x in open(f"{a.out}/train.jsonl")]
    X = X[:len(X) // 2]  # the other half is kept for RL
    tok, m = load()
    rng, bs = random.Random(0), 8
    rows = [(prompt_ids(tok, x), tok(f"```rules\n{x['target']}\n```")["input_ids"] + [tok.eos_token_id]) for x in X]
    total = min(a.steps, 2 * len(rows) // bs)
    order = [i for _ in range(2) for i in rng.sample(range(len(rows)), len(rows))]
    T, t = Trainer(m, 2e-4, total), time.time()
    m.train()
    for s in range(total):
        b = [rows[i] for i in order[s * bs:(s + 1) * bs]]
        for j in range(0, bs, 4):
            lp, n = logprobs(m, tok, [p for p, _ in b[j:j + 4]], [o for _, o in b[j:j + 4]])
            loss = -(lp.sum() / n.sum()) / 2
            T.scale.scale(loss).backward()
        g = T.step()
        if s % 10 == 0 or s == total - 1:
            log(f"{a.out}/sft.jsonl", {"step": s, "loss": round(loss.item() * 2, 4), "grad": round(g, 2), "sec": round(time.time() - t)})
        if (s + 1) % 50 == 0 or s == total - 1:
            m.save_pretrained(f"{a.ckpt}/sft")
    tok.save_pretrained(f"{a.ckpt}/sft")


def rl(a):
    from lax.rewards import reward
    X = [json.loads(x) for x in open(f"{a.out}/{'train' if a.model == 'sft' else 'train3'}.jsonl")]
    X = X[len(X) // 2:] if a.model == "sft" else X  # worlds the warm start never saw
    tok, m = load(f"{a.ckpt}/{a.model}")
    name = f"{a.reward}{a.seed}" + ("" if a.model == "sft" else f"_{a.model}")
    T, t = Trainer(m, a.lr, a.steps, warm=3), time.time()
    m.train()
    with mp.Pool(2) as pool:
        for s in range(a.steps):
            rng = random.Random(f"{a.seed}-{s}")  # both arms see the same worlds in the same order
            torch.manual_seed(1000 * a.seed + s)
            B = rng.sample(X, a.worlds)
            P = [prompt_ids(tok, x) for x in B]
            outs = generate(m, tok, P, a.samples, 1.0)
            R = pool.map(reward, [(B[i // a.samples]["key"], tok.decode(o, skip_special_tokens=True)) for i, o in enumerate(outs)], chunksize=4)
            val = [-0.5 if not r["ok"] else r["fid"] if a.reward == "pred" else r["fid3"] if a.reward == "pred3" else .35 * r["fid"] + .65 * r["win"] for r in R]
            adv = []
            for i in range(0, len(val), a.samples):
                g = val[i:i + a.samples]
                mu = sum(g) / len(g)
                sd = math.sqrt(sum((v - mu) ** 2 for v in g) / len(g))
                adv += [(v - mu) / (sd + 1e-4) if sd > 1e-6 else 0.0 for v in g]
            use = [i for i, v in enumerate(adv) if v]
            for j in range(0, len(use), 4):
                ix = use[j:j + 4]
                lp, n = logprobs(m, tok, [P[i // a.samples] for i in ix], [outs[i] for i in ix])
                loss = -(lp / n * torch.tensor([adv[i] for i in ix]).cuda()).sum() / len(use)
                T.scale.scale(loss).backward()
            g = T.step() if use else 0.0
            k = len(R)
            W = [[r["win"] for r in R[i:i + a.samples]] for i in range(0, k, a.samples)]
            log(f"{a.out}/rl_{name}.jsonl", {
                "step": s, "win": round(sum(r["win"] for r in R) / k, 3), "fid": round(sum(r["fid"] for r in R) / k, 3),
                "replay_ok": round(sum(r["errors"] == 0 for r in R) / k, 3), "usable": round(sum(r["ok"] for r in R) / k, 3),
                "fid3": round(sum(r["fid3"] for r in R) / k, 3), "win_varies": round(sum(len(set(x)) > 1 for x in W) / len(W), 2),
                "signal": round(len(use) / k, 2), "len": round(sum(map(len, outs)) / k), "grad": round(g, 2), "sec": round(time.time() - t)})
            if (s + 1) % 5 == 0 or s == a.steps - 1:
                m.save_pretrained(f"{a.ckpt}/{name}")


def evaluate(a):
    from lax.rewards import EXPLORER, evaluate as score, example
    if a.split == "held_family" and not a.final:
        raise SystemExit("family T is evaluated once, with --final")
    keys = json.load(open(f"{a.out}/manifest_{a.split}.json"))
    tok, m = load(None if a.model == "base" else f"{a.ckpt}/{a.model}", train=False)
    torch.manual_seed(0)
    with mp.Pool(2) as pool:
        E = pool.map(example, keys)
        P = [prompt_ids(tok, x) for x in E]
        G, S = generate(m, tok, P, 1, 0), generate(m, tok, P, 8, 0.8)
        texts = [[tok.decode(o, skip_special_tokens=True) for o in [G[i], *S[8 * i:8 * i + 8]]] for i in range(len(E))]
        rows = pool.map(score, list(zip(keys, texts)))
    for r, x in zip(rows, texts):
        r["texts"] = x
    json.dump(rows, open(f"{a.out}/eval_{a.model}_{a.split}{'' if EXPLORER == 'disagree' else '_' + EXPLORER}.json", "w"))
    from experiments.e1_cpu_pilot import ci
    print(f"== {a.model} on {a.split}: {len(rows)} worlds, usable {sum(r['usable'] for r in rows) / len(rows):.2f}")
    for n in rows[0]["win"]:
        print(f"{n:14s} win {ci(rows, lambda r: r['win'][n])}  fid changed/unchanged {[round(sum(r['fid'][n][i] for r in rows) / len(rows), 3) for i in (0, 1)]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "sft", "data2", "data3", "sft2", "rl", "eval"])
    ap.add_argument("--n", type=int, default=1200, help="worlds per family")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--reward", choices=["pred", "pred3", "joint"], default="joint")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--model", default="sft")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--out", default="results/e3")
    ap.add_argument("--ckpt", default="ckpt/e3")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.ckpt, exist_ok=True)
    {"data": data, "sft": sft, "data2": data2, "data3": data3, "sft2": sft2, "rl": rl, "eval": evaluate}[a.stage](a)
