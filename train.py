"""
Train a small GPT-2-style model on FineWeb-10B with AdamW, Muon or PSGD (KWNS4).

Single GPU per run, bfloat16 autocast with fp32 master weights, torch.compile'd
model and optimizer steps. Defaults reproduce the tuned configurations from
the README; e.g.:

    python train.py --optimizer psgd --seed 0 --out results/psgd_s0.json
    python train.py --optimizer muon --seed 0 --out results/muon_s0.json
    python train.py --optimizer adamw --seed 0 --out results/adamw_s0.json

Requires PyTorch >= 2.9 (for torch.optim.Muon) and the GPT-2-tokenized FineWeb
shards from download_fineweb.py.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import psgd
import torch
import torch.nn as nn
import torch.nn.functional as F


# Tuned per-optimizer defaults (see README): peak lr and decoupled weight decay.
DEFAULT_LR = {"adamw": 4e-3, "muon": 0.02, "psgd": 7e-4}
DEFAULT_WD = {"adamw": 0.1, "muon": 0.1, "psgd": 0.3}


class Block(nn.Module):
    def __init__(self, d: int, n_head: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.ln_1 = nn.LayerNorm(d, bias=False)
        self.c_attn = nn.Linear(d, 3 * d, bias=False)
        self.attn_proj = nn.Linear(d, d, bias=False)
        self.ln_2 = nn.LayerNorm(d, bias=False)
        self.c_fc = nn.Linear(d, 4 * d, bias=False)
        self.mlp_proj = nn.Linear(4 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = (
            self.c_attn(self.ln_1(x))
            .view(B, T, 3, self.n_head, -1)
            .permute(2, 0, 3, 1, 4)
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attn_proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp_proj(F.gelu(self.c_fc(self.ln_2(x))))


class GPT(nn.Module):
    """nanoGPT without biases: pre-LN, learned positions, lm_head tied to wte."""

    def __init__(
        self, vocab: int, block_size: int, n_layer: int, n_head: int, d: int
    ) -> None:
        super().__init__()
        self.wte = nn.Parameter(torch.empty(vocab, d))
        self.wpe = nn.Parameter(torch.empty(block_size, d))
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d, bias=False)
        nn.init.normal_(self.wte, std=0.02)
        nn.init.normal_(self.wpe, std=0.02)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = 0.02 / math.sqrt(2 * n_layer) if name.endswith("_proj") else 0.02
                nn.init.normal_(m.weight, std=std)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x = F.embedding(idx, self.wte) + self.wpe[: idx.shape[1]]
        for blk in self.blocks:
            x = blk(x)
        logits = F.linear(self.ln_f(x), self.wte)
        return F.cross_entropy(
            logits.float().flatten(0, 1), targets.flatten()
        )


def load_tokens(pattern: str, max_tokens: int) -> np.ndarray:
    """Concatenate tokens from FineWeb .bin shards (256 x int32 header, then uint16 tokens)."""
    chunks, total = [], 0
    for f in sorted(glob.glob(pattern)):
        header = np.fromfile(f, dtype=np.int32, count=256)
        assert header[0] == 20240520 and header[1] == 1, f"bad shard header: {f}"
        toks = np.memmap(
            f, dtype=np.uint16, mode="r", offset=1024, shape=(int(header[2]),)
        )
        chunks.append(toks[: max_tokens - total])
        total += len(chunks[-1])
        if total >= max_tokens:
            break
    assert total >= max_tokens, (
        f"need {max_tokens} tokens from {pattern}, found {total}; download more shards"
    )
    return np.concatenate(chunks)


class CompiledKWNS4:
    """
    Drives psgd.KWNS4 with a torch.compile'd step (or the same step eagerly with
    compile_step=False, so that both modes share the Q-balancing schedule).

    The momentum bias correction beta = min(t/(t+1), momentum) changes during
    the first steps, so those (and state initialization) run the eager
    KWNS4.step. Afterwards beta is constant and the per-parameter loop below,
    which mirrors KWNS4.step, is compiled into one graph per value of
    update_P (whether Q is updated this step). lr and lr_preconditioner are
    0-d tensors so schedule changes do not trigger recompiles. Q balancing
    stays eager, as recommended in psgd.py.
    """

    def __init__(self, opt: psgd.KWNS4, compile_step: bool = True) -> None:
        self.opt = opt
        self.compile_step = compile_step
        self.momentum = opt.param_groups[0]["momentum"]
        self.eager_steps = math.ceil(self.momentum / (1 - self.momentum)) + 1
        self.lr = torch.zeros((), device="cuda")
        self.lr_precond = torch.zeros((), device="cuda")
        self.n_updates = 0
        self.fns = {}

    def _step_impl(self, update_P: bool) -> None:
        beta = self.momentum
        for group in self.opt.param_groups:
            max_avg_amp, max_element_amp = group["grad_clip_max_amps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                state = self.opt.state[p]
                grad = p.grad.reshape_as(state["ema"])
                if wd > 0.0:
                    p.mul_(1.0 - wd * self.lr)
                update_fn, apply_fn = psgd._dispatch(state["QL"][0])
                state["ema"].lerp_(grad, 1.0 - beta)
                if group["nesterov"]:
                    update = grad.lerp(state["ema"], beta).to(psgd.PRECONDITIONER_DTYPE)
                else:
                    update = state["ema"].to(psgd.PRECONDITIONER_DTYPE)
                if update_P:
                    update_fn(
                        state["QL"],
                        update,
                        lr=self.lr_precond,
                        betaL=group["betaL"],
                        damping=group["damping"],
                    )
                h = apply_fn(state["QL"], update)
                avg_amp = torch.linalg.vector_norm(h) * h.numel() ** -0.5
                h = h * torch.clamp(max_avg_amp / avg_amp, max=1.0)
                h = h.clamp(min=-max_element_amp, max=max_element_amp)
                p.sub_(self.lr * h.view_as(p))

    def step(self, lr: float, lr_precond: float, update_P: bool) -> None:
        opt = self.opt
        for g in opt.param_groups:
            g["lr"] = lr
            g["lr_preconditioner"] = lr_precond
            # In KWNS4.step, probability 1 / 0 means update / skip Q at this step.
            g["preconditioner_update_probability"] = 1.0 if update_P else 0.0
        if opt._step < self.eager_steps:
            opt.step()
            self.n_updates += int(update_P)
            return
        self.lr.fill_(lr)
        self.lr_precond.fill_(lr_precond)
        if update_P not in self.fns:
            def fn(u: bool = update_P) -> None:
                with torch.no_grad():
                    self._step_impl(u)

            self.fns[update_P] = (
                torch.compile(fn, fullgraph=True) if self.compile_step else fn
            )
        self.fns[update_P]()
        opt._step += 1
        if update_P:
            self.n_updates += 1
            if self.n_updates % 100 == 0:
                for group in opt.param_groups:
                    for p in group["params"]:
                        Q = opt.state[p]["QL"][0]
                        if len(Q) > 1:
                            psgd._balance_2(*Q)


def main() -> None:  # noqa: C901
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer", choices=["adamw", "muon", "psgd"], required=True)
    ap.add_argument(
        "--lr", type=float, default=None,
        help="peak lr (default: tuned value per optimizer)",
    )
    ap.add_argument(
        "--weight_decay", type=float, default=None,
        help="decoupled wd (default: tuned value per optimizer)",
    )
    ap.add_argument(
        "--seed", type=int, default=0,
        help="model init seed (the data order is fixed)",
    )
    ap.add_argument("--steps", type=int, default=7500)
    ap.add_argument("--warmup_steps", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=128, help="sequences per step")
    ap.add_argument(
        "--micro_batch", type=int, default=32,
        help="sequences per forward/backward",
    )
    ap.add_argument("--block_size", type=int, default=1024)
    ap.add_argument("--n_layer", type=int, default=8)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument(
        "--beta2", type=float, default=0.95,
        help="AdamW beta2 (also for Muon's AdamW part)",
    )
    ap.add_argument(
        "--muon_adamw_lr", type=float, default=2e-3,
        help="AdamW lr for embeddings / LayerNorm with Muon",
    )
    ap.add_argument(
        "--momentum", type=float, default=0.95,
        help="PSGD (Nesterov) momentum",
    )
    ap.add_argument(
        "--psgd_clip", type=float, nargs=2, default=[1.0, 2.5],
        help="PSGD grad_clip_max_amps (RMS, element)",
    )
    ap.add_argument("--prb_final", type=float, default=1.0, help="PSGD Q-update probability after a 500-step anneal from 1",)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_tokens", type=int, default=2_621_440)
    ap.add_argument("--final_eval_tokens", type=int, default=10_485_760)
    ap.add_argument("--no_compile", action="store_true", help="eager optimizer steps (the model is still compiled)",)
    ap.add_argument("--data_dir", default="data/fineweb10B")
    ap.add_argument("--out", default="")

    args = ap.parse_args()
    if args.batch_size % args.micro_batch:
        ap.error("--batch_size must be a multiple of --micro_batch")
    args.lr = DEFAULT_LR[args.optimizer] if args.lr is None else args.lr
    args.weight_decay = DEFAULT_WD[args.optimizer] if args.weight_decay is None else args.weight_decay

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    T, accum = args.block_size, args.batch_size // args.micro_batch
    train = load_tokens(
        f"{args.data_dir}/fineweb_train_*.bin",
        args.steps * args.batch_size * T + 1,
    )
    val = torch.from_numpy(
        load_tokens(
            f"{args.data_dir}/fineweb_val_*.bin",
            max(args.eval_tokens, args.final_eval_tokens) + 1,
        ).astype(np.int64)
    ).to(device)

    torch.manual_seed(args.seed)
    model = GPT(50304, T, args.n_layer, args.n_head, args.d).to(device)
    cmodel = torch.compile(model)

    ln_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, nn.LayerNorm)
        for p in m.parameters()
    }
    decay = [p for p in model.parameters() if id(p) not in ln_ids]
    no_decay = [p for p in model.parameters() if id(p) in ln_ids]

    def lr_at(step: int) -> float:
        """Linear warmup, then cosine decay to 10% of the peak."""
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        t = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))

    if args.optimizer == "psgd":
        opt = psgd.KWNS4(
            [
                {"params": decay, "weight_decay": args.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=args.lr,
            momentum=args.momentum,
            nesterov=True,
            preconditioner_max_skew=1.0,
            grad_clip_max_amps=tuple(args.psgd_clip),
        )
        runner = CompiledKWNS4(opt, compile_step=not args.no_compile)
        prb_acc = 0.0

        def opt_step(step: int) -> None:
            nonlocal prb_acc
            # Deterministic Q-update schedule: probability annealed linearly from 1 to prb_final.
            prb = max(args.prb_final, 1.0 - (1.0 - args.prb_final) * step / 500)
            update_P = step == 0 or int(prb_acc + prb) > int(prb_acc)
            prb_acc += prb
            runner.step(
                args.lr * lr_at(step),
                0.1 + 0.4 * math.exp(-step / 500),
                update_P,
            )
    else:
        groups = [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        if args.optimizer == "adamw":
            opts = [
                torch.optim.AdamW(
                    groups,
                    lr=torch.tensor(args.lr),
                    betas=(0.9, args.beta2),
                    eps=1e-8,
                )
            ]
            peaks = [args.lr]
            clip_params = list(model.parameters())
        else:
            # Muon on the 2D block matrices, AdamW on embeddings and LayerNorm. Muon's
            # weight decay is scaled so that its per-step decay (lr * wd) equals the
            # AdamW part's.
            matrix = [
                p
                for n, p in model.named_parameters()
                if n.startswith("blocks.") and p.dim() == 2
            ]
            mids = {id(p) for p in matrix}
            rest = [
                {   "params": [p for p in decay if id(p) not in mids], 
                    "weight_decay": args.weight_decay,
                 },
                {"params": no_decay, "weight_decay": 0.0},
            ]
            opts = [
                torch.optim.Muon(
                    matrix,
                    lr=torch.tensor(args.lr),
                    weight_decay=args.weight_decay * args.muon_adamw_lr / args.lr,
                ),
                torch.optim.AdamW(
                    rest,
                    lr=torch.tensor(args.muon_adamw_lr),
                    betas=(0.9, args.beta2),
                    eps=1e-8,
                ),
            ]
            peaks = [args.lr, args.muon_adamw_lr]
            clip_params = [p for g in rest for p in g["params"]]

        def _step() -> None:
            torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
            for o in opts:
                o.step()

        compiled_step = _step if args.no_compile else torch.compile(_step)

        def opt_step(step: int) -> None:
            for o, peak in zip(opts, peaks):
                for g in o.param_groups:
                    g["lr"].fill_(peak * lr_at(step))
            compiled_step()

    @torch.no_grad()
    def evaluate(n_tokens: int) -> float:
        model.eval()
        n_seq = n_tokens // T
        total = 0.0
        for i in range(0, n_seq, args.micro_batch):
            j = min(i + args.micro_batch, n_seq)
            x = val[i * T : j * T].view(j - i, T)
            y = val[i * T + 1 : j * T + 1].view(j - i, T)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                total += cmodel(x, y).item() * (j - i)
        model.train()
        return total / n_seq

    print(
        f"params {sum(p.numel() for p in model.parameters())} args {vars(args)}",
        flush=True,
    )
    history, train_time, interval_loss, steps_in_interval, pos = (
        [],
        0.0,
        torch.zeros((), device=device),
        0,
        0,
    )
    torch.cuda.synchronize()
    t_interval = time.time()

    for step in range(args.steps):
        for _ in range(accum):
            chunk = torch.from_numpy(
                train[pos : pos + args.micro_batch * T + 1].astype(np.int64)
            ).to(device, non_blocking=True)
            pos += args.micro_batch * T
            x, y = (
                chunk[:-1].view(args.micro_batch, T),
                chunk[1:].view(args.micro_batch, T),
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = cmodel(x, y)
            (loss / accum).backward()
            interval_loss += loss.detach() / accum

        opt_step(step)
        for p in model.parameters():
            p.grad = None
        steps_in_interval += 1

        last = step + 1 == args.steps
        if (step + 1) % args.eval_every == 0 or last:
            torch.cuda.synchronize()
            dt = time.time() - t_interval
            train_time += dt
            rec = {
                "step": step + 1,
                "tokens": (step + 1) * args.batch_size * T,
                "train_loss": interval_loss.item() / steps_in_interval,
                "val_loss": evaluate(
                    args.final_eval_tokens if last else args.eval_tokens
                ),
                "train_time": train_time,
                "ms_per_step": dt / steps_in_interval * 1000,
            }
            history.append(rec)
            print(json.dumps(rec), flush=True)
            interval_loss.zero_()
            steps_in_interval = 0
            if not math.isfinite(rec["train_loss"]):
                break
            torch.cuda.synchronize()
            t_interval = time.time()

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "history": history}, f)


if __name__ == "__main__":
    main()
