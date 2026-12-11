"""Stronger baseline: XLS-R 300M fine-tuned end to end (docs/EVAL_PLAN_FT.md).

Same folds, seeds, training speakers and training rows (c0 only) as scripts/run_logo.py; only the
detector changes: the whole backbone is updated, the head is a linear layer on the time-averaged
last hidden state.  No augmentation.  One score file per (fold, seed); finished runs are skipped,
so the script can be stopped and started again.

  python scripts/run_finetune.py --data_dir kdf_data --pilot --folds all --seeds 2026      # dev only, EER per epoch
  python scripts/run_finetune.py --data_dir kdf_data                                       # all folds, scores dev + eval
  python scripts/run_logo.py --data_dir kdf_data --split eval --scores_dir results/ft --tag ft

--throttle t sleeps t x (step time) after every step: 1.0 = about half GPU load.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import CROP, load_wav, read_csv, write_csv  # noqa: E402
from evaluation.metrics import eer  # noqa: E402

MODEL = "facebook/wav2vec2-xls-r-300m"


class Detector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import Wav2Vec2Model
        self.ssl = Wav2Vec2Model.from_pretrained(MODEL, layerdrop=0.0, apply_spec_augment=False)
        self.head = torch.nn.Linear(self.ssl.config.hidden_size, 1)

    def forward(self, x):
        return self.head(self.ssl(x).last_hidden_state.mean(1)).squeeze(-1)


def load_batch(D, rows):
    x = np.stack([load_wav(os.path.join(D, r["path"]))[:CROP] for r in rows])
    return torch.from_numpy((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-7))


def score(model, D, rows, a, desc):
    model.eval()
    out = []
    with torch.inference_mode():
        for i in tqdm(range(0, len(rows), a.score_batch), desc=desc, mininterval=30):
            t0 = time.time()
            with torch.autocast("cuda"):
                out.append(model(load_batch(D, rows[i: i + a.score_batch]).to("cuda")).float().cpu().numpy())
            time.sleep(a.throttle * (time.time() - t0))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--folds", nargs="+", default=None, help="all, without_<generator>; default = every fold")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--score_batch", type=int, default=32)
    ap.add_argument("--throttle", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many training rows per class, 64 scored rows")
    ap.add_argument("--pilot", action="store_true", help="dev only: seen-generator EER on the threshold half after every epoch")
    ap.add_argument("--arm", default="A", choices=["A", "B", "C"], help="docs/EVAL_PLAN_2CORPUS.md: B adds real FLEURS T to "
                    "training, C adds real FLEURS T and FLEURS-T-condition fakes.  Scores go to <out>_<arm> for B and C")
    ap.add_argument("--out", default="results/ft")
    ap.add_argument("--extra", nargs="*", default=[], help="more protocol files of data_dir whose rows are scored too (rows already listed are skipped)")
    ap.add_argument("--save_dir", default=None, help="keep the trained weights here (relative to data_dir) as <arm>_<fold>_s<seed>.pt")
    a = ap.parse_args()
    if a.arm != "A":
        a.out += "_" + a.arm
    D = os.path.join(ROOT, a.data_dir)
    out_dir = os.path.join(ROOT, a.out)
    os.makedirs(out_dir, exist_ok=True)
    P = read_csv(os.path.join(D, "protocol.csv"))
    tr = [r for r in P if r["split"] == "train" and r["rendering"] == "c0"]
    dev = [r for r in P if r["split"] == "dev"]
    gens = sorted({r["system"] for r in tr} - {"human"})
    folds = {"all": gens, **{f"without_{g}": [x for x in gens if x != g] for g in gens}}
    PFd = [r for r in read_csv(os.path.join(D, "protocol_fleurs.csv")) if r["split"] == "dev" and r["rendering"] == "c0"]
    FKd = [r for r in read_csv(os.path.join(D, "protocol_fleurs_fake.csv")) if r["split"] == "dev"]
    fl_sent = sorted({r["speaker"] for r in PFd})
    spk_all, dev_spk = sorted({r["speaker"] for r in tr}), sorted({r["speaker"] for r in dev})
    if a.pilot:
        te = [r for r in dev if r["rendering"] == "c0"]
    else:
        te = dev + [r for r in P if r["split"] == "eval"] + read_csv(os.path.join(D, "protocol_fleurs.csv")) \
            + read_csv(os.path.join(D, "protocol_fleurs_fake.csv"))
    if a.limit:
        te = te[:64]
    for f in a.extra:
        have = {r["utt_id"] for r in te}
        ex = [r for r in read_csv(os.path.join(D, f)) if r["utt_id"] not in have]
        te = te + (ex[:: max(1, len(ex) // 16)] if a.limit else ex)
    for name in a.folds or list(folds):
        seen = folds[name]
        for seed in a.seeds:
            op = os.path.join(out_dir, f"scores_{name}_s{seed}.csv")
            if os.path.exists(op) and not a.pilot:
                print(f"skip {name} seed {seed}: {op} exists")
                continue
            keep = set(np.random.default_rng(seed).choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
            neg = [r for r in tr if r["speaker"] in keep and r["system"] == "human"]
            pos = [r for r in tr if r["speaker"] in keep and r["system"] in seen]
            T = set(np.random.default_rng(seed).permutation(fl_sent)[: len(fl_sent) // 2])   # same split as run_two_corpus.py
            if a.arm != "A":
                neg = neg + [r for r in PFd if r["speaker"] in T]
            if a.arm == "C":
                pos = pos + [r for r in FKd if r["speaker"] in T and r["system"][: -len("_fleurs")] in seen]
            if a.limit:
                neg, pos = neg[-a.limit:], pos[-a.limit:]
            rows, y = neg + pos, np.r_[np.zeros(len(neg)), np.ones(len(pos))].astype(np.float32)
            X = torch.stack([load_batch(D, [r])[0] for r in tqdm(rows, desc="load train", mininterval=30)])
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Detector().to("cuda")
            opt = torch.optim.AdamW([{"params": model.ssl.parameters(), "lr": a.lr},
                                     {"params": model.head.parameters(), "lr": a.head_lr}], weight_decay=0.01)
            steps = a.epochs * (len(rows) // a.batch)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * steps), max(0.0, (steps - s) / (0.9 * steps))))
            scaler = torch.amp.GradScaler("cuda")
            lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(len(neg) / len(pos), device="cuda"))
            hist = []
            t_run = time.time()
            for ep in range(a.epochs):
                model.train()
                perm, tot = rng.permutation(len(rows)), 0.0
                for i in tqdm(range(0, len(perm) - a.batch + 1, a.batch), desc=f"{name} s{seed} ep{ep + 1}", mininterval=30):
                    t0, idx = time.time(), perm[i: i + a.batch]
                    with torch.autocast("cuda"):
                        loss = lossf(model(X[idx].to("cuda")).float(), torch.from_numpy(y[idx]).to("cuda"))
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    tot += loss.item()
                    time.sleep(a.throttle * (time.time() - t0))
                h = {"epoch": ep + 1, "train_loss": tot / max(1, len(perm) // a.batch)}
                if a.pilot:
                    s = dict(zip([r["utt_id"] for r in te], score(model, D, te, a, "score dev")))
                    half = set(np.random.default_rng(seed).permutation(dev_spk)[: len(dev_spk) // 2])
                    g = lambda sy: np.array([s[r["utt_id"]] for r in te if r["speaker"] in half and r["system"] == sy])
                    hA, gA = g("human"), np.concatenate([g(sy) for sy in seen])
                    h["dev_seen_eer"] = 100 * eer(np.r_[np.zeros(len(hA)), np.ones(len(gA))], np.r_[hA, gA])[0]
                    h["dev_real_score_std"], h["dev_gap"] = float(hA.std()), float(np.median(gA) - np.median(hA))
                print(json.dumps(h), flush=True)
                hist.append(h)
            if a.pilot:
                json.dump({"lr": a.lr, "epochs": a.epochs, "batch": a.batch, "history": hist},
                          open(os.path.join(out_dir, f"pilot_{name}_s{seed}_lr{a.lr:g}.json"), "w"), indent=1)
            else:
                if a.save_dir:
                    os.makedirs(os.path.join(D, a.save_dir), exist_ok=True)
                    torch.save(model.state_dict(), os.path.join(D, a.save_dir, f"{a.arm}_{name}_s{seed}.pt"))
                s = score(model, D, te, a, "score")
                write_csv(op, [{"utt_id": r["utt_id"], "score": f"{v:.6f}"} for r, v in zip(te, s)], ["utt_id", "score"])
                json.dump({"lr": a.lr, "epochs": a.epochs, "batch": a.batch, "n_neg": len(neg), "n_pos": len(pos),
                           "history": hist, "minutes": (time.time() - t_run) / 60},
                          open(op[:-4] + ".json", "w"), indent=1)
                print(f"-> {op} ({(time.time() - t_run) / 60:.1f} min)", flush=True)
            del model, opt, X
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
