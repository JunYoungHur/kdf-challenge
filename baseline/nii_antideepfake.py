"""Reference system Z2 and the features of B3: NII AntiDeepfake MMS-300M, a public multilingual
detector, applied without any training on our data (docs/EVAL_PLAN_EXT.md).

UNOFFICIAL PORT.  The inference script of the model card needs fairseq 0.12.2.  Here the same
network is built with transformers.Wav2Vec2Model and the released weights are loaded under renamed
keys.  Pre-processing and head follow the model card line by line:
    mono 16 kHz -> layer_norm over the whole utterance -> encoder output, no masking
    -> mean over time -> linear -> logits [fake, real]
Two checks must pass before anything is scored:
  1. every encoder parameter is filled by a checkpoint tensor of the same shape, and the tensors
     that are left over are only the ones not used at inference (quantizer, pre-training heads);
  2. a second implementation, written from the fairseq forward pass with the checkpoint's own
     tensor names, gives the same logits on a few dev files (max |difference| < 0.01).

Outputs
  <data_dir>/feats/niimms300m_<part>.npz   utt_id, X (pooled encoder output, 1024-d), margin
  results/scores_nii_mms300m.csv           utt_id, score (= fake logit - real logit, >= 0 is the
                                           model's own decision "fake"), p_fake

  python baseline/nii_antideepfake.py --data_dir kdf_data --limit 20       # code check, writes *_smoke files
  python baseline/nii_antideepfake.py --data_dir kdf_data --throttle 1.5
  python baseline/nii_antideepfake.py --data_dir kdf_data --parts reverb_eval --out results/scores_nii_reverb.csv --throttle 1.5
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import CROP, load_wav, read_csv, write_csv  # noqa: E402

TAG = "niimms300m"
PRE = "m_ssl.model."        # the checkpoint was saved from DeepfakeDetector.m_ssl.model (fairseq Wav2Vec2Model)
# (protocol file, split, part name used in the feature file, renderings or None for all)
JOBS = [("protocol.csv", "train", "train", ["c0"]),          # B3 trains on the train c0 rows only
        ("protocol.csv", "dev", "dev", None), ("protocol.csv", "eval", "eval", None),
        ("protocol_fleurs.csv", "dev", "fleurs_dev", None), ("protocol_fleurs.csv", "eval", "fleurs_eval", None),
        ("protocol_fleurs_fake.csv", "dev", "fleurs_fake_dev", None), ("protocol_fleurs_fake.csv", "eval", "fleurs_fake_eval", None),
        ("protocol_ext.csv", "eval", "ext_eval", None)]
# parts that are scored only when named with --parts (the default run and its score file stay as they are)
EXTRA = [("protocol_reverb.csv", "eval", "reverb_eval", None), ("protocol_room.csv", "eval", "room_eval", None),
         ("protocol_newgen.csv", "eval", "newgen_eval", None), ("protocol_wm.csv", "eval", "wm_eval", None),       # docs/EVAL_PLAN_REVERB.md
         ("protocol_x1fake.csv", "eval", "x1fake_eval", None)]                                                     # docs/EVAL_PLAN_X1FAKE.md
RULES = [   # transformers parameter name -> fairseq tensor name
    (r"^masked_spec_embed$", "mask_emb"),
    (r"^feature_extractor\.conv_layers\.(\d+)\.conv\.(weight|bias)$", r"feature_extractor.conv_layers.\1.0.\2"),
    (r"^feature_extractor\.conv_layers\.(\d+)\.layer_norm\.(weight|bias)$", r"feature_extractor.conv_layers.\1.2.1.\2"),
    (r"^feature_projection\.layer_norm\.(weight|bias)$", r"layer_norm.\1"),
    (r"^feature_projection\.projection\.(weight|bias)$", r"post_extract_proj.\1"),
    (r"^encoder\.pos_conv_embed\.conv\.bias$", "encoder.pos_conv.0.bias"),
    (r"^encoder\.pos_conv_embed\.conv\.(parametrizations\.weight\.original0|weight_g)$", "encoder.pos_conv.0.weight_g"),
    (r"^encoder\.pos_conv_embed\.conv\.(parametrizations\.weight\.original1|weight_v)$", "encoder.pos_conv.0.weight_v"),
    (r"^encoder\.layer_norm\.(weight|bias)$", r"encoder.layer_norm.\1"),
    (r"^encoder\.layers\.(\d+)\.attention\.(k_proj|v_proj|q_proj|out_proj)\.(weight|bias)$", r"encoder.layers.\1.self_attn.\2.\3"),
    (r"^encoder\.layers\.(\d+)\.layer_norm\.(weight|bias)$", r"encoder.layers.\1.self_attn_layer_norm.\2"),
    (r"^encoder\.layers\.(\d+)\.feed_forward\.intermediate_dense\.(weight|bias)$", r"encoder.layers.\1.fc1.\2"),
    (r"^encoder\.layers\.(\d+)\.feed_forward\.output_dense\.(weight|bias)$", r"encoder.layers.\1.fc2.\2"),
    (r"^encoder\.layers\.(\d+)\.final_layer_norm\.(weight|bias)$", r"encoder.layers.\1.final_layer_norm.\2")]
ALIAS = {"encoder.pos_conv.0.weight_g": "encoder.pos_conv.0.parametrizations.weight.original0",
         "encoder.pos_conv.0.weight_v": "encoder.pos_conv.0.parametrizations.weight.original1"}
UNUSED = ("quantizer.", "project_q.", "final_proj.")       # pre-training parts, not used with features_only=True


def fairseq_key(hk):
    for pat, rep in RULES:
        if re.match(pat, hk):
            return re.sub(pat, rep, hk)
    return None


def load_ported(weights_dir, device, verbose=True):
    """transformers encoder with the released weights, the linear head, and the raw fairseq-named tensors."""
    from safetensors.torch import load_file
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    ck = load_file(os.path.join(weights_dir, "model.safetensors"))
    fs = {k[len(PRE):]: v for k, v in ck.items() if k.startswith(PRE)}
    head = {k: v for k, v in ck.items() if not k.startswith(PRE)}
    assert set(head) == {"proj_fc.weight", "proj_fc.bias"}, f"unexpected top-level tensors: {sorted(head)}"
    assert tuple(head["proj_fc.weight"].shape) == (2, 1024), head["proj_fc.weight"].shape
    cfg = Wav2Vec2Config.from_json_file(os.path.join(weights_dir, "config.json"))
    cfg.apply_spec_augment = False                          # mask=False in the model card
    enc = Wav2Vec2Model(cfg)
    new, used = {}, set()
    for hk, tv in enc.state_dict().items():
        fk = fairseq_key(hk)
        if fk is not None and fk not in fs and ALIAS.get(fk) in fs:
            fk = ALIAS[fk]
        assert fk is not None and fk in fs, f"no checkpoint tensor for the parameter {hk}"
        assert tuple(fs[fk].shape) == tuple(tv.shape), f"shape mismatch {hk} {tuple(tv.shape)} <- {fk} {tuple(fs[fk].shape)}"
        new[hk] = fs[fk]
        used.add(fk)
    enc.load_state_dict(new, strict=True)
    left = sorted(set(fs) - used)
    bad = [k for k in left if not k.startswith(UNUSED)]
    assert not bad, f"checkpoint tensors that would be used at inference but were not loaded: {bad}"
    if verbose:
        print(f"port check 1: {len(new)} encoder parameters filled, {len(left)} checkpoint tensors left "
              f"(all in {UNUSED}), head {tuple(head['proj_fc.weight'].shape)}", flush=True)
    W, b = head["proj_fc.weight"].to(device), head["proj_fc.bias"].to(device)
    return enc.to(device).eval(), W, b, {k: v.to(device) for k, v in fs.items()}


def utt_norm(x):
    """layer_norm over each whole utterance, as torch.nn.functional.layer_norm(wav, wav.shape) in the model card."""
    return Fn.layer_norm(x, x.shape[1:])


@torch.inference_mode()
def forward(enc, W, b, x):
    """x: float32 [B, T] raw waveforms -> (pooled encoder output [B, 1024], logits [B, 2] = [fake, real])."""
    emb = enc(utt_norm(x)).last_hidden_state.mean(1)        # AdaptiveAvgPool1d(1) over time
    return emb, Fn.linear(emb, W, b)


@torch.inference_mode()
def reference_logits(fs, W, b, x, heads=16):
    """Second implementation: the fairseq wav2vec 2.0 forward pass (extractor_mode=layer_norm,
    layer_norm_first=True, mask=False, features_only=True) written out with the checkpoint's tensor names."""
    h = utt_norm(x).unsqueeze(1)
    for i, stride in enumerate([5, 2, 2, 2, 2, 2, 2]):
        p = f"feature_extractor.conv_layers.{i}."
        h = Fn.conv1d(h, fs[p + "0.weight"], fs[p + "0.bias"], stride=stride)
        h = Fn.layer_norm(h.transpose(1, 2), (h.shape[1],), fs[p + "2.1.weight"], fs[p + "2.1.bias"]).transpose(1, 2)
        h = Fn.gelu(h)
    h = h.transpose(1, 2)                                   # [B, T', 512]
    h = Fn.layer_norm(h, (h.shape[-1],), fs["layer_norm.weight"], fs["layer_norm.bias"])
    h = Fn.linear(h, fs["post_extract_proj.weight"], fs["post_extract_proj.bias"])
    g = fs.get("encoder.pos_conv.0.weight_g", fs.get(ALIAS["encoder.pos_conv.0.weight_g"]))
    v = fs.get("encoder.pos_conv.0.weight_v", fs.get(ALIAS["encoder.pos_conv.0.weight_v"]))
    w = v * (g / v.norm(dim=(0, 1), keepdim=True))          # weight_norm with dim=2
    k = w.shape[-1]
    pc = Fn.conv1d(h.transpose(1, 2), w, fs["encoder.pos_conv.0.bias"], padding=k // 2, groups=16)
    if k % 2 == 0:
        pc = pc[:, :, :-1]                                  # SamePad
    h = h + Fn.gelu(pc).transpose(1, 2)
    B, T, C = h.shape
    d = C // heads
    n_layers = 1 + max(int(m.group(1)) for m in (re.match(r"encoder\.layers\.(\d+)\.", key) for key in fs) if m)
    for i in range(n_layers):
        p = f"encoder.layers.{i}."
        lin = lambda name, t: Fn.linear(t, fs[p + name + ".weight"], fs[p + name + ".bias"])
        y = Fn.layer_norm(h, (C,), fs[p + "self_attn_layer_norm.weight"], fs[p + "self_attn_layer_norm.bias"])
        split = lambda t: t.view(B, T, heads, d).transpose(1, 2)
        q, kk, vv = split(lin("self_attn.q_proj", y)) * d ** -0.5, split(lin("self_attn.k_proj", y)), split(lin("self_attn.v_proj", y))
        att = torch.softmax(q @ kk.transpose(-1, -2), dim=-1) @ vv
        h = h + lin("self_attn.out_proj", att.transpose(1, 2).reshape(B, T, C))
        y = Fn.layer_norm(h, (C,), fs[p + "final_layer_norm.weight"], fs[p + "final_layer_norm.bias"])
        h = h + lin("fc2", Fn.gelu(lin("fc1", y)))
    h = Fn.layer_norm(h, (C,), fs["encoder.layer_norm.weight"], fs["encoder.layer_norm.bias"])
    return Fn.linear(h.mean(1), W, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="kdf_data")
    ap.add_argument("--weights", default="third_party/nii_mms300m_anti_deepfake")
    ap.add_argument("--out", default="results/scores_nii_mms300m.csv")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="code check: first N rows of every part, outputs get a _smoke suffix")
    ap.add_argument("--verify", type=int, default=8, help="number of dev files for the second-implementation check")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--throttle", type=float, default=0.0, help="sleep throttle x (time of the batch) after every batch")
    ap.add_argument("--parts", nargs="*", default=None,
                    help="score only these parts, e.g. reverb_eval (use together with --out so the main score file is not replaced)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    jobs = JOBS if a.parts is None else [j for j in JOBS + EXTRA if j[2] in a.parts]
    assert jobs and (a.parts is None or len(jobs) == len(a.parts)), f"unknown part in {a.parts}"
    assert a.parts is None or a.out != ap.get_default("out"), "--parts needs its own --out"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    D = os.path.join(ROOT, a.data_dir)
    enc, W, b, fs = load_ported(os.path.join(ROOT, a.weights), a.device)
    wav = lambda r: load_wav(os.path.join(D, r["path"]))[:CROP]

    dev = [r for r in read_csv(os.path.join(D, "protocol.csv")) if r["split"] == "dev" and r["rendering"] == "c0"]
    pick = dev[:: max(1, len(dev) // a.verify)][: a.verify]                     # spread over the systems
    x = torch.from_numpy(np.stack([wav(r) for r in pick])).to(a.device)
    diff = (forward(enc, W, b, x)[1] - reference_logits(fs, W, b, x)).abs().max().item()
    one = (forward(enc, W, b, x[:1])[1] - forward(enc, W, b, x)[1][:1]).abs().max().item()
    print(f"port check 2: {len(pick)} dev files, max |logit difference| to the second implementation {diff:.2e} "
          f"(limit {a.tol}); batch of 1 vs batch of {len(pick)}: {one:.2e}", flush=True)
    assert diff < a.tol and one < a.tol, "the port does not reproduce the reference forward pass"
    del fs

    sm = "_smoke" if a.limit else ""
    scores = []
    for proto, split, part, rends in jobs:
        pf = os.path.join(D, proto)
        if not os.path.exists(pf):
            print(f"{part}: {proto} not found, skipped", flush=True)
            continue
        rows = [r for r in read_csv(pf) if r["split"] == split and (rends is None or r["rendering"] in rends)]
        if a.limit:
            rows = rows[: a.limit]
        out = os.path.join(D, "feats", f"{TAG}{sm}_{part}.npz")
        old = {}
        if os.path.exists(out):
            z = np.load(out, allow_pickle=True)
            old = {u: (e, float(m)) for u, e, m in zip(z["utt_id"], z["X"], z["margin"])}
        todo = [r for r in rows if r["utt_id"] not in old]
        for i in tqdm(range(0, len(todo), a.batch), desc=part, mininterval=15):
            t0 = time.time()
            chunk = todo[i: i + a.batch]
            emb, lg = forward(enc, W, b, torch.from_numpy(np.stack([wav(r) for r in chunk])).to(a.device))
            for r, e, l in zip(chunk, emb.cpu().numpy(), lg.cpu().numpy()):
                old[r["utt_id"]] = (e.astype(np.float32), float(l[0]) - float(l[1]))     # index 0 = fake, 1 = real
            if a.throttle > 0:
                time.sleep(a.throttle * (time.time() - t0))
        ids = [r["utt_id"] for r in rows]
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, utt_id=np.array(ids), X=np.stack([old[u][0] for u in ids]), margin=np.array([old[u][1] for u in ids]))
        scores += [{"utt_id": u, "score": f"{old[u][1]:.6f}", "p_fake": f"{1 / (1 + np.exp(-old[u][1])):.6f}"} for u in ids]
        print(f"{part}: {len(ids)} files ({len(todo)} new) -> {out}", flush=True)
    assert len({s["utt_id"] for s in scores}) == len(scores), "duplicate utt_id across the parts"
    op = os.path.join(ROOT, a.out.replace(".csv", f"{sm}.csv"))
    write_csv(op, scores, ["utt_id", "score", "p_fake"])
    print(f"{len(scores)} scores -> {op}")


if __name__ == "__main__":
    main()
