"""
Train one segmentation model from a split file, keep the epoch with the best
validation IoU, and write binarised test masks for the POD engine.

    python src/seg_train.py --split splits/leave_out_DeepCrack.json \
        --data-root <crackseg9k root> --out <runs dir> --seed 20261126

A split file (built by src/splits.py) lists train, val and test items, each
{"image_id", "img", "gt", "source"} with paths relative to --data-root.

Everything that is reported together uses the same architecture, encoder,
epochs, batch size, loss, augmentation and threshold; only the split and the
seed change. Model selection uses validation foreground IoU, never the last
epoch. Evaluation images are never augmented.

Outputs under <out>/<run_name>/:
  preds/<image_id>.png   binarised mask (sigmoid >= threshold), 0/255
  best.pt                best-epoch weights (stays out of git; release only)
  history.csv            per-epoch train loss and val IoU
  test_iou.csv           per-image test IoU, with source
  manifest.json          git SHA, split SHA-256, args, seed, package
                         versions, device, best epoch, val IoU, threshold

Device-agnostic: --device auto picks CUDA when present, else CPU.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

THRESHOLD = 0.5
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------
# determinism
# --------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _worker_init(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def load_mask(path) -> np.ndarray:
    return np.array(Image.open(path).convert("L")) > 127


class SegSet(Dataset):
    """Image + binary mask. `augment` only for the training set."""

    def __init__(self, items, root: Path, augment: bool, size: int):
        self.items, self.root, self.augment, self.size = items, root, augment, size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(self.root / it["img"]).convert("RGB")
        gt = Image.open(self.root / it["gt"]).convert("L")
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BILINEAR)
        if gt.size != (self.size, self.size):
            gt = gt.resize((self.size, self.size), Image.NEAREST)
        x = np.asarray(img, dtype=np.float32) / 255.0
        y = (np.asarray(gt) > 127).astype(np.float32)
        if self.augment:
            # geometric only: flips and 90-degree turns keep crack width exact
            if np.random.rand() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if np.random.rand() < 0.5:
                x, y = x[::-1], y[::-1]
            k = np.random.randint(4)
            x, y = np.rot90(x, k), np.rot90(y, k)
            # mild photometric jitter, image only
            x = np.clip(x * np.random.uniform(0.8, 1.2)
                        + np.random.uniform(-0.08, 0.08), 0.0, 1.0)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        y = torch.from_numpy(np.ascontiguousarray(y))[None]
        return x, y, i


# --------------------------------------------------------------------------
# model, loss, metric
# --------------------------------------------------------------------------

def build_model(arch: str, encoder: str, pretrained: bool):
    import segmentation_models_pytorch as smp
    weights = "imagenet" if pretrained else None
    if arch == "unet":
        return smp.Unet(encoder, encoder_weights=weights, classes=1)
    if arch == "deeplabv3plus":
        return smp.DeepLabV3Plus(encoder, encoder_weights=weights, classes=1)
    if arch == "segformer":
        return smp.Segformer(encoder, encoder_weights=weights, classes=1)
    raise ValueError(arch)


def bce_dice_loss(logits, y):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum(dim=(1, 2, 3))
    denom = p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return bce + dice.mean()


@torch.no_grad()
def run_eval(model, loader, device, amp_dtype, items=None, pred_dir=None):
    """
    Dataset-level foreground IoU (sum of intersections / sum of unions), plus
    per-image IoU. Writes binarised PNGs when pred_dir is given.
    """
    model.eval()
    inter_sum = union_sum = 0
    per_image = []
    for x, y, idx in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=amp_dtype is not None):
            logits = model(x)
        pred = torch.sigmoid(logits.float()) >= THRESHOLD
        yt = y > 0.5
        inter = (pred & yt).sum(dim=(1, 2, 3))
        union = (pred | yt).sum(dim=(1, 2, 3))
        inter_sum += int(inter.sum())
        union_sum += int(union.sum())
        for k in range(x.shape[0]):
            i = int(idx[k])
            u = int(union[k])
            per_image.append((i, int(inter[k]) / u if u else float("nan")))
            if pred_dir is not None:
                it = items[i]
                m = pred[k, 0].cpu().numpy().astype(np.uint8) * 255
                gt_size = Image.open(loader.dataset.root / it["gt"]).size
                im = Image.fromarray(m)
                if im.size != gt_size:
                    im = im.resize(gt_size, Image.NEAREST)
                im.save(pred_dir / f"{it['image_id']}.png")
    iou = inter_sum / union_sum if union_sum else float("nan")
    return iou, per_image


# --------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha(repo: Path) -> str:
    try:
        sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse",
                                       "HEAD"], stderr=subprocess.DEVNULL)
        dirty = subprocess.check_output(["git", "-C", str(repo), "status",
                                         "--porcelain", "--untracked-files=no"])
        return sha.decode().strip() + ("-dirty" if dirty.strip() else "")
    except Exception:
        return "unknown"


def source_tree_sha256(src_dir: Path) -> str:
    """Hash of every src/*.py (name + bytes), so a run is traceable before any commit."""
    h = hashlib.sha256()
    for p in sorted(src_dir.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def package_versions() -> dict:
    out = {"python": sys.version.split()[0], "torch": torch.__version__,
           "numpy": np.__version__}
    for name in ("segmentation_models_pytorch", "timm", "PIL"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except Exception:
            out[name] = "missing"
    return out


def device_string(device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return f"cpu ({platform.processor() or platform.machine()})"


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--arch", default="unet",
                    choices=["unet", "deeplabv3plus", "segformer"])
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"])
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test: use only the first N items per role")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    roles = {r: split[r] for r in ("train", "val", "test")}
    if args.limit:
        roles = {r: v[:args.limit] for r, v in roles.items()}
    for r, v in roles.items():
        if not v:
            raise SystemExit(f"split role '{r}' is empty")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    amp_dtype = None
    if args.amp != "off" and device.type == "cuda":
        amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16

    run_name = args.run_name or (f"{args.split.stem}__{args.arch}-"
                                 f"{args.encoder}__seed{args.seed}")
    out = args.out / run_name
    pred_dir = out / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    g = torch.Generator()
    g.manual_seed(args.seed)
    common = dict(num_workers=args.workers, worker_init_fn=_worker_init,
                  pin_memory=device.type == "cuda",
                  persistent_workers=args.workers > 0)
    train_dl = DataLoader(SegSet(roles["train"], args.data_root, True,
                                 args.size),
                          batch_size=args.batch_size, shuffle=True,
                          drop_last=True, generator=g, **common)
    val_dl = DataLoader(SegSet(roles["val"], args.data_root, False, args.size),
                        batch_size=args.batch_size, shuffle=False, **common)

    model = build_model(args.arch, args.encoder,
                        not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    history, best_iou, best_epoch = [], -1.0, -1
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y, _ in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device,
                                                          non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_dtype is not None):
                logits = model(x)
            loss = bce_dice_loss(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.detach().item())
        sched.step()
        val_iou, _ = run_eval(model, val_dl, device, amp_dtype)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_iou": val_iou,
                        "elapsed_s": round(time.time() - t0, 1)})
        if val_iou > best_iou:
            best_iou, best_epoch = val_iou, epoch
            torch.save(model.state_dict(), out / "best.pt")
        print(f"[{run_name}] epoch {epoch}/{args.epochs} "
              f"loss {np.mean(losses):.4f} val IoU {val_iou:.4f} "
              f"(best {best_iou:.4f} @ {best_epoch})", flush=True)

    with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    # test with the best-validation weights, never the last epoch
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    test_items = roles["test"]
    test_dl = DataLoader(SegSet(test_items, args.data_root, False, args.size),
                         batch_size=args.batch_size, shuffle=False,
                         num_workers=args.workers)
    test_iou, per_image = run_eval(model, test_dl, device, amp_dtype,
                                   items=test_items, pred_dir=pred_dir)
    with open(out / "test_iou.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "source", "iou"])
        for i, v in sorted(per_image):
            w.writerow([test_items[i]["image_id"], test_items[i]["source"], v])

    by_src: dict[str, list] = {}
    for i, v in per_image:
        by_src.setdefault(test_items[i]["source"], []).append(v)

    manifest = {
        "run_name": run_name,
        "split_file": args.split.name,
        "split_sha256": sha256_file(args.split),
        "split_name": split.get("name"),
        "held_out_source": split.get("held_out_source"),
        "condition": split.get("condition"),
        "n_items": {r: len(v) for r, v in roles.items()},
        "limit": args.limit,
        "args": {k: str(v) if isinstance(v, Path) else v
                 for k, v in vars(args).items()},
        "threshold": THRESHOLD,
        "best_epoch": best_epoch,
        "best_val_iou": best_iou,
        "test_iou_dataset_level": test_iou,
        "test_iou_mean_image_by_source": {
            s: float(np.nanmean(v)) for s, v in sorted(by_src.items())},
        "git_sha": git_sha(Path(__file__).resolve().parents[1]),
        "src_sha256": source_tree_sha256(Path(__file__).resolve().parent),
        "packages": package_versions(),
        "device": device_string(device),
        "amp": str(amp_dtype),
        "train_seconds": round(time.time() - t0, 1),
        "host_os": platform.platform(),
        "cpu_threads": os.cpu_count(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                       encoding="utf-8")
    print(f"[{run_name}] best epoch {best_epoch} val IoU {best_iou:.4f} | "
          f"test IoU {test_iou:.4f}", flush=True)


if __name__ == "__main__":
    main()
