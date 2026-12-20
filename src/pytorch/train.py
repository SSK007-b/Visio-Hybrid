import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.pytorch.dataset import build_loaders, load_config, set_seed
from src.pytorch.eval import full_report, predict
from src.pytorch.model import CNNTransformer


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp=False):
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    ys, ps = [], []
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            total += loss.item() * x.size(0)
            n += x.size(0)
            ys.append(y.cpu().numpy())
            ps.append(logits.argmax(1).cpu().numpy())
    ys, ps = np.concatenate(ys), np.concatenate(ps)
    return total / n, float((ys == ps).mean()), f1_score(ys, ps, average="macro"), ys, ps


def main(config_path):
    cfg = load_config(config_path)
    t = cfg["train"]
    set_seed(cfg["data"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(t["amp"]) and device.type == "cuda"
    print("Device:", device, "| AMP:", amp)

    train_loader, val_loader, class_weights, classes = build_loaders(cfg)
    model = CNNTransformer(cfg).to(device)
    print("Params:", sum(p.numel() for p in model.parameters()) / 1e6, "M")

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    ckpt_dir = Path(cfg["paths"]["checkpoints"]); ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(cfg["paths"]["outputs"]); out_dir.mkdir(parents=True, exist_ok=True)

    best_f1, bad, history = -1.0, 0, []
    for epoch in range(1, t["epochs"] + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scaler, amp)
        va = run_epoch(model, val_loader, criterion, device, amp=amp)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr[0], train_acc=tr[1], train_f1=tr[2],
                            val_loss=va[0], val_acc=va[1], val_f1=va[2]))
        print(f"[{epoch:02d}] train loss {tr[0]:.4f} acc {tr[1]:.4f} | "
              f"val loss {va[0]:.4f} acc {va[1]:.4f} macroF1 {va[2]:.4f}")

        if va[2] > best_f1:
            best_f1, bad = va[2], 0
            torch.save({"model": model.state_dict(), "config": cfg, "classes": classes,
                        "epoch": epoch, "val_f1": best_f1}, ckpt_dir / "best.pt")
        else:
            bad += 1
            if bad >= t["patience"]:
                print("Early stopping.")
                break

    json.dump(history, open(out_dir / "history.json", "w"), indent=2)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot([h["train_loss"] for h in history], label="train")
    ax[0].plot([h["val_loss"] for h in history], label="val"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot([h["train_acc"] for h in history], label="train")
    ax[1].plot([h["val_acc"] for h in history], label="val"); ax[1].set_title("Accuracy"); ax[1].legend()
    plt.tight_layout(); plt.savefig(out_dir / "curves.png", dpi=150); plt.close()

    # Final report with the BEST weights
    ckpt = torch.load(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    y, p, pr = predict(model, val_loader, device)
    full_report(y, p, pr, classes, out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pytorch/config.yaml")
    main(ap.parse_args().config)