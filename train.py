"""
train.py — trains the attractiveness model and saves the best checkpoint.

Usage:
    python train.py \
        --image_dir D:\warrior\Desktop\files\datasetv2\SCUT-FBP5500_v2\Images \
        --train_txt "D:\warrior\Desktop\files\datasetv2\SCUT-FBP5500_v2\train_test_files\split_of_60%training and 40%testing\train.txt" \
        --test_txt  "D:\warrior\Desktop\files\datasetv2\SCUT-FBP5500_v2\train_test_files\split_of_60%training and 40%testing\test.txt"
"""

import argparse
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import get_dataloaders
from model import build_model


def mae_on_scale(preds_norm, targets_norm):
    preds   = preds_norm   * 4.0 + 1.0
    targets = targets_norm * 4.0 + 1.0
    return (preds - targets).abs().mean().item()


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_mae  = 0.0

    for images, scores in tqdm(loader, desc="  train", leave=False):
        images = images.to(device)
        scores = scores.float().to(device)

        optimizer.zero_grad()
        preds = model(images)
        loss  = criterion(preds, scores)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)
        total_mae  += mae_on_scale(preds.detach(), scores.detach()) * len(images)

    n = len(loader.dataset)
    return total_loss / n, total_mae / n


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_mae  = 0.0

    for images, scores in tqdm(loader, desc="  val  ", leave=False):
        images = images.to(device)
        scores = scores.float().to(device)

        preds = model(images)
        loss  = criterion(preds, scores)

        total_loss += loss.item() * len(images)
        total_mae  += mae_on_scale(preds, scores) * len(images)

    n = len(loader.dataset)
    return total_loss / n, total_mae / n


def plot_curves(history, save_path="training_curves.png"):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"],   label="Val")
    ax1.set_title("MSE Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(epochs, history["train_mae"], label="Train")
    ax2.plot(epochs, history["val_mae"],   label="Val")
    ax2.set_title("MAE (1-5 scale)")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    print(f"[train] Curves saved -> {save_path}")


def main(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"[train] Using device: {device}")

    train_loader, val_loader = get_dataloaders(
        image_dir  = args.image_dir,
        train_txt  = args.train_txt,
        test_txt   = args.test_txt,
        batch_size = args.batch_size,
        num_workers = 0,  # always 0 on Windows
    )

    model = build_model(freeze_backbone=False).to(device)

    criterion = nn.MSELoss()

    backbone_params = [p for n, p in model.named_parameters() if "head" not in n]
    head_params     = list(model.head.parameters())

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr * 0.1},
        {"params": head_params,     "lr": args.lr},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history = {"train_loss": [], "val_loss": [], "train_mae": [], "val_mae": []}
    best_val_mae = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_mae = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_mae   = validate(model, val_loader, criterion, device)

        scheduler.step(val_mae)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"loss {train_loss:.4f}/{val_loss:.4f} | "
            f"MAE {train_mae:.3f}/{val_mae:.3f} | "
            f"{elapsed:.1f}s"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_mae":     val_mae,
                "args":        vars(args),
            }, args.output)
            print(f"  -> Saved best model (val MAE = {val_mae:.3f})")

    print(f"\n[train] Done. Best val MAE: {best_val_mae:.3f} on 1-5 scale.")
    plot_curves(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train attractiveness model")
    parser.add_argument("--image_dir",  required=True, help="Path to SCUT-FBP5500_v2/Images/")
    parser.add_argument("--train_txt",  required=True, help="Path to train.txt")
    parser.add_argument("--test_txt",   required=True, help="Path to test.txt")
    parser.add_argument("--epochs",     type=int,   default=30)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--output",     default="best_model.pth")
    args = parser.parse_args()
    main(args)
