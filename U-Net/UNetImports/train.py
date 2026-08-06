import time
import os
import math
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.segmentation import DiceScore

from .architecture import UNet
from .config import LEARNING_RATE, USE_DROPOUT, DROPOUT_P


def train_model(
    train_dl,
    validation_dl,
    epochs,
    device,
    measure,
    component,
    noise_type,
    noise_variance,
    tensorboard_directory="runs",
    checkpoint_directory="models",
    save_every=0,
    resume_checkpoint=None,
    resume_latest=False,
):
    """Train a U-Net using the fixed publication-pipeline settings.

    - checkpoint_directory: directory where model checkpoints are saved
    - save_every: save a checkpoint every `save_every` epochs (0 disables)
    - resume_checkpoint: path to a checkpoint file to resume from
    - resume_latest: if True and resume_checkpoint is None, auto-resume the
      latest checkpoint for this run configuration

    TensorBoard logs and model checkpoints are saved under directories that
    include the run configuration and a timestamp so different experiments don't
    overwrite each other.
    """

    def _find_latest_checkpoint(base_dir, run_prefix):
        if not os.path.isdir(base_dir):
            return None
        run_dirs = []
        for name in os.listdir(base_dir):
            if not name.startswith(run_prefix + "_"):
                continue
            remainder = name[len(run_prefix) + 1:]
            # Only match folders that end directly in the timestamp to avoid
            # picking runs with different mode tags.
            if len(remainder) != 15 or remainder[8] != "-" or not remainder.replace("-", "").isdigit():
                continue
            if name.startswith(run_prefix + "_"):
                full = os.path.join(base_dir, name)
                if os.path.isdir(full):
                    run_dirs.append(full)
        if not run_dirs:
            return None
        epoch_candidates = []
        for run_dir in run_dirs:
            for fname in os.listdir(run_dir):
                if fname.startswith("epoch_") and fname.endswith(".pt"):
                    try:
                        num = int(fname.split("_", 1)[1].split(".")[0])
                    except ValueError:
                        continue
                    epoch_candidates.append((num, os.path.getmtime(run_dir), os.path.join(run_dir, fname)))
        if epoch_candidates:
            epoch_candidates.sort(key=lambda x: (x[0], x[1]))
            return epoch_candidates[-1][2]
        # Fall back to best/final from the most recently modified run dir.
        latest_dir = max(run_dirs, key=os.path.getmtime)
        for fallback in ("best.pt", "final.pt"):
            fallback_path = os.path.join(latest_dir, fallback)
            if os.path.isfile(fallback_path):
                return fallback_path
        return None

    # Create model using the fixed settings from config.py.
    model = UNet(
        in_channels=1,
        out_channels=2,
        use_dropout=USE_DROPOUT,
        dropout_p=DROPOUT_P,
    ).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    start = time.time()

    # Build descriptive run name and timestamp so logs/checkpoints are separated
    run_name = f"{measure}_{component}"
    if noise_type is not None:
        run_name += f"_{noise_type}_{noise_variance}"

    if resume_checkpoint is None and resume_latest:
        resume_checkpoint = _find_latest_checkpoint(checkpoint_directory, run_name)
        if resume_checkpoint is None:
            print(f"No checkpoint found to resume for run '{run_name}'. Starting fresh.")

    ckpt_dir = None
    if resume_checkpoint is not None and os.path.isfile(resume_checkpoint):
        ckpt_dir = os.path.dirname(resume_checkpoint)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    tb_run_dir = os.path.join(tensorboard_directory, f"{run_name}_{timestamp}")
    writer = SummaryWriter(tb_run_dir)

    # Create checkpoint dir
    if ckpt_dir is None:
        ckpt_dir = os.path.join(checkpoint_directory, f"{run_name}_{timestamp}")
    os.makedirs(ckpt_dir, exist_ok=True)

    # Optional: add graph (best-effort)
    try:
        xb, _ = next(iter(train_dl))
        writer.add_graph(model, xb.to(device))
    except Exception:
        pass

    # Dice on class indices, foreground only
    train_dice = DiceScore(num_classes=2, average="macro",
                           include_background=False, input_format="index").to(device)
    val_dice = DiceScore(num_classes=2, average="macro",
                         include_background=False, input_format="index").to(device)

    best_val_dice = -math.inf
    start_epoch = 0

    if resume_checkpoint is not None and os.path.isfile(resume_checkpoint):
        checkpoint = torch.load(resume_checkpoint, map_location=device)
        try:
            model.load_state_dict(checkpoint["model_state_dict"])
        except RuntimeError as exc:
            print(f"Checkpoint incompatible with current model. Starting fresh. ({exc})")
            resume_checkpoint = None
        else:
            print(f"Resuming from checkpoint: {resume_checkpoint}")
            optimiser.load_state_dict(checkpoint["optim_state_dict"])
            best_val_dice = checkpoint.get("val_dice", best_val_dice)
            start_epoch = checkpoint.get("epoch", 0) + 1

    if start_epoch >= epochs:
        writer.close()
        return model

    for epoch in range(start_epoch, epochs):
        # ---- Train ----
        model.train()
        train_dice.reset()
        epoch_loss = 0.0

        for images, annotations in train_dl:
            images = images.to(device)            # [B,1,H,W], float32
            y = annotations.to(device).long()     # [B,H,W], 0/1

            optimiser.zero_grad(set_to_none=True)
            logits = model(images)                # [B,2,H,W]
            loss = loss_fn(logits, y)
            loss.backward()
            optimiser.step()

            epoch_loss += loss.item()
            preds = logits.argmax(1)              # [B,H,W]
            train_dice.update(preds, y)

        avg_train_loss = epoch_loss / len(train_dl)
        avg_train_dice = train_dice.compute().item()

        current_lr = optimiser.param_groups[0]["lr"]
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Dice/Train", avg_train_dice, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        print(f"\n--- Epoch {epoch}: train loss {avg_train_loss:.4f}, dice {avg_train_dice:.4f}, time {time.time()-start:.2f}s")

        # ---- Validate ----
        model.eval()
        val_dice.reset()
        val_loss = 0.0

        with torch.inference_mode():
            for images, annotations in validation_dl:
                images = images.to(device)
                y = annotations.to(device).long()

                logits = model(images)
                loss = loss_fn(logits, y)
                val_loss += loss.item()

                preds = logits.argmax(1)
                val_dice.update(preds, y)

        avg_val_loss = val_loss / len(validation_dl)
        avg_val_dice = val_dice.compute().item()
        writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
        writer.add_scalar("Dice/Validation", avg_val_dice, epoch)

        print(f"Epoch {epoch}: val loss {avg_val_loss:.4f}, dice {avg_val_dice:.4f}, time {time.time()-start:.2f}s\n")

        # ---- Checkpointing ----
        # Save best model
        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            best_path = os.path.join(ckpt_dir, "best.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optim_state_dict": optimiser.state_dict(),
                "val_dice": avg_val_dice,
            }, best_path)

        # Periodic checkpointing
        if save_every and (epoch + 1) % save_every == 0:
            epoch_path = os.path.join(ckpt_dir, f"epoch_{epoch+1}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optim_state_dict": optimiser.state_dict(),
                "val_dice": avg_val_dice,
            }, epoch_path)

    # Save final model
    final_path = os.path.join(ckpt_dir, "final.pt")
    torch.save({
        "epoch": epochs - 1,
        "model_state_dict": model.state_dict(),
        "optim_state_dict": optimiser.state_dict(),
        "val_dice": best_val_dice,
    }, final_path)

    writer.close()
    return model
