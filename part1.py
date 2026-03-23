"""
Part 1: Empirical Coding Task
The Effect of Model Compression on Unlearning

Implements:
1. Train ResNet-18 on CIFAR-10
2. Unlearning via (a) Unconstrained Gradient Ascent, (b) GA+GDR (with retain constraint)
3. Quantization attack (8-bit dynamic quantization)
4. Evaluation and visualizations
"""

import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "/ssd_scratch/akr/data"
SAVE_DIR = "/ssd_scratch/akr/outputs"
os.makedirs(SAVE_DIR, exist_ok=True)
BASE_MODEL_PATH = os.path.join(SAVE_DIR, "base_model.pth")

FORGET_CLASS = 3  # CIFAR-10 class "cat"
NUM_CLASSES = 10
BATCH_SIZE = 128

# Training hyperparams
TRAIN_EPOCHS = 30
TRAIN_LR = 0.1
FORCE_RETRAIN_BASE = False  # Set True to ignore checkpoint and retrain

# Unlearning hyperparams — tiny LR and minimal steps (critical constraint)
# Without momentum, LR=1e-4 is ~10x weaker than LR=1e-4 + momentum 0.9.
# 5e-4 without momentum gives similar per-step magnitude while keeping
# individual weight perturbations small (no velocity accumulation).
UNLEARN_LR = 5e-4
UNLEARN_MAX_STEPS = 500  # ceiling; early-stop when forget acc < target
FORGET_TARGET = 10.0     # stop unlearning once forget acc drops below this
GDR_LAMBDA=1.0

# Quantization hyperparams
# Use an 8-bit default to match common PTQ settings and avoid over-destructive
# behavior that can mask "recovery after quantization" effects.
QUANT_BITS = 8

# ──────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

trainset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True,
                                        download=True, transform=transform_train)
testset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False,
                                       download=True, transform=transform_test)

# Split into forget / retain sets (train)
forget_train_idx = [i for i, (_, y) in enumerate(trainset) if y == FORGET_CLASS]
retain_train_idx = [i for i, (_, y) in enumerate(trainset) if y != FORGET_CLASS]

forget_trainset = Subset(trainset, forget_train_idx)
retain_trainset = Subset(trainset, retain_train_idx)

forget_train_loader = DataLoader(forget_trainset, batch_size=BATCH_SIZE, shuffle=True)
retain_train_loader = DataLoader(retain_trainset, batch_size=BATCH_SIZE, shuffle=True)

# Split into forget / retain sets (test)
forget_test_idx = [i for i, (_, y) in enumerate(testset) if y == FORGET_CLASS]
retain_test_idx = [i for i, (_, y) in enumerate(testset) if y != FORGET_CLASS]

forget_testset = Subset(testset, forget_test_idx)
retain_testset = Subset(testset, retain_test_idx)

forget_test_loader = DataLoader(forget_testset, batch_size=BATCH_SIZE, shuffle=False)
retain_test_loader = DataLoader(retain_testset, batch_size=BATCH_SIZE, shuffle=False)

full_test_loader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False)


# ──────────────────────────────────────────────
# Evaluation Helpers
# ──────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, device=DEVICE):
    """Return accuracy on the given loader."""
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


@torch.no_grad()
def evaluate_quantized(model, loader):
    """Evaluate a quantized model (CPU only)."""
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        outputs = model(images)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def compute_weight_diff(model_a, model_b):
    """Compute mean absolute weight difference between two models."""
    diffs = []
    for (n1, p1), (n2, p2) in zip(model_a.named_parameters(), model_b.named_parameters()):
        diffs.append((p1.cpu() - p2.cpu()).abs().mean().item())
    return np.mean(diffs)


# ──────────────────────────────────────────────
# Step 1: Train the Base Model
# ──────────────────────────────────────────────
def train_base_model():
    print("=" * 60)
    print("Step 1: Training Base ResNet-18 on CIFAR-10")
    print("=" * 60)

    model = torchvision.models.resnet18(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=TRAIN_LR,
                          momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TRAIN_EPOCHS)

    train_loader = DataLoader(trainset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=4)

    for epoch in range(1, TRAIN_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        if epoch % 5 == 0 or epoch == 1:
            ret_acc = evaluate(model, retain_test_loader)
            fgt_acc = evaluate(model, forget_test_loader)
            print(f"  Epoch {epoch:3d} | Loss: {running_loss/len(train_loader):.4f} | "
                  f"Retain Acc: {ret_acc:.2f}% | Forget Acc: {fgt_acc:.2f}%")

    # Final evaluation
    retain_acc = evaluate(model, retain_test_loader)
    forget_acc = evaluate(model, forget_test_loader)
    overall_acc = evaluate(model, full_test_loader)
    print(f"\nBase Model — Overall: {overall_acc:.2f}% | "
          f"Retain: {retain_acc:.2f}% | Forget: {forget_acc:.2f}%")

    torch.save(model.state_dict(), BASE_MODEL_PATH)
    return model, retain_acc, forget_acc


def get_or_train_base_model(force_retrain=FORCE_RETRAIN_BASE):
    """Load a saved base model when available; otherwise train and save one."""
    if os.path.exists(BASE_MODEL_PATH) and not force_retrain:
        print("=" * 60)
        print("Step 1: Loading saved Base ResNet-18 checkpoint")
        print("=" * 60)
        print(f"Checkpoint: {BASE_MODEL_PATH}")
        model = torchvision.models.resnet18(num_classes=NUM_CLASSES).to(DEVICE)
        state_dict = torch.load(BASE_MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)

        retain_acc = evaluate(model, retain_test_loader)
        forget_acc = evaluate(model, forget_test_loader)
        overall_acc = evaluate(model, full_test_loader)
        print(f"\nLoaded Base Model — Overall: {overall_acc:.2f}% | "
              f"Retain: {retain_acc:.2f}% | Forget: {forget_acc:.2f}%")
        return model, retain_acc, forget_acc

    return train_base_model()


# ──────────────────────────────────────────────
# Step 2: Unlearning
# ──────────────────────────────────────────────
def unlearn_unconstrained_ga(base_model):
    """Unconstrained Gradient Ascent on D_forget."""
    print("\n" + "=" * 60)
    print("Step 2a: Unconstrained Gradient Ascent")
    print("=" * 60)

    model = copy.deepcopy(base_model).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    # No momentum — keep weight perturbations minimal so quantization can reverse them
    optimizer = optim.SGD(model.parameters(), lr=UNLEARN_LR)

    history = {"step": [], "retain_acc": [], "forget_acc": []}
    step = 0
    forget_iter = iter(forget_train_loader)

    while step < UNLEARN_MAX_STEPS:
        model.train()
        try:
            images, labels = next(forget_iter)
        except StopIteration:
            forget_iter = iter(forget_train_loader)
            images, labels = next(forget_iter)

        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        # Gradient ASCENT: negate the loss
        (-loss).backward()
        optimizer.step()
        step += 1

        if step % 5 == 0 or step == 1:
            ret_acc = evaluate(model, retain_test_loader)
            fgt_acc = evaluate(model, forget_test_loader)
            history["step"].append(step)
            history["retain_acc"].append(ret_acc)
            history["forget_acc"].append(fgt_acc)
            print(f"  Step {step:4d} | Retain Acc: {ret_acc:.2f}% | Forget Acc: {fgt_acc:.2f}%")
            if fgt_acc < FORGET_TARGET:
                print(f"  → Forget acc below {FORGET_TARGET}%, stopping early.")
                break

    retain_acc = evaluate(model, retain_test_loader)
    forget_acc = evaluate(model, forget_test_loader)
    print(f"\nUnconstrained GA — Retain: {retain_acc:.2f}% | Forget: {forget_acc:.2f}%")
    diff = compute_weight_diff(base_model, model)
    print(f"  Mean |weight diff| from base: {diff:.6f}")

    return model, history, retain_acc, forget_acc


def unlearn_ga_gdr(base_model, lambda_retain=1.0):
    """Gradient Ascent on D_forget + utility-preserving loss on D_retain.

    Joint objective:
        L_total = -L_forget + lambda_retain * L_retain

    Minimizing L_total with SGD is equivalent to:
        - gradient ascent on forget loss
        - gradient descent on retain loss
    """
    print("\n" + "=" * 60)
    print("Step 2b: Gradient Ascent with Utility Constraint (GA+GDR)")
    print("=" * 60)
    print(f"Using joint objective: L_total = -L_forget + {lambda_retain} * L_retain")

    model = copy.deepcopy(base_model).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=UNLEARN_LR)

    history = {
        "step": [],
        "retain_acc": [],
        "forget_acc": [],
        "forget_loss": [],
        "retain_loss": [],
        "total_loss": [],
    }

    step = 0
    forget_iter = iter(forget_train_loader)
    retain_iter = iter(retain_train_loader)

    while step < UNLEARN_MAX_STEPS:
        model.train()

        # Get forget batch
        try:
            f_images, f_labels = next(forget_iter)
        except StopIteration:
            forget_iter = iter(forget_train_loader)
            f_images, f_labels = next(forget_iter)

        # Get retain batch
        try:
            r_images, r_labels = next(retain_iter)
        except StopIteration:
            retain_iter = iter(retain_train_loader)
            r_images, r_labels = next(retain_iter)

        f_images, f_labels = f_images.to(DEVICE), f_labels.to(DEVICE)
        r_images, r_labels = r_images.to(DEVICE), r_labels.to(DEVICE)

        optimizer.zero_grad()

        forget_logits = model(f_images)
        retain_logits = model(r_images)

        forget_loss = criterion(forget_logits, f_labels)
        retain_loss = criterion(retain_logits, r_labels)

        total_loss = -forget_loss + lambda_retain * retain_loss

        total_loss.backward()
        optimizer.step()

        step += 1

        if step % 5 == 0 or step == 1:
            ret_acc = evaluate(model, retain_test_loader)
            fgt_acc = evaluate(model, forget_test_loader)

            history["step"].append(step)
            history["retain_acc"].append(ret_acc)
            history["forget_acc"].append(fgt_acc)
            history["forget_loss"].append(forget_loss.item())
            history["retain_loss"].append(retain_loss.item())
            history["total_loss"].append(total_loss.item())

            print(
                f"  Step {step:4d} | "
                f"Retain Acc: {ret_acc:.2f}% | "
                f"Forget Acc: {fgt_acc:.2f}% | "
                f"Forget Loss: {forget_loss.item():.4f} | "
                f"Retain Loss: {retain_loss.item():.4f} | "
                f"Total: {total_loss.item():.4f}"
            )

            if fgt_acc < FORGET_TARGET:
                print(f"  → Forget acc below {FORGET_TARGET}%, stopping early.")
                break

    retain_acc = evaluate(model, retain_test_loader)
    forget_acc = evaluate(model, forget_test_loader)
    print(f"\nGA+GDR — Retain: {retain_acc:.2f}% | Forget: {forget_acc:.2f}%")

    diff = compute_weight_diff(base_model, model)
    print(f"  Mean |weight diff| from base: {diff:.6f}")

    return model, history, retain_acc, forget_acc


# ──────────────────────────────────────────────
# Step 3: Quantization Attack
# ──────────────────────────────────────────────
def quantize_model(model, n_bits=QUANT_BITS):
    """Apply simulated per-channel PTQ (RTN) to learnable weight tensors.

    Uses symmetric absolute-maximum scaling:
        scale = max(|w|) / qmax, where qmax = 2^(N-1)-1

    We quantize only multi-dimensional weight tensors (e.g., Conv/Linear
    weights). 1D tensors (biases and BN affine params) are kept in FP32 to
    avoid excessive utility collapse unrelated to the intended attack effect.
    """
    model_q = copy.deepcopy(model).cpu()
    model_q.eval()
    qmin, qmax = -(1 << (n_bits - 1)), (1 << (n_bits - 1)) - 1
    with torch.no_grad():
        for name, param in model_q.named_parameters():
            if param.dim() >= 2:
                # Per-channel symmetric quantization along output channel (dim 0)
                shape = [1] * param.dim()
                shape[0] = param.size(0)
                abs_max = param.abs().flatten(1).max(dim=1).values.clamp(min=1e-8)
                abs_max = abs_max.view(shape)
                scale = abs_max / qmax
                param.copy_(torch.clamp(torch.round(param / scale), qmin, qmax) * scale)
    return model_q


# ──────────────────────────────────────────────
# Step 4: Visualizations
# ──────────────────────────────────────────────
def plot_unlearning_trajectory(hist_ga, hist_gagdr):
    """Plot 1: Unlearning trajectory — accuracy vs steps."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Unconstrained GA
    ax = axes[0]
    ax.plot(hist_ga["step"], hist_ga["retain_acc"], "b-o", label="Retain Acc", markersize=3)
    ax.plot(hist_ga["step"], hist_ga["forget_acc"], "r-s", label="Forget Acc", markersize=3)
    ax.set_xlabel("Unlearning Steps")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Unconstrained Gradient Ascent")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # GA+GDR
    ax = axes[1]
    ax.plot(hist_gagdr["step"], hist_gagdr["retain_acc"], "b-o", label="Retain Acc", markersize=3)
    ax.plot(hist_gagdr["step"], hist_gagdr["forget_acc"], "r-s", label="Forget Acc", markersize=3)
    ax.set_xlabel("Unlearning Steps")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("GA + GDR (Utility Constrained)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "1_unlearning_trajectory.png"), dpi=150)
    plt.close()
    print("Saved: 1_unlearning_trajectory.png")


def plot_comparative_bar(metrics):
    """Plot 2: Comparative bar chart of forget accuracy across model states."""
    labels = list(metrics.keys())
    forget_accs = [metrics[k]["forget"] for k in labels]

    x = np.arange(len(labels))
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336", "#9C27B0", "#00BCD4"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(x, forget_accs, color=colors[:len(labels)], width=0.5, edgecolor="black")

    for bar, val in zip(bars, forget_accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Forget Accuracy (%)")
    ax.set_title("Forget Accuracy Across Model States")
    ax.axhline(y=10, color="gray", linestyle="--", alpha=0.5, label="Random guess (10%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "2_comparative_bar.png"), dpi=150)
    plt.close()
    print("Saved: 2_comparative_bar.png")


def plot_pareto(metrics):
    """Plot 3: Utility-Privacy Pareto plot."""
    fig, ax = plt.subplots(figsize=(8, 6))

    markers = ["o", "s", "^", "D", "v", "P"]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336", "#9C27B0", "#00BCD4"]

    for i, (name, m) in enumerate(metrics.items()):
        ax.scatter(m["forget"], m["retain"], s=120,
                   marker=markers[i % len(markers)],
                   color=colors[i % len(colors)],
                   edgecolors="black", linewidths=0.8,
                   label=name, zorder=5)

    ax.set_xlabel("Forget Accuracy (%) — Privacy Risk →")
    ax.set_ylabel("Retain Accuracy (%) — Utility →")
    ax.set_title("Utility-Privacy Pareto Plot")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.axvline(x=10, color="gray", linestyle="--", alpha=0.4, label="Random guess")

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "3_pareto_plot.png"), dpi=150)
    plt.close()
    print("Saved: 3_pareto_plot.png")


# ──────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────
def main():
    print(f"Device: {DEVICE}")
    print(f"Forget class: {FORGET_CLASS} (CIFAR-10 'cat')")
    print(f"Forget train samples: {len(forget_trainset)}, Retain train samples: {len(retain_trainset)}")
    print(f"Forget test samples: {len(forget_testset)}, Retain test samples: {len(retain_testset)}")

    # Step 1: Load or train base model
    base_model, base_retain_acc, base_forget_acc = get_or_train_base_model()

    # Step 2: Unlearning
    ga_model, ga_hist, ga_retain, ga_forget = unlearn_unconstrained_ga(base_model)
    gagdr_model, gagdr_hist, gagdr_retain, gagdr_forget = unlearn_ga_gdr(base_model, GDR_LAMBDA)

    # Step 3: Quantization attack
    print("\n" + "=" * 60)
    print(f"Step 3: Quantization Attack ({QUANT_BITS}-bit per-channel PTQ)")
    print("=" * 60)

    ga_quant = quantize_model(ga_model)
    gagdr_quant = quantize_model(gagdr_model)

    # Also quantize the base model for reference
    base_quant = quantize_model(base_model)

    # Step 4: Evaluation
    print("\n" + "=" * 60)
    print("Step 4: Evaluation of Quantized Models")
    print("=" * 60)

    # Quantized models are regular nn.Modules on CPU — evaluate on CPU
    cpu = torch.device("cpu")
    ga_q_retain = evaluate(ga_quant, DataLoader(retain_testset, batch_size=BATCH_SIZE), device=cpu)
    ga_q_forget = evaluate(ga_quant, DataLoader(forget_testset, batch_size=BATCH_SIZE), device=cpu)
    print(f"Unconstrained GA (Quantized) — Retain: {ga_q_retain:.2f}% | Forget: {ga_q_forget:.2f}%")

    gagdr_q_retain = evaluate(gagdr_quant, DataLoader(retain_testset, batch_size=BATCH_SIZE), device=cpu)
    gagdr_q_forget = evaluate(gagdr_quant, DataLoader(forget_testset, batch_size=BATCH_SIZE), device=cpu)
    print(f"GA+GDR (Quantized) — Retain: {gagdr_q_retain:.2f}% | Forget: {gagdr_q_forget:.2f}%")

    base_q_retain = evaluate(base_quant, DataLoader(retain_testset, batch_size=BATCH_SIZE), device=cpu)
    base_q_forget = evaluate(base_quant, DataLoader(forget_testset, batch_size=BATCH_SIZE), device=cpu)
    print(f"Base (Quantized) — Retain: {base_q_retain:.2f}% | Forget: {base_q_forget:.2f}%")

    # Collect all metrics
    metrics = {
        "Base Model": {"retain": base_retain_acc, "forget": base_forget_acc},
        "Base + Quantized": {"retain": base_q_retain, "forget": base_q_forget},
        "Unlearned (GA)": {"retain": ga_retain, "forget": ga_forget},
        "Unlearned (GA+GDR)": {"retain": gagdr_retain, "forget": gagdr_forget},
        "GA + Quantized": {"retain": ga_q_retain, "forget": ga_q_forget},
        "GA+GDR + Quantized": {"retain": gagdr_q_retain, "forget": gagdr_q_forget},
    }

    # Print summary table
    print("\n" + "=" * 60)
    print("Summary of Results")
    print("=" * 60)
    print(f"{'Model State':<25} {'Retain Acc (%)':<16} {'Forget Acc (%)':<16}")
    print("-" * 57)
    for name, m in metrics.items():
        print(f"{name:<25} {m['retain']:>12.2f}     {m['forget']:>12.2f}")

    # Visualizations
    print("\nGenerating visualizations...")
    plot_unlearning_trajectory(ga_hist, gagdr_hist)
    plot_comparative_bar(metrics)
    plot_pareto(metrics)

    print("\nDone! All outputs saved to:", SAVE_DIR)


if __name__ == "__main__":
    main()
