"""Classification metrics over a DataLoader, and a printable report.

Used for validation while training the scratch CNN and ConvNeXt, and for
the `evaluate` command of every model.
"""

import contextlib

import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(net, loader, device, tta=False, amp=False, num_classes=200):
    """Loss, top-1, top-5 and per-class counts over a loader.

    With `tta`, logits are averaged with those of the flipped image.
    With `amp` on CUDA, runs in fp16 with channels_last inputs (ConvNeXt).
    """
    amp = amp and device.type == "cuda"
    net.eval()
    loss_sum = 0.0
    top5_correct = 0
    class_correct = torch.zeros(num_classes, dtype=torch.float64)
    class_total = torch.zeros(num_classes, dtype=torch.float64)

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        if amp:
            x = x.contiguous(memory_format=torch.channels_last)
        y = batch["label"].to(device, non_blocking=True).long()

        context = torch.autocast("cuda", dtype=torch.float16) if amp else contextlib.nullcontext()
        with context:
            logits = net(x)
            if tta:
                logits = (logits + net(torch.flip(x, dims=[3]))) / 2
        logits = logits.float()

        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        top5_preds = logits.topk(5, dim=1).indices
        top5_correct += top5_preds.eq(y.unsqueeze(1)).any(dim=1).sum().item()

        y_cpu = y.cpu()
        correct_cpu = logits.argmax(dim=1).eq(y).cpu()
        class_total += torch.bincount(
            y_cpu, minlength=num_classes
        ).to(torch.float64)
        class_correct += torch.bincount(
            y_cpu[correct_cpu], minlength=num_classes
        ).to(torch.float64)

    total = class_total.sum().item()
    if total == 0:
        raise ValueError("The evaluation dataset is empty.")

    seen = class_total > 0
    return {
        "loss": loss_sum / total,
        "top1": class_correct.sum().item() / total,
        "top5": top5_correct / total,
        "mean_class_acc": (class_correct[seen] / class_total[seen]).mean().item(),
        "total": int(total),
        "class_correct": class_correct,
        "class_total": class_total,
    }


def format_report(results, class_names, title="TEST RESULTS", hardest=10):
    """The headline metrics plus the `hardest` classes with the lowest accuracy."""
    class_correct = results["class_correct"]
    class_total = results["class_total"]

    seen_idx = torch.nonzero(class_total > 0, as_tuple=True)[0]
    per_class_acc = class_correct[seen_idx] / class_total[seen_idx]

    lines = [
        f"\n========== {title} ==========",
        f"Examples:          {results['total']}",
        f"Loss:              {results['loss']:.4f}",
        f"Top-1 Accuracy:    {results['top1']:.2%}",
        f"Top-5 Accuracy:    {results['top5']:.2%}",
        f"Mean Class Acc:    {results['mean_class_acc']:.2%}",
        f"Classes evaluated: {len(seen_idx)}",
        f"\n========== {hardest} HARDEST CLASSES ==========",
    ]
    for i in torch.argsort(per_class_acc)[:hardest]:
        c = seen_idx[i].item()
        lines.append(
            f"Class {c:3d} ({class_names[c]}): {per_class_acc[i].item():.2%} "
            f"({int(class_correct[c])}/{int(class_total[c])})"
        )
    return "\n".join(lines)
