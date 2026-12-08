"""
L-infinity PGD attack used for the PGD columns of the paper's tables.

Attacks operate in pixel space [0, 1]. Models that expect normalized inputs
must be wrapped with ``lpc.evaluation.NormalizedModel`` (or any module that
folds the normalization in and returns logits).

Paper configuration: DLR-type loss, cosine step-size schedule, step size
alpha = eps / 4, 5 random restarts, 100 iterations on CIFAR and 50 on ImageNet.
The defaults of ``pgd_linf_batch`` are the CIFAR configuration.
"""

from typing import Optional, Tuple
import math

import torch


def _linf_project(x_adv: torch.Tensor, x: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.clamp(torch.max(torch.min(x_adv, x + eps), x - eps), 0.0, 1.0)


def _ce_loss(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    logits = model(x)
    if isinstance(logits, dict) and "x_output" in logits:
        logits = logits["x_output"]
    loss = torch.nn.functional.cross_entropy(logits, y, reduction='none')
    return logits, loss


def _dlr_loss_from_logits(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Untargeted DLR-type margin loss, a variant of Croce & Hein (2020), Eq. 6.

    loss = - (z_y - max_{i != y} z_i) / max(max_k z_k - min_k z_k, eps)

    Croce & Hein normalize by z_pi1 - z_pi3 (largest minus third-largest logit);
    this implementation, used for the paper's PGD results, normalizes by the full
    logit range. Both are invariant to a shift and a positive rescaling of the logits.
    """
    eps = 1e-12
    b = logits.shape[0]
    idx = torch.arange(b, device=logits.device)
    zy = logits[idx, y]
    max_all, _ = logits.max(dim=1)
    min_all, _ = logits.min(dim=1)
    # max over classes excluding y
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[idx, y] = True
    logits_wo_y = logits.masked_fill(mask, float('-inf'))
    max_wo_y, _ = logits_wo_y.max(dim=1)
    num = zy - max_wo_y
    den = (max_all - min_all).clamp_min(eps)
    return -(num / den)


def _pgd_linf_single_batch(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float,
    steps: int,
    alpha: float,
    restarts: int,
    device: torch.device,
    loss: str,
    schedule: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Linf PGD on a single batch (no mini-batching).

    Of the restarts, the adversarial example with the largest cross-entropy
    loss is kept, and robustness is evaluated on it.
    """
    model.eval()
    x = images.to(device)
    y = labels.to(device)

    best_x = None
    best_loss = None
    for _ in range(max(1, int(restarts))):
        x_adv = x + torch.empty_like(x).uniform_(-eps, eps)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
        for t in range(int(steps)):
            x_adv.requires_grad_(True)
            logits = model(x_adv)
            if isinstance(logits, dict) and "x_output" in logits:
                logits = logits["x_output"]
            if loss == "dlr":
                lf = _dlr_loss_from_logits(logits, y).mean()
            else:
                lf = torch.nn.functional.cross_entropy(logits, y)
            grad = torch.autograd.grad(lf, x_adv, retain_graph=False, create_graph=False)[0]
            # Step schedule
            if schedule == "cosine":
                factor = 0.5 * (1.0 + math.cos((t + 1) / float(steps) * math.pi))
            else:
                factor = 1.0
            step = float(alpha) * factor
            with torch.no_grad():
                x_adv = x_adv + step * torch.sign(grad)
                x_adv = _linf_project(x_adv, x, float(eps))
        with torch.no_grad():
            _, losses = _ce_loss(model, x_adv, y)
            if best_loss is None:
                best_loss = losses
                best_x = x_adv.clone()
            else:
                mask = losses > best_loss
                best_loss = torch.where(mask, losses, best_loss)
                best_x = torch.where(mask.view(-1, 1, 1, 1), x_adv, best_x)

    with torch.no_grad():
        logits_adv, _ = _ce_loss(model, best_x, y)
        preds_adv = logits_adv.argmax(dim=1)
        robust_flags = preds_adv.eq(y)
    return best_x.detach(), robust_flags.detach()


def pgd_linf_batch(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float,
    steps: int = 100,
    alpha: Optional[float] = None,
    restarts: int = 5,
    device: Optional[torch.device] = None,
    loss: str = "dlr",
    schedule: str = "cosine",
    mini_batch_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Linf PGD on a batch; returns (adv_images, robust_flags).

    Args:
        alpha: Step size; defaults to eps / 4.
        loss: "dlr" or "ce".
        schedule: "cosine" or "constant" step-size schedule.
        mini_batch_size: If set and the batch is larger, attack in chunks to save memory.
    """
    if device is None:
        device = images.device
    if alpha is None:
        alpha = eps / 4.0

    if mini_batch_size is None or len(images) <= mini_batch_size:
        return _pgd_linf_single_batch(
            model, images, labels, eps, steps, alpha, restarts, device, loss, schedule
        )

    all_adv_images = []
    all_flags = []
    for i in range(0, len(images), mini_batch_size):
        end_idx = min(i + mini_batch_size, len(images))
        batch_adv, batch_flags = _pgd_linf_single_batch(
            model,
            images[i:end_idx],
            labels[i:end_idx],
            eps,
            steps,
            alpha,
            restarts,
            device,
            loss,
            schedule,
        )
        all_adv_images.append(batch_adv)
        all_flags.append(batch_flags)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return torch.cat(all_adv_images), torch.cat(all_flags)
