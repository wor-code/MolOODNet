import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import Molecules, loader
from model import MolOODNet, calibration_loss


def supervised_loss(predictions, labels, task):
    if task == "classification":
        return F.cross_entropy(predictions, labels.long())
    return F.mse_loss(predictions.squeeze(-1), labels)


def repeat(batches):
    while True:
        yield from batches


@torch.no_grad()
def validate(model, batches, device, task):
    model.eval()
    total = 0.0
    for graph, labels in batches:
        predictions, _ = model(graph.to(device))
        total += supervised_loss(predictions, labels.to(device), task).item() * len(labels)
    return total / len(batches.dataset)


def main():
    parser = argparse.ArgumentParser(description="Train MolOODNet on one molecular endpoint.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--task", choices=["regression", "classification"], default="regression")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-timesteps", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=10 ** -3.5)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--threshold", type=float, default=0.96)
    parser.add_argument("--angle-weight", type=float, default=0.05)
    parser.add_argument("--scale-weight", type=float, default=0.001)
    parser.add_argument("--calibration-weight", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="model.pt")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.hidden_size, args.num_layers, args.num_timesteps) < 1:
        parser.error("epochs, batch size and model dimensions must be positive")
    if not 0 < args.threshold < 1:
        parser.error("threshold must be between 0 and 1")
    if min(args.angle_weight, args.scale_weight, args.calibration_weight, args.warmup_epochs) < 0:
        parser.error("loss weights and warmup epochs must be nonnegative")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    source, target, valid = (Molecules(args.source), Molecules(args.target, labeled=False),
                             Molecules(args.valid))
    if args.task == "classification":
        for dataset in (source, valid):
            if not ((dataset.labels == 0) | (dataset.labels == 1)).all():
                parser.error("classification labels must be 0 or 1")
    adapt = args.calibration_weight > 0
    batch_size = min(args.batch_size, len(source), len(target)) if adapt else args.batch_size
    if adapt and batch_size < 2:
        parser.error("RCL requires at least two molecules per domain and batch")
    source_batches = loader(source, batch_size, shuffle=True, drop_last=adapt)
    target_batches = loader(target, batch_size, shuffle=True, drop_last=adapt)
    valid_batches = loader(valid, args.batch_size)
    config = {key: getattr(args, key) for key in (
        "task", "hidden_size", "num_layers", "num_timesteps", "dropout")}
    model = MolOODNet(**config).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_loss, best_state = float("inf"), None

    for epoch in range(args.epochs):
        model.train()
        source_iter, target_iter = repeat(source_batches), repeat(target_batches)
        steps = max(len(source_batches), len(target_batches)) if adapt else len(source_batches)
        for _ in range(steps):
            graph_s, labels = next(source_iter)
            optimizer.zero_grad()
            predictions, features_s = model(graph_s.to(args.device))
            loss = supervised_loss(predictions, labels.to(args.device), args.task)
            if epoch >= args.warmup_epochs and adapt:
                graph_t, _ = next(target_iter)
                _, features_t = model(graph_t.to(args.device))
                loss = loss + args.calibration_weight * calibration_loss(
                    features_s, features_t, args.threshold, args.angle_weight, args.scale_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss; check labels and learning rate")
            loss.backward()
            optimizer.step()
        valid_loss = validate(model, valid_batches, args.device, args.task)
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_state = copy.deepcopy({key: value.cpu() for key, value in model.state_dict().items()})

    if best_state is None:
        raise RuntimeError("No finite validation loss")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "config": config}, args.output)
    print(f"Saved {args.output}; validation loss: {best_loss:.6f}")


if __name__ == "__main__":
    main()
