import argparse
from pathlib import Path

import torch

from data import Molecules, loader
from model import MolOODNet


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Predict one molecular endpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = MolOODNet(**checkpoint["config"]).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    dataset = Molecules(args.input, labeled=False)
    predictions = []
    for graph, _ in loader(dataset, args.batch_size):
        values, _ = model(graph.to(args.device))
        values = values.softmax(-1)[:, 1] if checkpoint["config"]["task"] == "classification" else values[:, 0]
        predictions.extend(values.cpu().tolist())
    dataset.frame["prediction"] = predictions
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    dataset.frame.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
