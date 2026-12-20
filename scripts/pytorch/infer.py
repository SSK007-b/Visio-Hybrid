import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image

from src.pytorch.dataset import get_transforms
from src.pytorch.model import CNNTransformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--checkpoint", default="pytorch/checkpoints/best.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg, classes = ckpt["config"], ckpt["classes"]

    model = CNNTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tf = get_transforms(cfg["data"]["image_size"], train=False)
    x = tf(Image.open(args.image).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu()

    for c, p in zip(classes, probs):
        print(f"{c}: {p:.4f}")
    print("Prediction:", classes[int(probs.argmax())])


if __name__ == "__main__":
    main()