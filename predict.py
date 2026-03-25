"""
predict.py — run your trained model on a new face photo.

Usage:
    python predict.py --image path/to/face.jpg --checkpoint best_model.pth
"""

import argparse
import torch
from PIL import Image
from torchvision import transforms

from model import build_model


# Same normalisation as validation (no augmentation at inference)
INFER_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_model(checkpoint_path, device):
    model = build_model()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    print(f"[predict] Loaded checkpoint from epoch {checkpoint['epoch']} "
          f"(val MAE = {checkpoint['val_mae']:.3f})")
    return model


def predict(image_path, model, device):
    img = Image.open(image_path).convert("RGB")
    tensor = INFER_TRANSFORMS(img).unsqueeze(0).to(device)  # add batch dim

    with torch.no_grad():
        norm_score = model(tensor).item()

    # Convert from [0,1] → [1,5]
    score = norm_score * 4.0 + 1.0
    return score


def score_to_label(score):
    """Map a 1–5 score to a human-readable tier."""
    if score >= 4.8: return "Exceptional"
    if score >= 4.2: return "Very attractive"
    if score >= 3.5: return "Attractive"
    if score >= 2.8: return "Average"
    if score >= 2.0: return "Below average"
    return "Low"


def main(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )

    model = load_model(args.checkpoint, device)
    score = predict(args.image, model, device)
    label = score_to_label(score)

    print(f"\n  Image   : {args.image}")
    print(f"  Score   : {score:.2f} / 5.00")
    print(f"  Rating  : {score / 5 * 10:.1f} / 10")
    print(f"  Tier    : {label}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict attractiveness score")
    parser.add_argument("--image",      required=True, help="Path to a face image")
    parser.add_argument("--checkpoint", default="best_model.pth",
                        help="Path to trained model checkpoint")
    args = parser.parse_args()
    main(args)
