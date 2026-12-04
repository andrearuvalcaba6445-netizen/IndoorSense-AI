import json

import torch
import pandas as pd

from datasets import load_dataset
from torchvision import models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.utils import (
    PROJECT_DIR, NUM_CLASSES, BATCH_SIZE,
    MEAN, STD, set_seed, get_device
)
from src.train import IndoorScenesDataset


def main():
    set_seed()
    device = get_device()

    data = load_dataset(
        "FatimaSaadNaik/indoor-scenes-dataset",
        split="train"
    )

    test_df = pd.read_csv(PROJECT_DIR / "data/test.csv")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    test_dataset = IndoorScenesDataset(
        data, test_df, transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(
        model.fc.in_features, NUM_CLASSES
    )

    model.load_state_dict(torch.load(
        PROJECT_DIR / "models/resnet18_final.pth",
        map_location=device,
        weights_only=True
    ))

    model.to(device)
    model.eval()

    predictions = []
    labels = []

    with torch.inference_mode():
        for images, targets in test_loader:
            outputs = model(images.to(device))
            predictions.extend(
                outputs.argmax(dim=1).cpu().tolist()
            )
            labels.extend(targets.tolist())

    results = {
        "accuracy": accuracy_score(labels, predictions),
        "precision_macro": precision_score(
            labels, predictions,
            average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            labels, predictions,
            average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            labels, predictions,
            average="macro", zero_division=0
        )
    }

    print(json.dumps(results, indent=4))

    output = PROJECT_DIR / "runs/metrics"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([results]).to_csv(
        output / "test_results.csv", index=False
    )


if __name__ == "__main__":
    main()
