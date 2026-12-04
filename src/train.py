
import torch
import pandas as pd
import torch.nn as nn
import torch.optim as optim

from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from datasets import load_dataset

from src.utils import (
    PROJECT_DIR, NUM_CLASSES, set_seed, get_device
)

from torch.utils.data import Dataset, DataLoader

class IndoorScenesDataset(Dataset):

    def __init__(self, data, metadata, transform=None):
        self.data = data
        self.metadata = metadata
        self.transform = transform

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):

        # Recuperar el índice original y la etiqueta
        image_id = int(self.metadata.iloc[idx]["image_id"])
        label = int(self.metadata.iloc[idx]["label"])

        # Recuperar la imagen en formato RGB
        image = self.data[image_id]["image"].convert("RGB")

        # Aplicar las transformaciones correspondientes
        if self.transform:
            image = self.transform(image)

        return image, label

# Hiperparámetros de entrenamiento
EPOCHS_HEAD = 5
EPOCHS_FINE = 10

LR_HEAD = 0.001
LR_FINE = 0.0001

WEIGHT_DECAY = 0.0001
PATIENCE = 3



from tqdm.auto import tqdm

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    # Mantener congeladas las estadísticas de BatchNorm
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            if not any(p.requires_grad for p in module.parameters()):
                module.eval()

    running_loss = 0
    all_labels = []
    all_preds = []

    for images, labels in tqdm(loader, desc="Entrenamiento"):

        images = images.to(device)
        labels = labels.to(device)

        # Reiniciar los gradientes
        optimizer.zero_grad()

        # Generar predicciones y calcular el error
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Calcular gradientes y actualizar parámetros
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        # Almacenar las predicciones
        preds = outputs.argmax(dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

    return {
        "loss": running_loss / len(loader.dataset),
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(
            all_labels, all_preds,
            average="macro",
            zero_division=0
        )
    }

def validate_one_epoch(model, loader, criterion):

    model.eval()

    running_loss = 0
    all_labels = []
    all_preds = []

    # Desactivar el cálculo de gradientes
    with torch.no_grad():

        for images, labels in tqdm(loader, desc="Validación"):

            images = images.to(device)
            labels = labels.to(device)

            # Generar predicciones
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            preds = outputs.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    return {
        "loss": running_loss / len(loader.dataset),
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(
            all_labels, all_preds,
            average="macro",
            zero_division=0
        )
    }

import time
import copy

def fit_model(model, model_name, epochs, lr, patience=3):

    # Optimizar únicamente los parámetros entrenables
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=WEIGHT_DECAY
    )

    history = []
    best_f1 = -1
    best_weights = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    start_time = time.time()

    for epoch in range(epochs):

        print(f"\n{model_name} | Época {epoch + 1}/{epochs}")

        # Entrenamiento y validación
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_metrics = validate_one_epoch(
            model, val_loader, criterion
        )

        # Registrar las métricas
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_f1": train_metrics["f1_macro"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1_macro"]
        })

        print(f"Train Loss: {train_metrics['loss']:.4f}")
        print(f"Train Accuracy: {train_metrics['accuracy']:.4f}")
        print(f"Train F1: {train_metrics['f1_macro']:.4f}")

        print(f"Val Loss: {val_metrics['loss']:.4f}")
        print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Val F1: {val_metrics['f1_macro']:.4f}")

        # Guardar el mejor modelo
        if val_metrics["f1_macro"] > best_f1:

            best_f1 = val_metrics["f1_macro"]
            best_weights = copy.deepcopy(model.state_dict())

            torch.save(
                best_weights,
                PROJECT_DIR / f"runs/models/{model_name}_best.pt"
            )

            epochs_without_improvement = 0
            print("Mejor modelo guardado.")

        else:
            epochs_without_improvement += 1

        # Detener si el rendimiento deja de mejorar
        if epochs_without_improvement >= patience:
            print("Early Stopping activado.")
            break

    # Recuperar los mejores parámetros
    model.load_state_dict(best_weights)

    elapsed_time = time.time() - start_time

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        PROJECT_DIR / f"runs/metrics/{model_name}_history.csv",
        index=False
    )

    print(f"\nMejor F1 Macro: {best_f1:.4f}")
    print(f"Tiempo de entrenamiento: {elapsed_time / 60:.2f} minutos")

    return model, history_df, elapsed_time

def main():
    global device, train_loader, val_loader, criterion

    set_seed()
    device = get_device()

    data = load_dataset(
        "FatimaSaadNaik/indoor-scenes-dataset",
        split="train"
    )

    train_df = pd.read_csv(PROJECT_DIR / "data/train.csv")
    val_df = pd.read_csv(PROJECT_DIR / "data/validation.csv")
    test_df = pd.read_csv(PROJECT_DIR / "data/test.csv")

    class_weights_tensor = torch.load(
        PROJECT_DIR / "models/class_weights.pt",
        map_location="cpu",
        weights_only=True
    )


    from torchvision import transforms

    IMG_SIZE = 224

    # Estadísticas de normalización de ImageNet
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    # Transformaciones para entrenamiento
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            IMG_SIZE, scale=(0.85, 1.0)
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    # Transformaciones para validación y prueba
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    #Creación de los tres conjuntos
    train_dataset = IndoorScenesDataset(
        data, train_df, train_transform
    )

    val_dataset = IndoorScenesDataset(
        data, val_df, eval_transform
    )

    test_dataset = IndoorScenesDataset(
        data, test_df, eval_transform
    )

    print("Entrenamiento:", len(train_dataset))
    print("Validación:", len(val_dataset))
    print("Prueba:", len(test_dataset))

    BATCH_SIZE = 32
    NUM_WORKERS = 0

    # Entrenamiento
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    # Validación
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # Prueba
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    print("Lotes de entrenamiento:", len(train_loader))
    print("Lotes de validación:", len(val_loader))
    print("Lotes de prueba:", len(test_loader))

    # Cargar el modelo con pesos preentrenados
    resnet = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Congelar los parámetros preentrenados
    for param in resnet.parameters():
        param.requires_grad = False

    # Adaptar la capa de clasificación
    in_features = resnet.fc.in_features

    resnet.fc = nn.Linear(
        in_features, NUM_CLASSES
    )

    # Trasladar el modelo a la GPU
    resnet = resnet.to(device)

    print(resnet.fc)

    # Incorporar los pesos de clase a la función de pérdida
    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor.to(device)
    )

    print(criterion)


    (PROJECT_DIR / "runs/models").mkdir(parents=True, exist_ok=True)
    (PROJECT_DIR / "runs/metrics").mkdir(parents=True, exist_ok=True)


    # Entrenar únicamente la capa de clasificación
    resnet, history_resnet_head, time_resnet_head = fit_model(
        model=resnet,
        model_name="resnet_head",
        epochs=EPOCHS_HEAD,
        lr=LR_HEAD,
        patience=PATIENCE
    )


    for param in resnet.layer4.parameters():
        param.requires_grad = True

    for param in resnet.fc.parameters():
        param.requires_grad = True


    resnet, history_resnet_fine, time_resnet_fine = fit_model(
        model=resnet,
        model_name="resnet_fine",
        epochs=EPOCHS_FINE,
        lr=LR_FINE,
        patience=PATIENCE
    )


    torch.save(
        resnet.state_dict(),
        PROJECT_DIR / "runs/models/resnet18_final.pth"
    )

    print("Entrenamiento terminado.")

if __name__ == "__main__":
    main()
