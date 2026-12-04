import random
from pathlib import Path

import numpy as np
import torch

# Directorio principal del proyecto
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Configuracion
SEED = 42
NUM_CLASSES = 67
IMG_SIZE = 224
BATCH_SIZE = 32

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
