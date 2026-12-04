import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--camera", type=int, default=0)
parser.add_argument("--threshold", type=float, default=0.60)
args = parser.parse_args()

if not 0 <= args.threshold <= 1:
    parser.error("El umbral debe estar entre 0 y 1.")

# Cargar modelo y categorias
session = ort.InferenceSession(
    str(ROOT / "models/resnet18_final.onnx"),
    providers=["CPUExecutionProvider"]
)

with open(ROOT / "models/class_mapping.json") as f:
    mapping = json.load(f)

classes = {v: k for k, v in mapping.items()}
input_name = session.get_inputs()[0].name

MEAN = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)
STD = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)


def preprocess(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)

    w, h = image.size

    if w < h:
        size = (256, int(h * 256 / w))
    else:
        size = (int(w * 256 / h), 256)

    image = image.resize(size, Image.Resampling.BILINEAR)

    w, h = image.size
    x = round((w - 224) / 2)
    y = round((h - 224) / 2)

    image = image.crop((x, y, x + 224, y + 224))

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD

    return np.ascontiguousarray(
        array.transpose(2, 0, 1)[None, ...]
    )


def predict(frame):
    tensor = preprocess(frame)

    logits = session.run(
        None, {input_name: tensor}
    )[0][0]

    probabilities = np.exp(logits - np.max(logits))
    probabilities /= probabilities.sum()

    index = int(np.argmax(probabilities))

    return classes[index], float(probabilities[index])


def main():
    camera = cv2.VideoCapture(args.camera)

    if not camera.isOpened():
        camera.release()
        print("No se pudo abrir la camara.")
        return

    threshold = args.threshold
    failures = 0

    print("IndoorSense AI iniciado")
    print("Q: salir | +: subir umbral | -: bajar umbral")

    try:
        while True:
            start = time.perf_counter()

            ok, frame = camera.read()

            if not ok or frame is None or frame.size == 0:
                failures += 1

                if failures >= 10:
                    print("Error de captura.")
                    break

                time.sleep(0.05)
                continue

            failures = 0

            inference_start = time.perf_counter()

            try:
                label, confidence = predict(frame)
            except Exception as error:
                print("Error de inferencia:", error)
                break

            latency = (
                time.perf_counter() - inference_start
            ) * 1000

            if confidence >= threshold:
                result = label.replace("_", " ")
                color = (0, 255, 0)
            else:
                result = "Escena incierta"
                color = (0, 165, 255)

            cv2.rectangle(
                frame, (0, 0),
                (frame.shape[1], 150),
                (25, 25, 25), -1
            )

            fps = 1 / max(
                time.perf_counter() - start, 1e-6
            )

            lines = [
                "IndoorSense AI",
                f"Escena: {result}",
                f"Confianza: {confidence:.1%}",
                f"FPS: {fps:.1f} | Latencia: {latency:.1f} ms",
                f"Umbral: {threshold:.0%} | Q: salir"
            ]

            for i, line in enumerate(lines):
                cv2.putText(
                    frame, line,
                    (12, 25 + i * 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color if i == 1 else (255, 255, 255),
                    2
                )

            cv2.imshow("IndoorSense AI", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key in (ord("+"), ord("=")):
                threshold = min(1.0, threshold + 0.05)
            elif key == ord("-"):
                threshold = max(0.0, threshold - 0.05)

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
