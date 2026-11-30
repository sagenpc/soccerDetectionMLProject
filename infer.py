"""Run the fine-tuned soccer detector on an image, a folder of images, or a video.

Examples
  python infer.py --weights models/soccer_yolo11m_640.pt --source match.mp4
  python infer.py --weights models/soccer_yolo11m_640.pt --source frames/ --imgsz 1280
Annotated output is written to runs/infer/<name>/.
"""
import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="Soccer player, referee, goalkeeper and ball detection")
    ap.add_argument("--weights", required=True, help="path to the fine-tuned .pt file")
    ap.add_argument("--source", required=True, help="image, folder of images, or video file")
    ap.add_argument("--imgsz", type=int, default=640, help="inference size (use the size the model was trained at)")
    ap.add_argument("--conf", type=float, default=0.25, help="minimum confidence to draw a box")
    ap.add_argument("--name", default="output", help="output folder name under runs/infer/")
    a = ap.parse_args()

    model = YOLO(a.weights)
    results = model.predict(source=a.source, imgsz=a.imgsz, conf=a.conf, save=True,
                            project="runs/infer", name=a.name, exist_ok=True, stream=True, verbose=False)
    counts = {}
    for r in results:
        for c in r.boxes.cls.tolist():
            n = model.names[int(c)]
            counts[n] = counts.get(n, 0) + 1
    print("Detections by class:", counts)
    print(f"Annotated output saved to runs/infer/{a.name}/")


if __name__ == "__main__":
    main()
