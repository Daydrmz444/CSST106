"""YOLO11 webcam, image/video inference, custom training and evaluation."""
import argparse
from pathlib import Path

def load_model(weights="yolo11n.pt"):
    from ultralytics import YOLO

    return YOLO(str(weights))


def predict(model, source, **settings):
    settings.setdefault("imgsz", 640)
    return model.predict(source=source, **settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["predict", "train", "val", "test"])
    parser.add_argument("--weights")
    parser.add_argument("--source", default="0", help="Webcam index, image, or video path")
    parser.add_argument("--data")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device")
    parser.add_argument("--show", action="store_true", help="Show a live window on a desktop")
    args = parser.parse_args()
    if args.mode != "predict" and not args.data:
        parser.error("Training and evaluation require --data.")
    if args.mode in ("val", "test") and not args.weights:
        parser.error("Specify your trained checkpoint with --weights.")
    model = load_model(args.weights or "yolo11n.pt")
    settings = dict(project=str(Path("outputs/lab06").resolve()),
                    name=args.mode, imgsz=640, device=args.device)
    if args.mode == "train":
        model.train(data=args.data, epochs=args.epochs, **settings)
    elif args.mode in ("val", "test"):
        metrics = model.val(data=args.data, split=args.mode, **settings)
        for metric, value in metrics.results_dict.items():
            print(f"{metric}: {value:.4f}")
    else:
        source = int(args.source) if args.source.isdecimal() else args.source
        for result in predict(model, source, save=True, show=args.show, stream=True, **settings):
            print(f"{result.path}: {len(result.boxes)} objects, "
                  f"{result.speed['inference']:.1f} ms inference")


if __name__ == "__main__":
    main()
