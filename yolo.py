from pathlib import Path
import argparse

from ultralytics import YOLO


def pick_predict_source(root: Path, explicit_source: str | None) -> Path:
    if explicit_source:
        src = Path(explicit_source)
        if not src.is_absolute():
            src = (root / src).resolve()
        return src

    test_images = root / "test" / "images"
    if test_images.exists() and any(test_images.iterdir()):
        return test_images

    # Fallback keeps the script runnable if test/images is currently empty.
    return root / "train" / "images"


def main() -> None:
    parser = argparse.ArgumentParser(description="Basic YOLO train + predict runner")
    parser.add_argument("--data", default="data.yaml", help="Path to dataset yaml")
    parser.add_argument("--model", default="yolo26n.pt", help="Model name or path")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument(
        "--predict-source",
        default=None,
        help="Folder/file for prediction (default: test/images if present, else train/images)",
    )
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Skip training and only run prediction with the specified model",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = (root / data_path).resolve()

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {data_path}")

    if args.predict_only:
        if args.model == "yolo26n.pt":
            default_best = root / "runs" / "yolo26_train" / "weights" / "best.pt"
            if default_best.exists():
                args.model = str(default_best)
                print(f"Found trained weights: {default_best}")

        print(f"Requested prediction model: {args.model}")
        try:
            predict_model = YOLO(args.model)
        except Exception as exc:
            fallback_model = "yolo11n.pt"
            print(
                f"Could not load '{args.model}' ({exc}). Falling back to '{fallback_model}'."
            )
            predict_model = YOLO(fallback_model)

        source = pick_predict_source(root, args.predict_source)
        if not source.exists():
            raise FileNotFoundError(f"Prediction source does not exist: {source}")

        print(f"Running prediction on: {source}")
        pred_results = predict_model.predict(
            source=str(source),
            save=True,
            project=str(root / "runs"),
            name="yolo26_predict",
            conf=0.25,
        )

        print("Done.")
        if pred_results:
            print(f"Predict outputs: {pred_results[0].save_dir}")
        return

    print(f"Using dataset yaml: {data_path}")
    print(f"Requested model: {args.model}")

    try:
        model = YOLO(args.model)
    except Exception as exc:
        fallback_model = "yolo11n.pt"
        print(
            f"Could not load '{args.model}' ({exc}). Falling back to '{fallback_model}'."
        )
        model = YOLO(fallback_model)

    print("Starting training...")
    train_results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(root / "runs"),
        name="yolo26_train",
    )

    best_weights = Path(train_results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        predict_model = YOLO(str(best_weights))
        print(f"Using trained weights for prediction: {best_weights}")
    else:
        predict_model = model
        print("best.pt not found; using current model object for prediction.")

    source = pick_predict_source(root, args.predict_source)
    if not source.exists():
        raise FileNotFoundError(f"Prediction source does not exist: {source}")

    print(f"Running prediction on: {source}")
    pred_results = predict_model.predict(
        source=str(source),
        save=True,
        project=str(root / "runs"),
        name="yolo26_predict",
        conf=0.25,
    )

    print("Done.")
    print(f"Train outputs: {train_results.save_dir}")
    if pred_results:
        print(f"Predict outputs: {pred_results[0].save_dir}")


if __name__ == "__main__":
    main()
