"""Train and evaluate two classifiers on the CECS 456 Food-101 subset."""

import argparse
import csv
import hashlib
import json
import platform
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from food101_data import CLASSES, IMAGE_SIZE, FoodDataset, make_splits, resolve_data_root

HERE = Path(__file__).resolve().parent
MODELS = ("scratch", "transfer")
HEAD_EPOCHS = 2
PATIENCE = 3
HEAD_LR = 0.001
BLOCK_LR = 0.0001
WEIGHT_DECAY = 0.0001


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="train", choices=("check", "train", "evaluate"))
    parser.add_argument("--data-root", type=Path, default=HERE / "data" / "food-101")
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=456)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=0, help="Image loader workers. Try 2 for faster loading.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or not 0 <= args.seed < 2**32:
        parser.error("Use a positive batch size, nonnegative workers, and a seed from 0 to 2^32 - 1.")
    if args.mode == "train" and args.epochs <= HEAD_EPOCHS:
        parser.error("Use at least three epochs so that ResNet-18 can fine-tune its last block.")
    return args


def choose_device(requested):
    available = torch.cuda.is_available()
    if requested == "cuda" and not available:
        raise RuntimeError("PyTorch cannot access CUDA. Check the NVIDIA driver and your torch build.")
    return torch.device("cuda" if requested != "cpu" and available else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_loader(samples, batch_size, workers, device, seed, train=False):
    return DataLoader(
        FoodDataset(samples, augment=train),
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )


def resnet_api():
    try:
        from torchvision import __version__
        from torchvision.models import ResNet18_Weights, resnet18
    except (ImportError, RuntimeError, OSError) as error:
        raise RuntimeError(
            "This TorchVision installation cannot load ResNet-18 with pretrained weights. "
            "Install the matching torch and torchvision versions shown in README.md."
        ) from error
    return resnet18, ResNet18_Weights, __version__


def build_model(name, pretrained=False):
    if name == "scratch":
        layers = []
        for in_channels, out_channels, stride in ((3, 32, 2), (32, 64, 1), (64, 128, 1)):
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
        layers.extend(
            [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, len(CLASSES))]
        )
        return nn.Sequential(*layers)

    resnet18, weights, _ = resnet_api()
    model = resnet18(weights=weights.IMAGENET1K_V1 if pretrained else None)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def configure_training_mode(model, name, fine_tuning):
    model.train()
    if name == "transfer":
        model.eval()
        model.fc.train()
        if fine_tuning:
            model.layer4.train()


def scores(matrix):
    correct = matrix.diagonal()
    total = matrix.sum()
    denominators = matrix.sum(axis=0) + matrix.sum(axis=1)
    class_f1 = np.divide(
        2 * correct,
        denominators,
        out=np.zeros(len(CLASSES), dtype=float),
        where=denominators != 0,
    )
    return float(correct.sum() / total), float(class_f1.mean())


def run_epoch(model, loader, device, optimizer=None, collect_predictions=False):
    training = optimizer is not None
    criterion = nn.CrossEntropyLoss()
    count = len(CLASSES)
    confusion = torch.zeros(count * count, dtype=torch.int64)
    loss_sum = torch.zeros((), device=device)
    records = []
    with torch.set_grad_enabled(training):
        for images, labels, paths in loader:
            images = images.to(device, non_blocking=True)
            targets = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()

            detached = logits.detach()
            loss_sum += loss.detach() * len(labels)
            predicted = detached.argmax(dim=1).cpu()
            confusion += torch.bincount(labels * count + predicted, minlength=count * count)
            if collect_predictions:
                confidence = detached.softmax(dim=1).amax(dim=1).cpu().tolist()
                for actual, guess, certainty, path in zip(labels.tolist(), predicted.tolist(), confidence, paths):
                    records.append(
                        {"actual": CLASSES[actual], "predicted": CLASSES[guess], "confidence": certainty, "path": path}
                    )

    matrix = confusion.reshape(count, count).numpy()
    accuracy, macro_f1 = scores(matrix)
    return {
        "loss": float(loss_sum.item() / len(loader.dataset)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "matrix": matrix,
        "predictions": records,
    }


def train_model(name, splits, config, device, output_dir):
    print(f"\nTraining {name} model", flush=True)
    set_seed(config["seed"])
    train_loader = make_loader(
        splits["train"], config["batch_size"], config["workers"], device, config["seed"], train=True
    )
    val_loader = make_loader(splits["val"], config["batch_size"], config["workers"], device, config["seed"])
    model = build_model(name, pretrained=name == "transfer").to(device)
    parameters = model.parameters() if name == "scratch" else model.fc.parameters()
    optimizer = torch.optim.AdamW(parameters, lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    best_score = -1.0
    best_epoch = 0
    stale_epochs = 0
    history = []
    start = perf_counter()

    for epoch in range(1, config["epochs"] + 1):
        fine_tuning = name == "transfer" and epoch > HEAD_EPOCHS
        if name == "transfer" and epoch == HEAD_EPOCHS + 1:
            model.layer4.requires_grad_(True)
            optimizer.add_param_group({"params": model.layer4.parameters(), "lr": BLOCK_LR})
        configure_training_mode(model, name, fine_tuning)
        train = run_epoch(model, train_loader, device, optimizer=optimizer)
        model.eval()
        val = run_epoch(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train["loss"],
                "train_accuracy": train["accuracy"],
                "val_loss": val["loss"],
                "val_accuracy": val["accuracy"],
                "val_macro_f1": val["macro_f1"],
            }
        )
        print(
            f"Epoch {epoch:02d}/{config['epochs']}  train loss {train['loss']:.3f}  "
            f"train accuracy {train['accuracy']:.1%}  val loss {val['loss']:.3f}  "
            f"val accuracy {val['accuracy']:.1%}  val macro-F1 {val['macro_f1']:.3f}  "
            f"{(perf_counter() - start) / 60:.1f} min elapsed",
            flush=True,
        )
        if name == "transfer" and not fine_tuning:
            continue
        if val["macro_f1"] > best_score:
            best_score = val["macro_f1"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(model.state_dict(), output_dir / f"{name}.pt")
        else:
            stale_epochs += 1
            if stale_epochs == PATIENCE:
                print(f"Early stopping at epoch {epoch}.", flush=True)
                break

    return {"history": history, "best_epoch": best_epoch, "seconds": perf_counter() - start}


def top_confusions(matrix, limit=5):
    pairs = [
        {"actual": actual, "predicted": predicted, "count": int(matrix[i, j])}
        for i, actual in enumerate(CLASSES)
        for j, predicted in enumerate(CLASSES)
        if i != j and matrix[i, j] > 0
    ]
    pairs.sort(key=lambda pair: -pair["count"])
    return pairs[:limit]


def middle_confidence(records):
    ranked = sorted(records, key=lambda row: row["confidence"])
    return ranked[len(ranked) // 2] if ranked else None


def choose_examples(predictions, confusions):
    correct = [row for row in predictions if row["actual"] == row["predicted"]]
    if not confusions:
        return [middle_confidence(correct)]
    most_common = confusions[0]
    incorrect = [
        row for row in predictions
        if row["actual"] == most_common["actual"] and row["predicted"] == most_common["predicted"]
    ]
    same_class = [row for row in correct if row["actual"] == most_common["actual"]]
    return [row for row in (middle_confidence(same_class or correct), middle_confidence(incorrect)) if row]


def portable_record(record, data_root):
    return {**record, "path": Path(record["path"]).relative_to(data_root).as_posix()}


def split_fingerprint(splits, data_root):
    paths_by_split = {
        split: [(path.relative_to(data_root).as_posix(), label) for path, label in samples]
        for split, samples in splits.items()
    }
    text = json.dumps(paths_by_split, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path, contents):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def evaluate(run, splits, data_root, output_dir, device, workers):
    from plot_results import write_plots

    config = run["config"]
    loader = make_loader(splits["test"], config["batch_size"], workers, device, config["seed"])
    histories = {}
    evaluations = {}
    model_results = {}
    for name in MODELS:
        model = build_model(name).to(device)
        model.load_state_dict(torch.load(output_dir / f"{name}.pt", map_location=device, weights_only=True))
        model.eval()
        metrics = run_epoch(model, loader, device, collect_predictions=True)
        matrix = metrics["matrix"]
        predictions = metrics["predictions"]
        confusions = top_confusions(matrix)
        examples = choose_examples(predictions, confusions)
        histories[name] = run["training"][name]["history"]
        evaluations[name] = {"matrix": matrix, "examples": examples}
        model_results[name] = {
            **{field: metrics[field] for field in ("loss", "accuracy", "macro_f1")},
            "best_epoch": run["training"][name]["best_epoch"],
            "seconds": run["training"][name]["seconds"],
            "confusions": confusions,
            "examples": [portable_record(row, data_root) for row in examples],
            "confusion_matrix": matrix.tolist(),
        }
        with (output_dir / f"{name}_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("path", "actual", "predicted", "confidence"))
            writer.writeheader()
            writer.writerows(portable_record(row, data_root) for row in predictions)
        print(f"{name:8s} test accuracy {metrics['accuracy']:.2%}  macro-F1 {metrics['macro_f1']:.4f}", flush=True)

    write_plots(output_dir, CLASSES, histories, evaluations, config["head_warmup_epochs"])
    write_json(
        output_dir / "results.json",
        {
            "classes": list(CLASSES),
            "counts": {key: len(samples) for key, samples in splits.items()},
            "config": config,
            "evaluation_device": str(device),
            "split_fingerprint": run["split_fingerprint"],
            "histories": histories,
            "models": model_results,
        },
    )
    print(f"\nSaved results and figures to {output_dir}", flush=True)


def main():
    args = parse_args()
    device = choose_device(args.device)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    _, weights, vision_version = resnet_api()
    print(f"Python {platform.python_version()} | torch {torch.__version__} | torchvision {vision_version}")
    print(f"Device: {gpu or device}", flush=True)

    output_dir = args.output_dir.expanduser().resolve()
    run_path = output_dir / "run.json"
    if args.mode == "train" and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty. Use --output-dir with a new folder for a new run.")
    if args.mode == "evaluate":
        if not run_path.is_file():
            raise FileNotFoundError(f"No completed training run found at {run_path}.")
        run = json.loads(run_path.read_text(encoding="utf-8"))
        seed = run["config"]["seed"]
        if tuple(run["classes"]) != CLASSES:
            raise ValueError("This run used different classes. Evaluate with the code used to train it.")
    else:
        seed = args.seed

    set_seed(seed)
    data_root = resolve_data_root(args.data_root)
    print(f"Dataset: {data_root}", flush=True)
    splits = make_splits(data_root, seed)
    print(" | ".join(f"{key}: {len(samples):,}" for key, samples in splits.items()), flush=True)
    if args.mode == "check":
        image, label, path = FoodDataset(splits["train"])[0]
        print(f"Loaded {Path(path).name} ({CLASSES[label]}), tensor shape {tuple(image.shape)}")
        return

    fingerprint = split_fingerprint(splits, data_root)
    if args.mode == "train":
        print("Checking the cache for pretrained ResNet-18 weights...", flush=True)
        weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "seed": seed,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "workers": args.workers,
            "image_size": IMAGE_SIZE,
            "device": str(device),
            "gpu": gpu,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "torchvision_version": vision_version,
            "cuda_version": torch.version.cuda,
            "head_warmup_epochs": HEAD_EPOCHS,
            "early_stopping_patience": PATIENCE,
        }
        run = {
            "classes": list(CLASSES),
            "split_fingerprint": fingerprint,
            "config": config,
            "training": {name: train_model(name, splits, config, device, output_dir) for name in MODELS},
        }
        write_json(run_path, run)
    elif run["split_fingerprint"] != fingerprint:
        raise ValueError("The current split does not match training. Use the same Food-101 files and code.")

    evaluate(run, splits, data_root, output_dir, device, args.workers)


if __name__ == "__main__":
    main()
