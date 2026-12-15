
import hashlib
import json
import math
import random
import re
from pathlib import Path

import torch
from torch import nn


SEED = 2026
HASH_SIZE = 256
INPUT_SIZE = 270
EPOCHS = 150
BATCH_SIZE = 32
LEARNING_RATE = 0.001

DOMAINS = (
    "mechanics",
    "thermodynamics",
    "orbital",
    "kinetics",
)

DATA_DIR = Path("datasets")
MODEL_DIR = Path("models")


def load_dataset(name):
    path = DATA_DIR / f"{name}.jsonl"

    with path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def signed_log(value):
    value = float(value)

    if not math.isfinite(value):
        raise ValueError("Nonfinite feature")

    return math.copysign(
        math.log1p(abs(value)), value
    )


def expression_features(expression):
    features = [0.0] * HASH_SIZE

    tokens = re.findall(
        r"[A-Za-z_]\w*|\d+(?:\.\d+)?|\*\*|[^\s]",
        expression
    )

    terms = tokens + [
        tokens[i] + ":" + tokens[i + 1]
        for i in range(len(tokens) - 1)
    ]

    for term in terms:
        digest = hashlib.sha256(
            term.encode("utf-8")
        ).digest()

        index = int.from_bytes(
            digest[:4], "big"
        ) % HASH_SIZE

        features[index] += (
            1.0 if digest[4] % 2 else -1.0
        )

    norm = math.sqrt(
        sum(x * x for x in features)
    )

    if norm:
        features = [x / norm for x in features]

    return features


def measurement_features(observations):
    columns = [[], [], []]

    for observation in observations:
        inputs = observation["inputs"]

        columns[0].append(
            signed_log(inputs[0])
        )

        if len(inputs) > 1:
            columns[1].append(
                signed_log(inputs[1])
            )

        columns[2].append(
            signed_log(observation["output"])
        )

    features = []

    for column in columns:
        if not column:
            features.extend([0.0, 0.0])
            continue

        mean = sum(column) / len(column)

        variance = sum(
            (x - mean) ** 2 for x in column
        ) / len(column)

        features.extend([
            mean,
            math.sqrt(variance)
        ])

    return features


def encode(example):
    features = expression_features(
        example["expression"]
    )

    features.extend([
        float(example["domain"] == domain)
        for domain in DOMAINS
    ])

    observations = example["observations"]

    features.extend(
        measurement_features(observations)
    )

    features.extend([
        float(example["noise"]),
        len(observations) / 12.0,
        len(example["expression"]) / 256.0,
        float(
            "=" in example["expression"]
        ),
    ])

    if len(features) != INPUT_SIZE:
        raise RuntimeError(
            "Feature dimension mismatch"
        )

    return features


def tensors(records):
    x = torch.tensor(
        [encode(item) for item in records],
        dtype=torch.float32
    )

    y = torch.tensor(
        [item["label"] for item in records],
        dtype=torch.float32
    ).reshape(-1, 1)

    return x, y


class ScientificModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(INPUT_SIZE, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x)


def metrics(logits, targets):
    predictions = (
        logits >= 0
    ).to(torch.int64).flatten()

    targets = targets.to(
        torch.int64
    ).flatten()

    tp = int(
        ((predictions == 1) &
         (targets == 1)).sum().item()
    )

    tn = int(
        ((predictions == 0) &
         (targets == 0)).sum().item()
    )

    fp = int(
        ((predictions == 1) &
         (targets == 0)).sum().item()
    )

    fn = int(
        ((predictions == 0) &
         (targets == 1)).sum().item()
    )

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)

    return {
        "examples": len(targets),
        "accuracy": (
            (tp + tn) / len(targets)
        ),
        "balanced_accuracy": (
            (recall + specificity) / 2
        ),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": (
            2 * precision * recall /
            max(1e-12, precision + recall)
        ),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    return metrics(
        model(x).cpu(), y.cpu()
    )


def verify_splits(train, validation, test):
    groups = [
        {item["seed"] for item in records}
        for records in (train, validation, test)
    ]

    for i in range(3):
        for j in range(i + 1, 3):
            if groups[i] & groups[j]:
                raise RuntimeError(
                    "Investigation seed leakage"
                )

    for records in (train, validation, test):
        if {r["label"] for r in records} != {0, 1}:
            raise RuntimeError(
                "Partition missing a class"
            )


def train_model(
    model, x_train, y_train,
    x_val, y_val, epochs
):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01,
    )

    criterion = nn.BCEWithLogitsLoss()

    best_score = -1.0
    best_state = None
    best_epoch = 0
    history = []

    generator = torch.Generator()
    generator.manual_seed(SEED)

    for epoch in range(1, epochs + 1):
        model.train()

        indices = torch.randperm(
            len(x_train),
            generator=generator
        )

        total_loss = 0.0

        for start in range(
            0, len(indices), BATCH_SIZE
        ):
            batch = indices[
                start:start + BATCH_SIZE
            ].to(x_train.device)

            optimizer.zero_grad()

            logits = model(x_train[batch])

            loss = criterion(
                logits, y_train[batch]
            )

            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item() * len(batch)
            )

        train_loss = total_loss / len(x_train)

        validation = evaluate(
            model, x_val, y_val
        )

        score = validation["balanced_accuracy"]

        history.append({
            "epoch": epoch,
            "training_loss": train_loss,
            "validation": validation,
        })

        if score > best_score:
            best_score = score
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in
                model.state_dict().items()
            }

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"Loss {train_loss:.6f} | "
                f"Validation balanced accuracy "
                f"{score:.2%}"
            )

    model.load_state_dict(best_state)

    return best_epoch, history


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    MODEL_DIR.mkdir(exist_ok=True)

    train = load_dataset("train")
    validation = load_dataset("validation")
    test = load_dataset("test")

    verify_splits(train, validation, test)

    x_train, y_train = tensors(train)
    x_val, y_val = tensors(validation)
    x_test, y_test = tensors(test)

    # Fit normalization on training data only.
    mean = x_train.mean(dim=0)
    scale = x_train.std(
        dim=0, unbiased=False
    ).clamp_min(0.1)

    x_train = ((x_train - mean) / scale).to(device)
    x_val = ((x_val - mean) / scale).to(device)
    x_test = ((x_test - mean) / scale).to(device)

    y_train = y_train.to(device)
    y_val = y_val.to(device)
    y_test = y_test.to(device)

    model = ScientificModel().to(device)

    parameter_count = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nSDE-SXM-01")
    print("Device:", device)
    print("Parameters:", parameter_count)
    print("Training examples:", len(train))
    print("Validation examples:", len(validation))
    print("Test examples:", len(test))

    initial_weights = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    untrained = evaluate(
        model, x_test, y_test
    )

    # Majority-class baseline.
    majority = int(
        y_train.mean().item() >= 0.5
    )

    majority_logits = torch.full_like(
        y_test.cpu(),
        1.0 if majority else -1.0
    )

    majority_result = metrics(
        majority_logits, y_test.cpu()
    )

    # Classical linear logistic classifier.
    torch.manual_seed(SEED)

    linear = nn.Linear(
        INPUT_SIZE, 1
    ).to(device)

    train_model(
        linear, x_train, y_train,
        x_val, y_val, EPOCHS
    )

    linear_result = evaluate(
        linear, x_test, y_test
    )

    print("\nTraining neural model")

    best_epoch, history = train_model(
        model, x_train, y_train,
        x_val, y_val, EPOCHS
    )

    trained = evaluate(
        model, x_test, y_test
    )

    weight_change = math.sqrt(sum(
        (
            value.detach().cpu() -
            initial_weights[key]
        ).square().sum().item()
        for key, value in
        model.state_dict().items()
    ))

    per_domain = {}

    for domain in DOMAINS:
        indices = [
            i for i, item in enumerate(test)
            if item["domain"] == domain
        ]

        if indices:
            per_domain[domain] = evaluate(
                model,
                x_test[indices],
                y_test[indices]
            )

    checkpoint = {
        "model": "SDE-SXM-01",
        "input_size": INPUT_SIZE,
        "state_dict": {
            key: value.detach().cpu()
            for key, value in
            model.state_dict().items()
        },
        "feature_mean": mean,
        "feature_scale": scale,
        "best_epoch": best_epoch,
        "seed": SEED,
    }

    torch.save(
        checkpoint,
        MODEL_DIR / "sxm01.pt"
    )

    report = {
        "model": "SDE-SXM-01",
        "device": str(device),
        "torch_version": str(torch.__version__),
        "trainable_parameters": parameter_count,
        "training_examples": len(train),
        "validation_examples": len(validation),
        "test_examples": len(test),
        "best_epoch": best_epoch,
        "weight_change_l2": weight_change,
        "untrained_baseline": untrained,
        "majority_baseline": majority_result,
        "linear_baseline": linear_result,
        "trained_model": trained,
        "per_domain": per_domain,
        "accuracy_improvement_over_untrained":
            trained["accuracy"] -
            untrained["accuracy"],
        "balanced_accuracy_improvement_over_linear":
            trained["balanced_accuracy"] -
            linear_result["balanced_accuracy"],
        "dataset_sha256": {
            name: hashlib.sha256(
                (DATA_DIR / f"{name}.jsonl")
                .read_bytes()
            ).hexdigest()
            for name in (
                "train", "validation", "test"
            )
        },
    }

    (MODEL_DIR / "training_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8"
    )

    (MODEL_DIR / "training_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nFINAL TRAINING REPORT")
    print(json.dumps(report, indent=2))
    print("\nModel saved: models/sxm01.pt")


if __name__ == "__main__":
    main()
