import copy
import os
import random
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torchvision.datasets import EuroSAT as TorchvisionEuroSAT
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

best_f1 = -1.0
epochs_without_improvement = 0


def mixup_same_class(images, labels, alpha):
    mix_ratio = np.random.beta(alpha, alpha)
    mixed_images = images.clone()

    for class_label in labels.unique().tolist():
        class_indices = torch.nonzero(labels == class_label, as_tuple=True)[0]
        if class_indices.numel() < 2:
            continue

        class_indices = class_indices[
            torch.randperm(class_indices.numel(), device=images.device)
        ]
        partner_indices = torch.roll(class_indices, shifts=1)
        mixed_images[class_indices] = (
            mix_ratio * images[class_indices]
            + (1.0 - mix_ratio) * images[partner_indices]
        )

    return mixed_images


def main():
    # ============================================================
    # 1. CONFIG
    # ============================================================
    SEED = 42

    DATA_DIR = "./data/eurosat"
    VAL_DATA_DIR = "./data/eurosat_torchvision"
    OUTPUT_DIR = "./model_checkpoints/eurosat"

    NUM_CLASSES = 10
    VAL_SAMPLES_PER_CLASS = 150
    HEAD_HIDDEN_DIMS = (768, 512)
    HEAD_DROPOUTS = (0.4, 0.3)
    IMAGE_SIZE = 64
    MODEL_SIZE = 256
    MODEL_NAME = "convnext_base.fb_in22k_ft_in1k"

    BATCH_SIZE = 8
    NUM_WORKERS = 0

    EPOCHS_HEAD = 8
    EPOCHS_FINETUNE = 25

    PATIENCE = 7
    MIXUP_ALPHA = 0.2
    MIXUP_PROB = 0.5

    LR_HEAD = 1e-3
    LR_BACKBONE = 1e-5
    WEIGHT_DECAY = 1e-4

    # Sampling:
    # 0.0 = обычный random sampling
    # 0.5 = square-root balancing
    # 1.0 = полный inverse-frequency balancing
    SAMPLER_POWER = 0.5

    # Loss:
    # "none" = обычный CrossEntropy
    # "effective" = Effective Number Loss
    LOSS_MODE = "none"

    BETA = 0.99

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ============================================================
    # 2. REPRODUCIBILITY
    # ============================================================

    def seed_everything(seed=42):
        random.seed(seed)
        np.random.seed(seed)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    seed_everything(SEED)

    print("Device:", DEVICE)

    # ============================================================
    # 3. LOAD TRAIN AND VALIDATION DATA
    # ============================================================

    root = Path(DATA_DIR)

    classes = sorted([p.name for p in root.iterdir() if p.is_dir()])

    assert len(classes) == NUM_CLASSES, (
        f"Expected {NUM_CLASSES} classes, got {len(classes)}"
    )

    class_to_idx = {name: idx for idx, name in enumerate(classes)}

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    train_samples = []

    for class_name in classes:
        class_dir = root / class_name

        for path in class_dir.rglob("*"):
            if path.suffix.lower() in valid_extensions:
                train_samples.append((str(path), class_to_idx[class_name]))

    train_paths = np.array([sample[0] for sample in train_samples])
    train_labels = np.array([sample[1] for sample in train_samples])

    val_source = TorchvisionEuroSAT(root=VAL_DATA_DIR, download=True)

    if val_source.classes != classes:
        raise ValueError(
            "Training and torchvision EuroSAT classes do not match: "
            f"{classes} != {val_source.classes}"
        )

    all_val_paths = np.array([sample[0] for sample in val_source.samples])
    all_val_labels = np.array([sample[1] for sample in val_source.samples])
    rng = np.random.default_rng(SEED)
    val_indices = []

    for class_idx, class_name in enumerate(classes):
        class_indices = np.flatnonzero(all_val_labels == class_idx)
        if len(class_indices) < VAL_SAMPLES_PER_CLASS:
            raise ValueError(
                f"Class {class_name} has {len(class_indices)} validation examples; "
                f"at least {VAL_SAMPLES_PER_CLASS} are required"
            )
        val_indices.extend(
            rng.choice(class_indices, size=VAL_SAMPLES_PER_CLASS, replace=False)
        )

    val_indices = rng.permutation(val_indices)
    val_paths = all_val_paths[val_indices]
    val_labels = all_val_labels[val_indices]

    print("\nTraining sample class distribution:")
    for i, class_name in enumerate(classes):
        print(f"{class_name:25s}: {np.sum(train_labels == i)}")

    print("\nValidation class distribution:")
    for i, class_name in enumerate(classes):
        print(f"{class_name:25s}: {np.sum(val_labels == i)}")

    print("\nDataset sizes:")
    print("Train:", len(train_paths))
    print("Val:", len(val_paths))

    # ============================================================
    # 4. AUGMENTATION
    # ============================================================

    def get_train_transform(class_count):

        # Rare classes receive a wider variety
        # of transformations, not necessarily
        # stronger distortions.

        if class_count < 50:
            color_aug = A.ColorJitter(
                brightness=0.18, contrast=0.18, saturation=0.18, hue=0.03, p=0.7
            )

            affine_aug = A.Affine(
                scale=(0.85, 1.15),
                translate_percent=(-0.05, 0.05),
                rotate=(-15, 15),
                p=0.55,
            )

        elif class_count < 200:
            color_aug = A.ColorJitter(
                brightness=0.15, contrast=0.15, saturation=0.15, hue=0.025, p=0.6
            )

            affine_aug = A.Affine(
                scale=(0.90, 1.10),
                translate_percent=(-0.04, 0.04),
                rotate=(-12, 12),
                p=0.45,
            )

        else:
            color_aug = A.ColorJitter(
                brightness=0.12, contrast=0.12, saturation=0.12, hue=0.02, p=0.5
            )

            affine_aug = A.Affine(
                scale=(0.94, 1.06),
                translate_percent=(-0.025, 0.025),
                rotate=(-8, 8),
                p=0.35,
            )

        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.85),
                affine_aug,
                color_aug,
                A.GaussNoise(p=0.2),
            ]
        )

    class EuroSATDataset(Dataset):
        def __init__(self, paths, labels, class_counts, training=False):

            self.paths = paths
            self.labels = labels
            self.training = training

            self.transforms = None

            if training:
                # Transform pipeline is selected
                # according to each image's class.

                self.transforms = {
                    c: get_train_transform(class_counts[c]) for c in range(NUM_CLASSES)
                }

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):

            image = Image.open(self.paths[idx]).convert("RGB")

            image = np.array(image)

            label = int(self.labels[idx])

            if self.training:
                transform = self.transforms[label]

                image = transform(image=image)["image"]

            # RGB float32 in [0, 1]
            image = torch.from_numpy(np.ascontiguousarray(image))

            image = image.permute(2, 0, 1).float() / 255.0

            return image, label

    train_class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)

    train_dataset = EuroSATDataset(
        train_paths, train_labels, train_class_counts, training=True
    )

    val_dataset = EuroSATDataset(
        val_paths, val_labels, train_class_counts, training=False
    )

    # ============================================================
    # 5. SAMPLER
    # ============================================================

    sample_weights = 1.0 / train_class_counts[train_labels] ** SAMPLER_POWER

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_labels),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    # ============================================================
    # 6. MODEL WITH PREPROCESSING
    # ============================================================

    class WithPreprocessing(nn.Module):
        def __init__(self, classifier, size, mean, std):

            super().__init__()

            self.classifier = classifier
            self.size = size

            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))

            self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

        def forward(self, x):

            x = F.interpolate(
                x, size=(self.size, self.size), mode="bilinear", align_corners=False
            )

            x = (x - self.mean) / self.std

            return self.classifier(x)

    classifier = timm.create_model(
        MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES
    )
    head_layers = []
    in_features = classifier.num_features
    for hidden_dim, dropout in zip(HEAD_HIDDEN_DIMS, HEAD_DROPOUTS):
        head_layers.extend(
            [
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(p=dropout),
            ]
        )
        in_features = hidden_dim
    head_layers.append(nn.Linear(in_features, NUM_CLASSES))
    classifier.head.fc = nn.Sequential(*head_layers)

    model = WithPreprocessing(
        classifier, MODEL_SIZE, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    ).to(DEVICE)

    # ============================================================
    # 7. LOSS FUNCTION
    # ============================================================

    def get_class_weights(counts, beta=0.99):

        effective_num = 1.0 - np.power(beta, counts)

        weights = (1.0 - beta) / effective_num

        weights = weights / weights.mean()

        return torch.tensor(weights, dtype=torch.float32, device=DEVICE)

    if LOSS_MODE == "effective":
        class_weights = get_class_weights(train_class_counts, BETA)

        criterion = nn.CrossEntropyLoss(weight=class_weights)

    else:
        criterion = nn.CrossEntropyLoss()

    # ============================================================
    # 8. TRAINING FUNCTIONS
    # ============================================================

    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    def train_one_epoch(model, loader, optimizer):

        model.train()

        total_loss = 0
        all_preds = []
        all_labels_epoch = []

        for images, labels_batch in tqdm(loader, leave=False):
            images = images.to(DEVICE, non_blocking=True)

            labels_batch = labels_batch.to(DEVICE, non_blocking=True)

            if random.random() < MIXUP_PROB:
                images = mixup_same_class(images, labels_batch, MIXUP_ALPHA)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda"),
            ):
                outputs = model(images)

                loss = criterion(outputs, labels_batch)

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * labels_batch.size(0)

            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.detach().cpu().numpy())

            all_labels_epoch.extend(labels_batch.cpu().numpy())

        epoch_loss = total_loss / len(loader.dataset)

        epoch_f1 = f1_score(
            all_labels_epoch, all_preds, average="macro", zero_division=0
        )

        return epoch_loss, epoch_f1

    @torch.no_grad()
    def evaluate(model, loader):

        model.eval()

        total_loss = 0

        all_preds = []
        all_labels_eval = []

        for images, labels_batch in loader:
            images = images.to(DEVICE)
            labels_batch = labels_batch.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels_batch)

            total_loss += loss.item() * labels_batch.size(0)

            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())

            all_labels_eval.extend(labels_batch.cpu().numpy())

        val_loss = total_loss / len(loader.dataset)

        val_f1 = f1_score(all_labels_eval, all_preds, average="macro", zero_division=0)

        val_acc = accuracy_score(all_labels_eval, all_preds)

        return val_loss, val_f1, val_acc

    # ============================================================
    # 9. FREEZE / UNFREEZE
    # ============================================================

    def freeze_backbone(model):

        for param in model.classifier.parameters():
            param.requires_grad = False

        for param in model.classifier.head.parameters():
            param.requires_grad = True

    def unfreeze_backbone(model):
        for param in model.classifier.parameters():
            param.requires_grad = True

    # ============================================================
    # 10. TRAINING LOOP
    # ============================================================

    history = []

    

    def fit_stage(stage_name, epochs, optimizer, scheduler):

        global best_f1
        global epochs_without_improvement

        for epoch in range(epochs):
            train_loss, train_f1 = train_one_epoch(model, train_loader, optimizer)

            val_loss, val_f1, val_acc = evaluate(model, val_loader)

            scheduler.step()

            print(
                f"\n{stage_name} | "
                f"Epoch {epoch + 1}/{epochs}\n"
                f"Train Loss: {train_loss:.4f} | "
                f"Train F1: {train_f1:.4f}\n"
                f"Val Loss: {val_loss:.4f} | "
                f"Val F1 Macro: {val_f1:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

            history.append(
                {
                    "stage": stage_name,
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "train_f1": train_f1,
                    "val_loss": val_loss,
                    "val_f1": val_f1,
                    "val_acc": val_acc,
                }
            )

            if val_f1 > best_f1:
                best_f1 = val_f1
                epochs_without_improvement = 0

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "classes": classes,
                        "best_f1": best_f1,
                    },
                    f"{OUTPUT_DIR}/best_model.pth",
                )

                print("Best checkpoint saved!")

            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= PATIENCE:
                print("Early stopping!")
                return True

        return False

    # ============================================================
    # 11. STAGE 1: CLASSIFIER
    # ============================================================

    freeze_backbone(model)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_HEAD,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_HEAD)

    fit_stage("HEAD", EPOCHS_HEAD, optimizer, scheduler)

    # ============================================================
    # 12. STAGE 2: FULL BACKBONE + CLASSIFIER
    # ============================================================

    unfreeze_backbone(model)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": list(model.classifier.stem.parameters())
                + list(model.classifier.stages.parameters()),
                "lr": LR_BACKBONE,
            },
            {"params": model.classifier.head.parameters(), "lr": LR_HEAD * 0.1},
        ],
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS_FINETUNE
    )

    fit_stage("FULL FINETUNE", EPOCHS_FINETUNE, optimizer, scheduler)

    # ============================================================
    # 13. LOAD BEST CHECKPOINT
    # ============================================================

    checkpoint = torch.load(
        f"{OUTPUT_DIR}/best_model.pth", map_location=DEVICE, weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print("\nBest validation F1:", checkpoint["best_f1"])

    # ============================================================
    # 14. VALIDATION REPORT
    # ============================================================

    model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, labels_batch in val_loader:
            images = images.to(DEVICE)

            outputs = model(images)

            preds = outputs.argmax(1).cpu().numpy()

            all_preds.extend(preds)
            all_targets.extend(labels_batch.numpy())

    print("\nVALIDATION CLASSIFICATION REPORT\n")

    print(
        classification_report(
            all_targets,
            all_preds,
            labels=list(range(NUM_CLASSES)),
            target_names=classes,
            zero_division=0,
        )
    )

    val_f1 = f1_score(
        all_targets,
        all_preds,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0,
    )

    print("VALIDATION MACRO F1:", val_f1)

    print("\nVALIDATION CONFUSION MATRIX")

    print(confusion_matrix(all_targets, all_preds, labels=list(range(NUM_CLASSES))))

    # ============================================================
    # 15. SAVE HISTORY
    # ============================================================

    pd.DataFrame(history).to_csv(f"{OUTPUT_DIR}/training_history.csv", index=False)

    print("\nTraining completed!")
    # 4. Экспорт модели в ONNX

    # Это будет соответствовать твоему исходному формату. Важное преимущество: preprocessing уже встроен в модель, поэтому на стороне инференса не потребуется отдельно делать resize и normalization.

    # Добавь в конец `train.py`:

    # <CodeBlock language="python" editable>
    # ============================================================
    # 16. EXPORT ONNX
    # ============================================================

    model = model.eval().cpu()

    dummy_input = torch.zeros(1, 3, 64, 64, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        f"{OUTPUT_DIR}/model.onnx",
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )

    print("ONNX exported successfully!")


if __name__ == "__main__":
    main()
