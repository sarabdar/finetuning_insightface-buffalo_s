#!/usr/bin/env python3
"""
Fine-tune InsightFace buffalo_l (w600k_r50.onnx) using ArcFace on the gathered
112x112 aligned face dataset, then export the updated backbone back to ONNX.
"""

import logging
import math
from pathlib import Path

import cv2
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from onnx2torch import convert
from tqdm import tqdm
import yaml


class FaceUUIDDataset(Dataset):
    """Loads 112x112 face crops from training_set/<person_id>/*.jpg."""

    def __init__(self, root_dir: Path, min_images: int = 5, transform=None):
        self.samples = []
        self.class_to_idx = {}
        self.transform = transform

        idx = 0
        for person_dir in sorted(root_dir.iterdir()):
            if not person_dir.is_dir():
                continue
            imgs = list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.jpeg")) + list(person_dir.glob("*.png"))
            if len(imgs) < min_images:
                continue
            self.class_to_idx[person_dir.name] = idx
            for img_path in imgs:
                self.samples.append((img_path, idx))
            idx += 1

        self.num_classes = idx

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, label = self.samples[index]
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[:2] != (112, 112):
            img = cv2.resize(img, (112, 112))

        if self.transform:
            img = self.transform(img)
        else:
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        # InsightFace w600k_r50 normalization: (pixel - 127.5) / 127.5 -> [-1, 1]
        img = (img - 0.5) / 0.5
        return img, label


class ArcFaceHead(nn.Module):
    """Additive Angular Margin Loss (ArcFace) head for 512-d embeddings."""

    def __init__(self, in_features: int, out_features: int, s: float = 64.0, m: float = 0.50):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight))
        sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        return output * self.s


def main():
    base_dir = Path(__file__).resolve().parents[2]
    log_dir = base_dir / "buffalo_l" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "train_face_model.log", mode="a"),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger(__name__)

    with open(base_dir / "configs/config_large.yaml", "r") as f:
        cfg = yaml.safe_load(f)["training"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.ToTensor(),
    ])

    dataset_dir = base_dir / cfg["dataset_dir"]
    full_dataset = FaceUUIDDataset(
        dataset_dir,
        min_images=int(cfg["min_images_per_class"]),
        transform=train_transform,
    )

    if full_dataset.num_classes < 2:
        print(f"Need at least 2 UUID classes with >= {cfg['min_images_per_class']} images. Found: {full_dataset.num_classes}")
        return

    print(f"Loaded {len(full_dataset)} images across {full_dataset.num_classes} UUID identities.")

    val_size = max(1, int(len(full_dataset) * float(cfg["val_split"])))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["batch_size"]), shuffle=False, num_workers=2, pin_memory=True)

    onnx_path = Path("~/.insightface/models/buffalo_l/w600k_r50.onnx").expanduser()
    print(f"Converting ONNX model to PyTorch: {onnx_path}")
    backbone = convert(str(onnx_path)).to(device)

    head = ArcFaceHead(
        in_features=512,
        out_features=full_dataset.num_classes,
        s=float(cfg["arcface_scale"]),
        m=float(cfg["arcface_margin"]),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    out_dir = base_dir / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    def run_epochs(num_epochs: int, lr: float, stage_name: str, save_best: bool):
        nonlocal best_val_loss
        trainable = [p for p in list(backbone.parameters()) + list(head.parameters()) if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable,
            lr=lr,
            weight_decay=float(cfg["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

        for epoch in range(1, num_epochs + 1):
            backbone.train()
            head.train()
            train_loss = 0.0

            for imgs, labels in tqdm(train_loader, desc=f"[{stage_name}] Epoch {epoch}/{num_epochs} [Train]", leave=False):
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                emb = backbone(imgs)
                logits = head(emb, labels)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * imgs.size(0)

            scheduler.step()
            train_loss /= len(train_ds)

            backbone.eval()
            head.eval()
            val_loss = 0.0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    emb = backbone(imgs)
                    logits = head(emb, labels)
                    val_loss += criterion(logits, labels).item() * imgs.size(0)
            val_loss /= len(val_ds)

            log.info(f"[{stage_name}] Epoch {epoch:02d}/{num_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if save_best and val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(backbone.state_dict(), out_dir / "best_backbone.pt")

    # Stage 1: Warm up ArcFace head with frozen backbone
    stage1_epochs = int(cfg.get("stage1_epochs", 0))
    if stage1_epochs > 0:
        for param in backbone.parameters():
            param.requires_grad = False
        stage1_lr = float(cfg.get("stage1_lr", 0.001))
        print(f"Stage 1: Backbone frozen — warming up ArcFace head for {stage1_epochs} epochs (LR={stage1_lr}).")
        run_epochs(stage1_epochs, stage1_lr, "Stage 1", save_best=False)

    # Stage 2: Fine-tune (unfreeze backbone if freeze_backbone is false)
    freeze_backbone = cfg.get("freeze_backbone", True)
    for param in backbone.parameters():
        param.requires_grad = not freeze_backbone

    epochs = int(cfg["epochs"])
    lr = float(cfg["learning_rate"])
    if freeze_backbone:
        print(f"Stage 2: Backbone frozen — training ArcFace head only for {epochs} epochs (LR={lr}).")
    else:
        print(f"Stage 2: Backbone unfrozen — fine-tuning end-to-end for {epochs} epochs (LR={lr}).")
    run_epochs(epochs, lr, "Stage 2", save_best=True)

    # Export best backbone back to ONNX
    backbone.load_state_dict(torch.load(out_dir / "best_backbone.pt", map_location=device))
    backbone.eval()
    dummy_input = torch.randn(1, 3, 112, 112, device=device)
    export_path = base_dir / cfg["output_onnx_path"]

    torch.onnx.export(
        backbone,
        dummy_input,
        str(export_path),
        input_names=["input.1"],
        output_names=["683"],
        dynamic_axes={"input.1": {0: "batch"}, "683": {0: "batch"}},
        opset_version=17,
    )
    onnx.checker.check_model(str(export_path))
    print(f"Fine-tuned ONNX model exported and verified: {export_path}")


if __name__ == "__main__":
    main()

