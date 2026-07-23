"""
Train the EfficientNet-B0 orca *identification* embedder.

Key idea: this is NOT a normal classifier. We want a model whose 1280-d output
vectors are CLOSE for crops of the SAME individual and FAR for different
individuals -- so it works even on whales never seen during training. The
standard recipe for that is metric learning with an ArcFace margin head.

Data layout -- one folder per known individual, filled with cropped parts
(use make_crops.py to generate these from your detector):
    datasets/orca_ids/
        whale_T046/   img1.jpg img2.jpg ...
        whale_J027/   ...
        whale_K025/   ...

Run:  python train_embedder.py
Then: python export_onnx.py
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_DIR = "../datasets/orca_ids"
IMG_SIZE = 224          # must match INPUT_SIZE in src/embedder.ts
EMBED_DIM = 1280        # EfficientNet-B0 pooled feature size
EPOCHS = 60
BATCH = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ArcFace(nn.Module):
    """Additive-angular-margin head. Used ONLY during training; thrown away
    afterwards so the deployed model outputs raw embeddings."""

    def __init__(self, embed_dim, num_classes, s=30.0, m=0.50):
        super().__init__()
        self.W = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_normal_(self.W)
        self.s, self.m = s, m

    def forward(self, emb, labels):
        cos = F.linear(F.normalize(emb), F.normalize(self.W)).clamp(-1, 1)
        theta = torch.acos(cos)
        target = torch.cos(theta + self.m)
        onehot = F.one_hot(labels, num_classes=self.W.size(0)).float()
        logits = self.s * (onehot * target + (1 - onehot) * cos)
        return logits


def main():
    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(DATA_DIR, transform=tfm)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4, drop_last=True)
    num_classes = len(ds.classes)
    print(f"{len(ds)} crops across {num_classes} individuals")

    # num_classes=0 -> timm returns the pooled 1280-d feature (no classifier).
    backbone = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0).to(DEVICE)
    head = ArcFace(EMBED_DIM, num_classes).to(DEVICE)

    params = list(backbone.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    for epoch in range(EPOCHS):
        backbone.train(); head.train()
        total, correct, running = 0, 0, 0.0
        for imgs, labels in dl:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            emb = backbone(imgs)
            logits = head(emb, labels)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            running += loss.item() * imgs.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += imgs.size(0)
        sched.step()
        print(f"epoch {epoch+1:3d}  loss {running/total:.4f}  train-acc {correct/total:.3f}")

    # Save ONLY the backbone -- that's the embedder we deploy.
    torch.save(backbone.state_dict(), "efficientnet-b0-embed.pt")
    print("Saved efficientnet-b0-embed.pt")


if __name__ == "__main__":
    main()
