import os
import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torch import nn, optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

DATA_DIR = "train_data"
BATCH_SIZE = 8          # safe for CPU
EPOCHS = 5              # keep small first
LR = 1e-4

# Transforms
train_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

datasets_map = {
    "train": datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tfms),
    "val":   datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=val_tfms),
    "test":  datasets.ImageFolder(os.path.join(DATA_DIR, "test"), transform=val_tfms),
}

loaders = {
    k: DataLoader(v, batch_size=BATCH_SIZE, shuffle=(k == "train"))
    for k, v in datasets_map.items()
}

print("Classes:", datasets_map["train"].classes)

# Model
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 3)
model = model.to(device)

# Loss + Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# Training loop
best_val_acc = 0.0

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    for phase in ["train", "val"]:
        model.train() if phase == "train" else model.eval()
        running_correct = 0
        running_total = 0

        for imgs, labels in loaders[phase]:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            with torch.set_grad_enabled(phase == "train"):
                outputs = model(imgs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                if phase == "train":
                    loss.backward()
                    optimizer.step()

            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

        acc = running_correct / running_total
        print(f"{phase.upper()} accuracy: {acc:.4f}")

        if phase == "val" and acc > best_val_acc:
            best_val_acc = acc
            torch.save(model.state_dict(), "fraud_model.pth")

print("\nTraining complete.")
print("Best validation accuracy:", best_val_acc)
print("Model saved as fraud_model.pth")
