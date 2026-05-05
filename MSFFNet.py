# Multi-Scale Feature Fusion Network (MSFF-Net) Custom model for CheXpert

# ================= IMPORTS =================
import torch.nn.functional as F
import os, pandas as pd, numpy as np, torch, torch.nn as nn, datetime, json
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    accuracy_score,
    roc_curve,
    precision_recall_curve
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ================= PATHS =================
CSV_PATH = "/DATA/deeksha_2422cs19/divyanshu/chexpert_preprocessed.csv"
OUTPUT_DIR = "./outputs_msffnet"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= LABELS =================
labels = [
    "Atelectasis","Cardiomegaly","Consolidation","Edema",
    "Enlarged Cardiomediastinum","Fracture","Lung Lesion",
    "Lung Opacity","No Finding","Pleural Effusion",
    "Pleural Other","Pneumonia","Pneumothorax","Support Devices"
]

# ================= DATA =================
data = pd.read_csv(CSV_PATH)
data[labels] = data[labels].astype("float32")
data = data.dropna(subset=["image_path"]).sample(n=50000, random_state=42)

train_df, val_df = train_test_split(data, test_size=0.2, random_state=42)

# ================= DATASET =================
class XrayDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],
                                 [0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        img = self.transform(img)
        label = torch.tensor(row[labels].values.astype(np.float32))
        return img, label

# ================= DATALOADER =================
train_loader = DataLoader(XrayDataset(train_df), batch_size=4, shuffle=True, num_workers=2)
val_loader = DataLoader(XrayDataset(val_df), batch_size=8, num_workers=2)


class MSFFBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.branch1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.branch2 = nn.Conv2d(in_ch, out_ch, 5, padding=2)
        self.branch3 = nn.Conv2d(in_ch, out_ch, 7, padding=3)

        self.bn = nn.BatchNorm2d(out_ch * 3)
        self.relu = nn.ReLU()

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)

        out = torch.cat([b1, b2, b3], dim=1)
        return self.relu(self.bn(out))


class MSFFNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.block1 = MSFFBlock(32, 32)
        self.pool1 = nn.MaxPool2d(2)

        self.block2 = MSFFBlock(96, 64)
        self.pool2 = nn.MaxPool2d(2)

        self.block3 = MSFFBlock(192, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(384, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)

        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.pool3(self.block3(x))

        return self.classifier(x)

# ================= MODEL =================
model = MSFFNet(num_classes=len(labels))
model = model.to(device)

# ================= TRAIN SETUP =================
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler("cuda")

run_dir = os.path.join(OUTPUT_DIR, datetime.datetime.now().strftime("%Y%m%d-%H%M"))
os.makedirs(run_dir, exist_ok=True)

history = {
    "train_loss": [],
    "val_loss": [],
    "auc": [],
    "f1_micro": [],
    "f1_macro": [],
    "precision": [],
    "recall": [],
    "accuracy": [],
    "specificity": []
}

best_auc = 0

# ================= METRIC FUNCTION =================
def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)

    precision = precision_score(y_true, y_pred, average="micro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="micro", zero_division=0)
    f1_micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    accuracy = accuracy_score(y_true.flatten(), y_pred.flatten())

    # specificity
    tn, fp, fn, tp = 0,0,0,0
    for i in range(y_true.shape[1]):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])
        if cm.shape == (2,2):
            tn += cm[0,0]
            fp += cm[0,1]
            fn += cm[1,0]
            tp += cm[1,1]

    specificity = tn / (tn + fp + 1e-8)

    return {
        "precision": precision,
        "recall": recall,
        "f1_micro": f1_micro,
        "f1_macro": f1_macro,
        "accuracy": accuracy,
        "specificity": specificity
    }

# ================= TRAIN =================
for epoch in range(3):
    model.train()
    train_loss = 0

    for images, targets in train_loader:
        images, targets = images.to(device), targets.to(device)

        with torch.amp.autocast("cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ================= VALIDATION =================
    model.eval()
    val_loss = 0
    all_t, all_o = [], []

    with torch.no_grad():
        for images, targets in val_loader:
            images, targets = images.to(device), targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)

            val_loss += loss.item()

            all_t.append(targets.cpu().numpy())
            all_o.append(torch.sigmoid(outputs).cpu().numpy())

    all_t = np.vstack(all_t)
    all_o = np.vstack(all_o)

    auc = roc_auc_score(all_t, all_o, average="macro")

    metrics = compute_metrics(all_t, all_o)

    # ================= SAVE HISTORY =================
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss / len(val_loader))
    history["auc"].append(auc)
    history["f1_micro"].append(metrics["f1_micro"])
    history["f1_macro"].append(metrics["f1_macro"])
    history["precision"].append(metrics["precision"])
    history["recall"].append(metrics["recall"])
    history["accuracy"].append(metrics["accuracy"])
    history["specificity"].append(metrics["specificity"])

    print(f"\nEpoch {epoch+1}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss/len(val_loader):.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"F1 Micro: {metrics['f1_micro']:.4f}")
    print(f"F1 Macro: {metrics['f1_macro']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")

    # ================= SAVE BEST =================
    if auc > best_auc:
        best_auc = auc
        torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pth"))

# ================= SAVE =================
torch.save(model.state_dict(), os.path.join(run_dir, "last_model.pth"))

with open(os.path.join(run_dir, "metrics.json"), "w") as f:
    json.dump(history, f, indent=4)

print(f"\nAll metrics saved at: {run_dir}")

# ================= LOSS CURVE =================
plt.figure()
plt.plot(history["train_loss"], label="Train Loss")
plt.plot(history["val_loss"], label="Val Loss")
plt.legend()
plt.title("Loss Curve")

loss_path = os.path.join(run_dir, "loss_curve.png")
plt.savefig(loss_path)
plt.close()
print(f"Loss curve saved at: {loss_path}")

# ================= ROC CURVE =================
plt.figure(figsize=(10,8))

for i in range(len(labels)):
    try:
        fpr, tpr, _ = roc_curve(all_t[:, i], all_o[:, i])
        plt.plot(fpr, tpr, label=labels[i])
    except Exception as e:
        print(f"Skipping ROC for {labels[i]}: {e}")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(fontsize=6)

roc_path = os.path.join(run_dir, "roc_curve.png")
plt.savefig(roc_path)
plt.close()

print(f"ROC curve saved at: {roc_path}")

# ================= PR CURVE =================
plt.figure(figsize=(10,8))

for i in range(len(labels)):
    try:
        p, r, _ = precision_recall_curve(all_t[:, i], all_o[:, i])
        plt.plot(r, p, label=labels[i])
    except Exception as e:
        print(f"Skipping PR for {labels[i]}: {e}")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend(fontsize=6)

pr_path = os.path.join(run_dir, "pr_curve.png")
plt.savefig(pr_path)
plt.close()

print(f"PR curve saved at: {pr_path}")

print("\nTraining Completed with Advanced Metrics + Curves Saved")