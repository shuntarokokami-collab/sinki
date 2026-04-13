import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchvision import transforms
import matplotlib.pyplot as plt

# --- seedの設計 ---
SPLIT_SEED = 42
MODEL_SEED = 42

# --- 1. データの準備 ---
training_data = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=ToTensor(),
)
test_data = datasets.FashionMNIST(
    root="data", train=False, download=True, transform=ToTensor(),
)

aug_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor()
])
aug_training_data = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=aug_transform,
)

train_size = 54000
val_size   =  6000
indices = torch.randperm(
    len(training_data),
    generator=torch.Generator().manual_seed(SPLIT_SEED)
).tolist()
train_indices = indices[:train_size]
val_indices   = indices[train_size:]

train_subset     = Subset(training_data,     train_indices)
val_subset       = Subset(training_data,     val_indices)
aug_train_subset = Subset(aug_training_data, train_indices)

batch_size = 64
train_dataloader     = DataLoader(train_subset,     batch_size=batch_size, shuffle=True)
val_dataloader       = DataLoader(val_subset,       batch_size=batch_size)
aug_train_dataloader = DataLoader(aug_train_subset, batch_size=batch_size, shuffle=True)
test_dataloader      = DataLoader(test_data,        batch_size=batch_size)

print(f"Train: {len(train_subset)}  Val: {len(val_subset)}  Test: {len(test_data)}")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")

# --- 2. モデルの定義 ---
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 10)
        )
    def forward(self, x):
        x = self.flatten(x)
        return self.linear_relu_stack(x)

class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.cnn_stack(x)

class CNNModelWithDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.cnn_stack(x)

class CNNModelWithBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.cnn_stack(x)

class CNNModelWithBNDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.cnn_stack(x)

# アブレーション用：実験8に要素を1つずつ追加していく
# 実験8（CNN+BN+Dropout）をベースに以下の3要素の貢献を測る
#   A: モデルを深くする（Conv 2層→4層、フィルター倍増）
#   B: データ拡張
#   C: AdamW（weight_decay追加）

# 9a: Aのみ追加（深いモデル、他は実験8と同じ）
class DeepCNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),

            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )
    def forward(self, x):
        return self.cnn_stack(x)

# --- 3. 学習・評価関数 ---
loss_fn = nn.CrossEntropyLoss()

def train(dataloader, model, loss_fn, optimizer):
    model.train()
    total_loss = 0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    avg_loss = total_loss / len(dataloader)
    print(f"  Train loss: {avg_loss:.4f}", end="  |  ")

def evaluate(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    total_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            total_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    avg_loss = total_loss / num_batches
    acc = 100 * correct / size
    print(f"Val Accuracy: {acc:>0.1f}%  Val loss: {avg_loss:.4f}")
    return acc, avg_loss

def run_experiment(name, model, train_loader, val_loader, optimizer, epochs):
    print(f"\n===== {name} =====")
    acc_list, loss_list = [], []
    best_val_acc = 0
    best_state   = None

    for t in range(epochs):
        print(f"[Epoch {t+1:>2d}/{epochs}]", end=" ")
        train(train_loader, model, loss_fn, optimizer)
        acc, loss = evaluate(val_loader, model, loss_fn)
        acc_list.append(acc)
        loss_list.append(loss)

        if acc > best_val_acc:
            best_val_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"  → Best val acc: {best_val_acc:.1f}%")
    print("Done!")
    return acc_list, loss_list

# --- 4. 段階的改善実験（実験1〜8） ---
# 注: 実験1→2はepoch数とオプティマイザが同時に変わるため
#     厳密な1変数比較ではなく「参考値」として扱う
results = {}
models  = {}

torch.manual_seed(MODEL_SEED)
model_1 = NeuralNetwork().to(device)
opt_1 = torch.optim.SGD(model_1.parameters(), lr=1e-3)
results["1. Baseline(NN+SGD)"] = run_experiment("1. Baseline(NN+SGD)", model_1, train_dataloader, val_dataloader, opt_1, 5)
models["1. Baseline(NN+SGD)"] = model_1

# 注: 実験2はオプティマイザとepoch数の両方を変えているため
#     実験1との差は「Adam+epoch増」の複合効果
torch.manual_seed(MODEL_SEED)
model_2 = NeuralNetwork().to(device)
opt_2 = torch.optim.Adam(model_2.parameters(), lr=1e-3)
results["2. NN+Adam(epoch15)"] = run_experiment("2. NN+Adam(epoch15)", model_2, train_dataloader, val_dataloader, opt_2, 15)
models["2. NN+Adam(epoch15)"] = model_2

# 実験3以降は1変数ずつの比較（ベース: CNN+Adam+15epoch）
torch.manual_seed(MODEL_SEED)
model_3 = CNNModel().to(device)
opt_3 = torch.optim.Adam(model_3.parameters(), lr=1e-3)
results["3. CNN+Adam"] = run_experiment("3. CNN+Adam", model_3, train_dataloader, val_dataloader, opt_3, 15)
models["3. CNN+Adam"] = model_3

torch.manual_seed(MODEL_SEED)
model_4 = CNNModel().to(device)
opt_4 = torch.optim.Adam(model_4.parameters(), lr=1e-3)
results["4. CNN+Adam+Aug"] = run_experiment("4. CNN+Adam+Aug", model_4, aug_train_dataloader, val_dataloader, opt_4, 15)
models["4. CNN+Adam+Aug"] = model_4

torch.manual_seed(MODEL_SEED)
model_5 = CNNModel().to(device)
opt_5 = torch.optim.SGD(model_5.parameters(), lr=1e-3)
results["5. CNN+SGD"] = run_experiment("5. CNN+SGD", model_5, train_dataloader, val_dataloader, opt_5, 15)
models["5. CNN+SGD"] = model_5

torch.manual_seed(MODEL_SEED)
model_6 = CNNModelWithDropout().to(device)
opt_6 = torch.optim.Adam(model_6.parameters(), lr=1e-3)
results["6. CNN+Adam+Dropout"] = run_experiment("6. CNN+Adam+Dropout", model_6, train_dataloader, val_dataloader, opt_6, 15)
models["6. CNN+Adam+Dropout"] = model_6

torch.manual_seed(MODEL_SEED)
model_7 = CNNModelWithBN().to(device)
opt_7 = torch.optim.Adam(model_7.parameters(), lr=1e-3)
results["7. CNN+Adam+BN"] = run_experiment("7. CNN+Adam+BN", model_7, train_dataloader, val_dataloader, opt_7, 15)
models["7. CNN+Adam+BN"] = model_7

torch.manual_seed(MODEL_SEED)
model_8 = CNNModelWithBNDropout().to(device)
opt_8 = torch.optim.Adam(model_8.parameters(), lr=1e-3)
results["8. CNN+Adam+BN+Drop"] = run_experiment("8. CNN+Adam+BN+Drop", model_8, train_dataloader, val_dataloader, opt_8, 15)
models["8. CNN+Adam+BN+Drop"] = model_8

# --- 5. アブレーションスタディ（実験9a〜9d） ---
# ベース: 実験8（CNN+Adam+BN+Dropout）
# 追加要素: A=深いモデル, B=Augmentation, C=AdamW
# 1つずつ追加して各要素の貢献を測る

# 9a: +深いモデルのみ（B,C は実験8と同じ）
torch.manual_seed(MODEL_SEED)
model_9a = DeepCNNModel().to(device)
opt_9a = torch.optim.Adam(model_9a.parameters(), lr=1e-3)
results["9a. +DeepCNN"] = run_experiment("9a. +DeepCNN", model_9a, train_dataloader, val_dataloader, opt_9a, 15)
models["9a. +DeepCNN"] = model_9a

# 9b: +Augmentationのみ（A,C は実験8と同じ）
torch.manual_seed(MODEL_SEED)
model_9b = CNNModelWithBNDropout().to(device)
opt_9b = torch.optim.Adam(model_9b.parameters(), lr=1e-3)
results["9b. +Aug"] = run_experiment("9b. +Aug", model_9b, aug_train_dataloader, val_dataloader, opt_9b, 15)
models["9b. +Aug"] = model_9b

# 9c: +AdamWのみ（A,B は実験8と同じ）
torch.manual_seed(MODEL_SEED)
model_9c = CNNModelWithBNDropout().to(device)
opt_9c = torch.optim.AdamW(model_9c.parameters(), lr=1e-3, weight_decay=1e-4)
results["9c. +AdamW"] = run_experiment("9c. +AdamW", model_9c, train_dataloader, val_dataloader, opt_9c, 15)
models["9c. +AdamW"] = model_9c

# 9d: 全部盛り（A+B+C、epoch30）
torch.manual_seed(MODEL_SEED)
model_9d = DeepCNNModel().to(device)
opt_9d = torch.optim.AdamW(model_9d.parameters(), lr=1e-3, weight_decay=1e-4)
results["9d. DeepCNN+Aug+AdamW"] = run_experiment("9d. DeepCNN+Aug+AdamW", model_9d, aug_train_dataloader, val_dataloader, opt_9d, 30)
models["9d. DeepCNN+Aug+AdamW"] = model_9d

# --- 6. val精度が最高のモデルを選んで保存 ---
best_name  = max(results, key=lambda k: max(results[k][0]))
best_model = models[best_name]
best_val   = max(results[best_name][0])
torch.save(best_model.state_dict(), "cnn_model.pth")
print(f"\nBest model: {best_name}  (Val acc: {best_val:.1f}%)  → saved as cnn_model.pth")

# --- 7. テストデータによる最終評価（この1回だけ）---
print("\n========== 最終評価（テストデータ） ==========")
best_model.eval()
test_loss, correct = 0, 0
with torch.no_grad():
    for X, y in test_dataloader:
        X, y = X.to(device), y.to(device)
        pred = best_model(X)
        test_loss += loss_fn(pred, y).item()
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()
test_loss /= len(test_dataloader)
test_acc = 100 * correct / len(test_dataloader.dataset)
print(f"Test Accuracy: {test_acc:.1f}%  Test loss: {test_loss:.4f}")

# --- 8. グラフの描画（段階的改善とアブレーションを分けて表示）---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 段階的改善実験（1〜8）
exp_1to8 = {k: v for k, v in results.items() if k.startswith(("1.", "2.", "3.", "4.", "5.", "6.", "7.", "8."))}
for name, (acc, loss) in exp_1to8.items():
    axes[0, 0].plot(acc, label=name)
axes[0, 0].set_title("Progressive Improvement: Val Accuracy")
axes[0, 0].set_xlabel("Epochs")
axes[0, 0].set_ylabel("Accuracy (%)")
axes[0, 0].legend(fontsize=7)
axes[0, 0].grid(True)

for name, (acc, loss) in exp_1to8.items():
    axes[0, 1].plot(loss, label=name)
axes[0, 1].set_title("Progressive Improvement: Val Loss")
axes[0, 1].set_xlabel("Epochs")
axes[0, 1].set_ylabel("Loss")
axes[0, 1].legend(fontsize=7)
axes[0, 1].grid(True)

# アブレーションスタディ（8, 9a〜9d）
exp_ablation = {k: v for k, v in results.items() if k.startswith(("8.", "9a.", "9b.", "9c.", "9d."))}
for name, (acc, loss) in exp_ablation.items():
    axes[1, 0].plot(acc, label=name)
axes[1, 0].set_title("Ablation Study: Val Accuracy")
axes[1, 0].set_xlabel("Epochs")
axes[1, 0].set_ylabel("Accuracy (%)")
axes[1, 0].legend(fontsize=7)
axes[1, 0].grid(True)

for name, (acc, loss) in exp_ablation.items():
    axes[1, 1].plot(loss, label=name)
axes[1, 1].set_title("Ablation Study: Val Loss")
axes[1, 1].set_xlabel("Epochs")
axes[1, 1].set_ylabel("Loss")
axes[1, 1].legend(fontsize=7)
axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig("results.png")
plt.show()