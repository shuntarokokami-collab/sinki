import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchvision import transforms
import matplotlib.pyplot as plt

torch.manual_seed(42)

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

# --- 訓練データをtrain/valに分割（テストデータは触らない）---
train_size = 54000
val_size   =  6000
# 分割のインデックスも再現性のため固定
indices = torch.randperm(
    len(training_data),
    generator=torch.Generator().manual_seed(42)
).tolist()
train_indices = indices[:train_size]
val_indices   = indices[train_size:]

train_subset     = Subset(training_data,     train_indices)
val_subset       = Subset(training_data,     val_indices)   # valは拡張なし
aug_train_subset = Subset(aug_training_data, train_indices) # 同じindexで拡張あり

batch_size = 64
train_dataloader     = DataLoader(train_subset,     batch_size=batch_size, shuffle=True)
val_dataloader       = DataLoader(val_subset,       batch_size=batch_size)
aug_train_dataloader = DataLoader(aug_train_subset, batch_size=batch_size, shuffle=True)
test_dataloader      = DataLoader(test_data,        batch_size=batch_size)
# ↑ test_dataloaderは最後の1回だけ使う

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
# ==========================================
# 👇👇 ここに新しいクラスを追加！ 👇👇
class ImprovedCNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            # ... (中略、さっきの長いモデル定義) ...
            nn.Linear(256, 10)
        )
    def forward(self, x):
        return self.cnn_stack(x)
# 👆👆 ここまで 👆👆
# ==========================================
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
    """val/testどちらにも使える汎用評価関数"""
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
    """
    val_loaderで監視しながら学習し、
    val精度が最高だった瞬間のモデルをBest Checkpointとして保存する
    """
    print(f"\n===== {name} =====")
    acc_list, loss_list = [], []
    best_val_acc  = 0
    best_state    = None

    for t in range(epochs):
        print(f"[Epoch {t+1:>2d}/{epochs}]", end=" ")
        train(train_loader, model, loss_fn, optimizer)
        acc, loss = evaluate(val_loader, model, loss_fn)
        acc_list.append(acc)
        loss_list.append(loss)

        # val精度が更新されたらモデルの重みを保存
        if acc > best_val_acc:
            best_val_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # 学習終了後、best_stateをモデルに戻す
    model.load_state_dict(best_state)
    print(f"  → Best val acc: {best_val_acc:.1f}%")
    print("Done!")
    return acc_list, loss_list

# --- 4. 比較実験の実行（val_loaderで監視、テストデータは触らない）---
results = {}
models  = {}

model_1 = NeuralNetwork().to(device)
opt_1 = torch.optim.SGD(model_1.parameters(), lr=1e-3)
results["1. Baseline"] = run_experiment("1. Baseline", model_1, train_dataloader, val_dataloader, opt_1, 5)
models["1. Baseline"] = model_1

model_2 = NeuralNetwork().to(device)
opt_2 = torch.optim.Adam(model_2.parameters(), lr=1e-3)
results["2. Adam"] = run_experiment("2. Adam", model_2, train_dataloader, val_dataloader, opt_2, 15)
models["2. Adam"] = model_2

model_3 = CNNModel().to(device)
opt_3 = torch.optim.Adam(model_3.parameters(), lr=1e-3)
results["3. CNN"] = run_experiment("3. CNN", model_3, train_dataloader, val_dataloader, opt_3, 15)
models["3. CNN"] = model_3

model_4 = CNNModel().to(device)
opt_4 = torch.optim.Adam(model_4.parameters(), lr=1e-3)
results["4. Augmentation"] = run_experiment("4. Augmentation", model_4, aug_train_dataloader, val_dataloader, opt_4, 15)
models["4. Augmentation"] = model_4

model_5 = CNNModel().to(device)
opt_5 = torch.optim.SGD(model_5.parameters(), lr=1e-3)
results["5. CNN+SGD"] = run_experiment("5. CNN+SGD", model_5, train_dataloader, val_dataloader, opt_5, 15)
models["5. CNN+SGD"] = model_5

model_6 = CNNModelWithDropout().to(device)
opt_6 = torch.optim.Adam(model_6.parameters(), lr=1e-3)
results["6. CNN+Dropout"] = run_experiment("6. CNN+Dropout", model_6, train_dataloader, val_dataloader, opt_6, 15)
models["6. CNN+Dropout"] = model_6

model_7 = CNNModelWithBN().to(device)
opt_7 = torch.optim.Adam(model_7.parameters(), lr=1e-3)
results["7. CNN+BN"] = run_experiment("7. CNN+BN", model_7, train_dataloader, val_dataloader, opt_7, 15)
models["7. CNN+BN"] = model_7

model_8 = CNNModelWithBNDropout().to(device)
opt_8 = torch.optim.Adam(model_8.parameters(), lr=1e-3)
results["8. CNN+BN+Dropout"] = run_experiment("8. CNN+BN+Dropout", model_8, train_dataloader, val_dataloader, opt_8, 15)
models["8. CNN+BN+Dropout"] = model_8

# ==========================================
#  ここに実験9を追加！ 
model_9 = ImprovedCNNModel().to(device)
opt_9 = torch.optim.Adam(model_9.parameters(), lr=1e-3)
results["9. Improved CNN + Aug + BN + Drop"] = run_experiment("9. Improved CNN + Aug", model_9, aug_train_dataloader, val_dataloader, opt_9, 30)
models["9. Improved CNN + Aug + BN + Drop"] = model_9
#  ここまで 
# ==========================================
# --- 5. val精度が最高のモデルを選んで保存 ---
best_name = max(results, key=lambda k: max(results[k][0]))
best_model = models[best_name]
best_val   = max(results[best_name][0])
torch.save(best_model.state_dict(), "cnn_model.pth")
print(f"\nBest model: {best_name}  (Val acc: {best_val:.1f}%)  → saved as cnn_model.pth")

# --- 6. テストデータによる最終評価（この1回だけ）---
print("\n========== 最終評価（テストデータ） ==========")
best_model.eval()
size = len(test_dataloader.dataset)
num_batches = len(test_dataloader)
test_loss, correct = 0, 0
with torch.no_grad():
    for X, y in test_dataloader:
        X, y = X.to(device), y.to(device)
        pred = best_model(X)
        test_loss += loss_fn(pred, y).item()
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()
test_loss /= num_batches
test_acc = 100 * correct / size
print(f"Test Accuracy: {test_acc:.1f}%  Test loss: {test_loss:.4f}")

# --- 7. グラフの描画（valの推移）---
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for name, (acc, loss) in results.items():
    plt.plot(acc, label=name)
plt.title("Val Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
for name, (acc, loss) in results.items():
    plt.plot(loss, label=name)
plt.title("Val Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()