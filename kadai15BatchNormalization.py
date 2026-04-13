import torch
from torch import nn
from torch.utils.data import DataLoader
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

batch_size = 64

train_dataloader = DataLoader(training_data, batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)
aug_train_dataloader = DataLoader(aug_training_data, batch_size=batch_size)

for X, y in test_dataloader:
    print(f"Shape of X [N, C, H, W]: {X.shape}")
    print(f"Shape of y: {y.shape} {y.dtype}")
    break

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
        logits = self.linear_relu_stack(x)
        return logits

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

# [追加] BatchNormありのCNNモデル
class CNNModelWithBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),   # Conv直後に追加
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),   # ここにも追加
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.BatchNorm1d(128),  # 全結合層にはBatchNorm1d
            nn.ReLU(),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.cnn_stack(x)

# --- 3. 学習・テスト関数 ---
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

def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    acc_percent = 100 * correct
    print(f"Test Accuracy: {acc_percent:>0.1f}%  Test loss: {test_loss:.4f}")
    return acc_percent, test_loss

def run_experiment(name, model, train_loader, test_loader, optimizer, epochs):
    print(f"\n===== {name} =====")
    acc_list, loss_list = [], []
    for t in range(epochs):
        print(f"[Epoch {t+1:>2d}/{epochs}]", end=" ")
        train(train_loader, model, loss_fn, optimizer)
        acc, loss = test(test_loader, model, loss_fn)
        acc_list.append(acc)
        loss_list.append(loss)
    print("Done!")
    return acc_list, loss_list

# --- 4. 比較実験の実行 ---
results = {}

model_1 = NeuralNetwork().to(device)
opt_1 = torch.optim.SGD(model_1.parameters(), lr=1e-3)
results["1. Baseline"] = run_experiment("1. Baseline", model_1, train_dataloader, test_dataloader, opt_1, 5)

model_2 = NeuralNetwork().to(device)
opt_2 = torch.optim.Adam(model_2.parameters(), lr=1e-3)
results["2. Adam"] = run_experiment("2. Adam", model_2, train_dataloader, test_dataloader, opt_2, 15)

model_3 = CNNModel().to(device)
opt_3 = torch.optim.Adam(model_3.parameters(), lr=1e-3)
results["3. CNN"] = run_experiment("3. CNN", model_3, train_dataloader, test_dataloader, opt_3, 15)

model_4 = CNNModel().to(device)
opt_4 = torch.optim.Adam(model_4.parameters(), lr=1e-3)
results["4. Augmentation"] = run_experiment("4. Augmentation", model_4, aug_train_dataloader, test_dataloader, opt_4, 15)

model_5 = CNNModel().to(device)
opt_5 = torch.optim.SGD(model_5.parameters(), lr=1e-3)
results["5. CNN+SGD"] = run_experiment("5. CNN+SGD", model_5, train_dataloader, test_dataloader, opt_5, 15)

model_6 = CNNModelWithDropout().to(device)
opt_6 = torch.optim.Adam(model_6.parameters(), lr=1e-3)
results["6. CNN+Dropout"] = run_experiment("6. CNN+Dropout", model_6, train_dataloader, test_dataloader, opt_6, 15)

# [追加] 【実験7: CNN + BatchNorm + Adam】BatchNormの効果検証
model_7 = CNNModelWithBN().to(device)
opt_7 = torch.optim.Adam(model_7.parameters(), lr=1e-3)
results["7. CNN+BN"] = run_experiment("7. CNN+BN", model_7, train_dataloader, test_dataloader, opt_7, 15)

# --- 5. 一番良かったモデル(model_4)を保存してテスト ---
torch.save(model_4.state_dict(), "cnn_model.pth")
print("\nSaved Best Model State to cnn_model.pth")

classes = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
model_4.eval()
x, y = test_data[0][0], test_data[0][1]
with torch.no_grad():
    x = x.unsqueeze(0).to(device)
    pred = model_4(x)
    predicted, actual = classes[pred[0].argmax(0)], classes[y]
    print(f'Predicted: "{predicted}", Actual: "{actual}"')

# --- 6. グラフの描画 ---
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for name, (acc, loss) in results.items():
    plt.plot(acc, label=name)
plt.title("Test Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
for name, (acc, loss) in results.items():
    plt.plot(loss, label=name)
plt.title("Test Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()