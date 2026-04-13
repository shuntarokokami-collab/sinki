import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchvision import transforms # [追加] データ拡張用
import matplotlib.pyplot as plt    # [追加] グラフ描画用

# ==========================================
# 乱数のタネを固定して、毎回同じ条件でスタートさせる
torch.manual_seed(42)
# ==========================================

# --- 1. データの準備 ---
# 通常のデータ（元コードのまま）
training_data = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=ToTensor(),
)
test_data = datasets.FashionMNIST(
    root="data", train=False, download=True, transform=ToTensor(),
)

# [追加] データ拡張ありの訓練データ（ステップ4で使用）
aug_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor()
])
aug_training_data = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=aug_transform,
)

batch_size = 64

# Dataloaderの作成
train_dataloader = DataLoader(training_data, batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)
aug_train_dataloader = DataLoader(aug_training_data, batch_size=batch_size) # [追加]

for X, y in test_dataloader:
    print(f"Shape of X [N, C, H, W]: {X.shape}")
    print(f"Shape of y: {y.shape} {y.dtype}")
    break

# デバイスの設定（元コードの修正版）
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")

# --- 2. モデルの定義 ---
# 元のモデル（ベースライン用）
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

# [追加] 新しいモデル（CNN用）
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

# --- 3. 学習・テスト関数 ---
loss_fn = nn.CrossEntropyLoss()

# train関数は元コードと【完全に同一】です
def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

# test関数は、最後に「結果を返す(return)」処理だけ追加しました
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
    print(f"Test Error: \n Accuracy: {acc_percent:>0.1f}%, Avg loss: {test_loss:>8f} \n")
    return acc_percent, test_loss # [変更] グラフ用に数値を返す

# [追加] 元コードの「for t in range(epochs):」のループ部分をまとめた実行係
def run_experiment(name, model, train_loader, test_loader, optimizer, epochs):
    print(f"\n================ {name} ================")
    acc_list, loss_list = [], []
    for t in range(epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        train(train_loader, model, loss_fn, optimizer)
        acc, loss = test(test_loader, model, loss_fn)
        acc_list.append(acc)   # 点数をメモ
        loss_list.append(loss) # Lossをメモ
    print("Done!")
    return acc_list, loss_list

# --- 4. 比較実験の実行 ---
# 結果を保存する辞書
results = {}

# 【実験1: ベースライン】(元コードの設定)
model_1 = NeuralNetwork().to(device)
opt_1 = torch.optim.SGD(model_1.parameters(), lr=1e-3)
results["1. Baseline"] = run_experiment("1. Baseline", model_1, train_dataloader, test_dataloader, opt_1, 5)

# 【実験2: Adam + Epoch15】
model_2 = NeuralNetwork().to(device)
opt_2 = torch.optim.Adam(model_2.parameters(), lr=1e-3)
results["2. Adam"] = run_experiment("2. Adam", model_2, train_dataloader, test_dataloader, opt_2, 15)

# 【実験3: CNN + Adam + Epoch15】
model_3 = CNNModel().to(device)
opt_3 = torch.optim.Adam(model_3.parameters(), lr=1e-3)
results["3. CNN"] = run_experiment("3. CNN", model_3, train_dataloader, test_dataloader, opt_3, 15)

# 【実験4: 拡張データ + CNN + Adam + Epoch15】
model_4 = CNNModel().to(device)
opt_4 = torch.optim.Adam(model_4.parameters(), lr=1e-3)
results["4. Augmentation"] = run_experiment("4. Augmentation", model_4, aug_train_dataloader, test_dataloader, opt_4, 15)


# --- 5. 一番良かったモデル(model_4)を保存してテスト ---
# [変更] 元コードの最後にある保存処理を、一番強いモデルに対して行います
torch.save(model_4.state_dict(), "cnn_model.pth")
print("Saved Best Model State to cnn_model.pth")

classes = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
model_4.eval()
x, y = test_data[0][0], test_data[0][1]
with torch.no_grad():
    x = x.unsqueeze(0) # [追加] 画像を「1枚だけの束」という箱に包み直す！
    x = x.to(device)
    pred = model_4(x)
    predicted, actual = classes[pred[0].argmax(0)], classes[y]
    print(f'Predicted: "{predicted}", Actual: "{actual}"')


# --- 6. グラフの描画 ---
# [追加] 実験結果をグラフにします
plt.figure(figsize=(12, 5))

# 精度(Accuracy)のグラフ
plt.subplot(1, 2, 1)
for name, (acc, loss) in results.items():
    plt.plot(acc, label=name)
plt.title("Test Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

# 損失(Loss)のグラフ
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