import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import japanize_matplotlib # 日本語フォント用

# ===== ここから下を変更しました =====
classes = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

test_data = datasets.FashionMNIST(
    root="data", train=False, download=True, transform=transforms.ToTensor()
)
test_dataloader = DataLoader(test_data, batch_size=64)

device = "cuda" if torch.cuda.is_available() else "cpu"

# 最終ベストモデル（9d）の本来のアーキテクチャに書き換え
class DeepCNNModel_Full(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 10)
        )
    def forward(self, x):
        return self.cnn_stack(x)

# モデルのインスタンス化と重みの読み込み
model = DeepCNNModel_Full().to(device)
model.load_state_dict(torch.load("cnn_model.pth", map_location=device))
# ====================================

# ここから下はそのままコピペでOK
model.eval()
all_preds, all_labels = [], []

print("テストデータの答え合わせ中...")
with torch.no_grad():
    for X, y in test_dataloader:
        preds = model(X.to(device)).argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y.numpy())

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=classes, yticklabels=classes)
plt.xlabel('AIの予測 (Predicted)')
plt.ylabel('実際の正解 (Actual)')
plt.title('最終モデルの混同行列 (Confusion Matrix)')
plt.tight_layout()
plt.savefig("final_confusion_matrix.png") # 名前をわかりやすく変更
print("final_confusion_matrix.png として保存しました！")