import os
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np

# ===== 新規追加モジュール =====
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
# ==============================

# --- seedの設計 ---
SPLIT_SEED = 42
EVAL_SEEDS = [42, 123, 777] # 評価の信頼性を高めるため3シードで実験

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

# ===== 追加実験用のデータ拡張定義 =====
# 1. 左右反転のみ
flip_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor()
])
# 2. 平行移動（Crop）のみ：28x28の周りに2pxの黒枠を足し、ランダムに28x28で切り取る
crop_transform = transforms.Compose([
    transforms.RandomCrop(28, padding=2),
    transforms.ToTensor()
])

flip_training_data = datasets.FashionMNIST(root="data", train=True, download=True, transform=flip_transform)
crop_training_data = datasets.FashionMNIST(root="data", train=True, download=True, transform=crop_transform)
# ======================================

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

# ===== 追加実験用のサブセット作成 =====
flip_train_subset = Subset(flip_training_data, train_indices)
crop_train_subset = Subset(crop_training_data, train_indices)
# ======================================

batch_size = 64
train_dataloader     = DataLoader(train_subset,     batch_size=batch_size, shuffle=True)
val_dataloader       = DataLoader(val_subset,       batch_size=batch_size)
aug_train_dataloader = DataLoader(aug_train_subset, batch_size=batch_size, shuffle=True)
test_dataloader      = DataLoader(test_data,        batch_size=batch_size)

# ===== 追加実験用のDataLoader作成 =====
flip_train_dataloader = DataLoader(flip_train_subset, batch_size=batch_size, shuffle=True)
crop_train_dataloader = DataLoader(crop_train_subset, batch_size=batch_size, shuffle=True)
# ======================================

print(f"Train: {len(train_subset)}  Val: {len(val_subset)}  Test: {len(test_data)}")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")

# --- 2. モデルの定義（1〜8用） ---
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

# =========================================================
# モデルの定義（9：厳密なアーキテクチャ・アブレーション用）
# =========================================================
class DeepCNNModel_Full(nn.Module):
    """【基準】 深い(4層) ＋ 広い(最大64ch) ＋ 大きいFC(256)"""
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

class DeepCNNModel_Shallow(nn.Module):
    """【Ablation: -深さ】 浅い(2層) ＋ 広い(最大64ch) ＋ 大きいFC(256)"""
    def __init__(self):
        super().__init__()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 10)
        )
    def forward(self, x):
        return self.cnn_stack(x)

class DeepCNNModel_Narrow(nn.Module):
    """【Ablation: -幅】 深い(4層) ＋ 狭い(最大32ch) ＋ 大きいFC(256)"""
    def __init__(self):
        super().__init__()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 10)
        )
    def forward(self, x):
        return self.cnn_stack(x)

class DeepCNNModel_SmallFC(nn.Module):
    """【Ablation: -FC】 深い(4層) ＋ 広い(最大64ch) ＋ 小さいFC(128)"""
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
            nn.Linear(64 * 7 * 7, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 10)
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
    return total_loss / len(dataloader)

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
    return 100 * correct / size, total_loss / num_batches

# 複数シードを実行し、平均カーブとベストモデルを返す統合関数
def run_multi_seed_experiment(name, model_class, train_loader, val_loader, opt_class, opt_kwargs, epochs):
    print(f"\n===== Experiment: {name} =====")
    
    # フォルダ名に使えない文字を置換してログディレクトリ名を作成
    safe_name = name.replace(" ", "_").replace(":", "").replace("+", "_")
    
    all_val_acc_curves = []
    all_val_loss_curves = []
    best_accs_per_seed = []
    
    overall_best_acc = 0
    overall_best_state = None

    for seed in EVAL_SEEDS:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            
        model = model_class().to(device)
        optimizer = opt_class(model.parameters(), **opt_kwargs)
        
        log_dir = os.path.join("runs", safe_name, f"seed_{seed}")
        writer = SummaryWriter(log_dir=log_dir)
        
        seed_val_acc_list = []
        seed_val_loss_list = []
        best_seed_acc = 0
        
        pbar = tqdm(range(epochs), desc=f"  [Seed {seed}]", leave=True)
        
        for t in pbar:
            train_loss = train(train_loader, model, loss_fn, optimizer)
            val_acc, val_loss = evaluate(val_loader, model, loss_fn)
            
            writer.add_scalar("Loss/Train", train_loss, t)
            writer.add_scalar("Loss/Validation", val_loss, t)
            writer.add_scalar("Accuracy/Validation", val_acc, t)
            
            pbar.set_postfix({"TrainL": f"{train_loss:.4f}", "ValL": f"{val_loss:.4f}", "ValAcc": f"{val_acc:.1f}%"})
            
            seed_val_acc_list.append(val_acc)
            seed_val_loss_list.append(val_loss)
            
            if val_acc > best_seed_acc:
                best_seed_acc = val_acc
            if val_acc > overall_best_acc:
                overall_best_acc = val_acc
                overall_best_state = {k: v.clone() for k, v in model.state_dict().items()}
                
        writer.close()
        best_accs_per_seed.append(best_seed_acc)
        print(f"  → Best Val Acc for Seed {seed}: {best_seed_acc:.1f}%")
        
        all_val_acc_curves.append(seed_val_acc_list)
        all_val_loss_curves.append(seed_val_loss_list)

    mean_acc_curve = np.mean(all_val_acc_curves, axis=0)
    mean_loss_curve = np.mean(all_val_loss_curves, axis=0)
    mean_best_acc = np.mean(best_accs_per_seed)
    std_best_acc = np.std(best_accs_per_seed)
    
    print(f"  >>> [Summary] {name}: {mean_best_acc:.2f}% ± {std_best_acc:.2f}%")
    
    best_model = model_class().to(device)
    best_model.load_state_dict(overall_best_state)
    
    return {
        "mean_acc_curve": mean_acc_curve, "mean_loss_curve": mean_loss_curve,
        "best_model": best_model, "mean_best_acc": mean_best_acc, "std_best_acc": std_best_acc
    }

# --- 4. 段階的改善実験（実験1〜8） ---
results = {}

results["1. Baseline(NN+SGD)"] = run_multi_seed_experiment("1. Baseline(NN+SGD)", NeuralNetwork, train_dataloader, val_dataloader, torch.optim.SGD, {"lr": 1e-3}, 15)
results["2. NN+Adam(epoch15)"] = run_multi_seed_experiment("2. NN+Adam(epoch15)", NeuralNetwork, train_dataloader, val_dataloader, torch.optim.Adam, {"lr": 1e-3}, 15)
results["3. CNN+Adam"] = run_multi_seed_experiment("3. CNN+Adam", CNNModel, train_dataloader, val_dataloader, torch.optim.Adam, {"lr": 1e-3}, 15)
results["4. CNN+Adam+Aug"] = run_multi_seed_experiment("4. CNN+Adam+Aug", CNNModel, aug_train_dataloader, val_dataloader, torch.optim.Adam, {"lr": 1e-3}, 15)
results["5. CNN+SGD"] = run_multi_seed_experiment("5. CNN+SGD", CNNModel, train_dataloader, val_dataloader, torch.optim.SGD, {"lr": 1e-3}, 15)
results["6. CNN+Adam+Dropout"] = run_multi_seed_experiment("6. CNN+Adam+Dropout", CNNModelWithDropout, train_dataloader, val_dataloader, torch.optim.Adam, {"lr": 1e-3}, 15)
results["7. CNN+Adam+BN"] = run_multi_seed_experiment("7. CNN+Adam+BN", CNNModelWithBN, train_dataloader, val_dataloader, torch.optim.Adam, {"lr": 1e-3}, 15)
results["8. CNN+Adam+BN+Drop"] = run_multi_seed_experiment("8. CNN+Adam+BN+Drop", CNNModelWithBNDropout, train_dataloader, val_dataloader, torch.optim.Adam, {"lr": 1e-3}, 15)


# --- 5. 真のアブレーションスタディ（実験9：アーキテクチャ＋その他の要素） ---
ABLATION_EPOCHS = 30

# [Base] 全部盛り（4層・最大64ch・256FC + Aug + AdamW）
results["9_Base: Full_Model"] = run_multi_seed_experiment(
    "9_Base: Full_Model", DeepCNNModel_Full, aug_train_dataloader, val_dataloader, torch.optim.AdamW, {"lr": 1e-3, "weight_decay": 1e-4}, ABLATION_EPOCHS)

# [Ablation: アーキテクチャ要素]
results["9a_Ablation: -Depth (Shallow)"] = run_multi_seed_experiment(
    "9a_Ablation: -Depth (Shallow)", DeepCNNModel_Shallow, aug_train_dataloader, val_dataloader, torch.optim.AdamW, {"lr": 1e-3, "weight_decay": 1e-4}, ABLATION_EPOCHS)

results["9b_Ablation: -Width (Narrow)"] = run_multi_seed_experiment(
    "9b_Ablation: -Width (Narrow)", DeepCNNModel_Narrow, aug_train_dataloader, val_dataloader, torch.optim.AdamW, {"lr": 1e-3, "weight_decay": 1e-4}, ABLATION_EPOCHS)

results["9c_Ablation: -FC_Size (SmallFC)"] = run_multi_seed_experiment(
    "9c_Ablation: -FC_Size (SmallFC)", DeepCNNModel_SmallFC, aug_train_dataloader, val_dataloader, torch.optim.AdamW, {"lr": 1e-3, "weight_decay": 1e-4}, ABLATION_EPOCHS)

# [Ablation: その他の要素]
results["9d_Ablation: -Augmentation"] = run_multi_seed_experiment(
    "9d_Ablation: -Augmentation", DeepCNNModel_Full, train_dataloader, val_dataloader, torch.optim.AdamW, {"lr": 1e-3, "weight_decay": 1e-4}, ABLATION_EPOCHS)

results["9e_Ablation: -AdamW (use Adam)"] = run_multi_seed_experiment(
    "9e_Ablation: -AdamW (use Adam)", DeepCNNModel_Full, aug_train_dataloader, val_dataloader, torch.optim.Adam, {"lr": 1e-3}, ABLATION_EPOCHS)

# =======================================================
# --- 5.5 真のデータ拡張アブレーション（実験10） ---
# =======================================================
results["10a_Aug_Ablation: Flip Only"] = run_multi_seed_experiment(
    "10a_Aug_Ablation: Flip Only", DeepCNNModel_Full, flip_train_dataloader, val_dataloader, torch.optim.AdamW, {"lr": 1e-3, "weight_decay": 1e-4}, ABLATION_EPOCHS)

results["10b_Aug_Ablation: Crop Only"] = run_multi_seed_experiment(
    "10b_Aug_Ablation: Crop Only", DeepCNNModel_Full, crop_train_dataloader, val_dataloader, torch.optim.AdamW, {"lr": 1e-3, "weight_decay": 1e-4}, ABLATION_EPOCHS)


# --- 6. 全体を通したベストモデルの選択と保存 ---
best_exp_name = max(results, key=lambda k: results[k]["mean_best_acc"])
final_best_model = results[best_exp_name]["best_model"]
torch.save(final_best_model.state_dict(), "cnn_model.pth")
print(f"\n=========================================")
print(f"Overall Best Model: {best_exp_name}")
print(f"  → saved as cnn_model.pth")
print(f"=========================================")

# --- 7. テストデータによる最終評価 ---
print("\n========== 最終評価（テストデータ） ==========")
final_best_model.eval()
test_loss, correct = 0, 0
with torch.no_grad():
    for X, y in test_dataloader:
        X, y = X.to(device), y.to(device)
        pred = final_best_model(X)
        test_loss += loss_fn(pred, y).item()
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()
test_loss /= len(test_dataloader)
test_acc = 100 * correct / len(test_dataloader.dataset)
print(f"Test Accuracy: {test_acc:.1f}%  Test loss: {test_loss:.4f}")

# --- 8. 最終結果のサマリー出力 ---
print("\n========== 実験結果サマリー (3シード平均) ==========")
for name, res in results.items():
    print(f"{name:<35}: {res['mean_best_acc']:.2f}% ± {res['std_best_acc']:.2f}%")

# --- 9. グラフの描画（平均学習曲線の表示） ---
# グラフを3行2列に変更し、縦幅を広げる
fig, axes = plt.subplots(3, 2, figsize=(14, 15))

# [1段目] 段階的改善実験（1〜8）
exp_1to8 = {k: v for k, v in results.items() if k.startswith(("1.", "2.", "3.", "4.", "5.", "6.", "7.", "8."))}
for name, res in exp_1to8.items():
    axes[0, 0].plot(res["mean_acc_curve"], label=name)
axes[0, 0].set_title("Progressive Improvement: Mean Val Accuracy")
axes[0, 0].set_xlabel("Epochs")
axes[0, 0].set_ylabel("Accuracy (%)")
axes[0, 0].legend(fontsize=7)
axes[0, 0].grid(True)

for name, res in exp_1to8.items():
    axes[0, 1].plot(res["mean_loss_curve"], label=name)
axes[0, 1].set_title("Progressive Improvement: Mean Val Loss")
axes[0, 1].set_xlabel("Epochs")
axes[0, 1].set_ylabel("Loss")
axes[0, 1].legend(fontsize=7)
axes[0, 1].grid(True)

# [2段目] アブレーションスタディ（アーキテクチャ等 9_Base, 9a〜9e）
# 9d(Augなし)は下のグラフへ移動するため除外
exp_ablation = {k: v for k, v in results.items() if k.startswith(("9_Base", "9a_", "9b_", "9c_", "9e_"))}
for name, res in exp_ablation.items():
    linewidth = 2.5 if "9_Base" in name else 1.0
    axes[1, 0].plot(res["mean_acc_curve"], label=name, linewidth=linewidth)
axes[1, 0].set_title("Strict Ablation Study: Mean Val Accuracy")
axes[1, 0].set_xlabel("Epochs")
axes[1, 0].set_ylabel("Accuracy (%)")
axes[1, 0].legend(fontsize=8)
axes[1, 0].grid(True)

for name, res in exp_ablation.items():
    linewidth = 2.5 if "9_Base" in name else 1.0
    axes[1, 1].plot(res["mean_loss_curve"], label=name, linewidth=linewidth)
axes[1, 1].set_title("Strict Ablation Study: Mean Val Loss")
axes[1, 1].set_xlabel("Epochs")
axes[1, 1].set_ylabel("Loss")
axes[1, 1].legend(fontsize=8)
axes[1, 1].grid(True)

# [3段目] データ拡張の真のアブレーション (9_Base, 9d, 10a, 10b)
exp_aug = {k: v for k, v in results.items() if k.startswith(("9_Base", "9d_", "10a_", "10b_"))}
for name, res in exp_aug.items():
    # 比較しやすいように線の太さを調整
    linewidth = 2.0 if "9d_" in name else 1.0
    axes[2, 0].plot(res["mean_acc_curve"], label=name, linewidth=linewidth)
axes[2, 0].set_title("Data Augmentation Ablation: Mean Val Accuracy")
axes[2, 0].set_xlabel("Epochs")
axes[2, 0].set_ylabel("Accuracy (%)")
axes[2, 0].legend(fontsize=8)
axes[2, 0].grid(True)

for name, res in exp_aug.items():
    linewidth = 2.0 if "9d_" in name else 1.0
    axes[2, 1].plot(res["mean_loss_curve"], label=name, linewidth=linewidth)
axes[2, 1].set_title("Data Augmentation Ablation: Mean Val Loss")
axes[2, 1].set_xlabel("Epochs")
axes[2, 1].set_ylabel("Loss")
axes[2, 1].legend(fontsize=8)
axes[2, 1].grid(True)

plt.tight_layout()

# ここで好きなファイル名に変更します。
# 例として "final_experiment_results.png" にしています。
save_path = "final_experiment_results.png" 

# dpiを指定して高画質にし、bbox_inchesで余白を自動調整して保存
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"グラフを {save_path} に保存しました！") # ターミナルで保存完了を確認できるようにする

plt.show()