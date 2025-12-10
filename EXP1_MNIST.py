import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from matplotlib import rcParams
from typing import Dict, List, Tuple, Optional


# ---------------------------
# 全局配置
# ---------------------------
def set_seed(seed: int = 123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()  # 固定初始种子

rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']
rcParams['font.size'] = 12
rcParams['axes.linewidth'] = 1.5
rcParams['lines.linewidth'] = 2.0
rcParams['legend.fontsize'] = 10
rcParams['xtick.direction'] = 'in'
rcParams['ytick.direction'] = 'in'
rcParams['xtick.major.size'] = 5
rcParams['ytick.major.size'] = 5
rcParams['xtick.major.width'] = 1.5
rcParams['ytick.major.width'] = 1.5


# ---------------------------
# 1. 数据加载（仅MNIST）
# ---------------------------
def get_mnist_dataloaders(batch_size: int = 64) -> Tuple[DataLoader, DataLoader]:
    """仅加载MNIST数据集，归一化到[0,1]，无数据增强"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST官方均值/标准差
    ])
    train_dataset = datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=min(os.cpu_count(), 4), pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=min(os.cpu_count(), 4), pin_memory=True
    )
    return train_loader, test_loader


# ---------------------------
# 2. 模型定义（仅MNIST）
# ---------------------------
class MNISTModel(nn.Module):
    """MNIST模型：2×(Conv+ReLU+MaxPool) + 2×FC"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)  # 1→32通道
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)  # 32→64通道
        self.fc1 = nn.Linear(7 * 7 * 64, 256)  # 池化后尺寸：28→14→7
        self.fc2 = nn.Linear(256, 10)  # 10分类

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, kernel_size=2, stride=2)  # 28→14
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2, stride=2)  # 14→7
        x = x.flatten(start_dim=1)  # 展平：(batch, 7*7*64)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def get_mnist_model(device: torch.device) -> nn.Module:
    """返回MNIST模型并移至指定设备"""
    return MNISTModel().to(device)


# ---------------------------
# 3. 优化器定义
# ---------------------------
class SPMSGDOptimizer(optim.Optimizer):
    """SP-M-SGD：硬筛选+每epoch增长阈值+动量更新"""

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.9,
                 lambda0: float = 2.5, alpha: float = 0.05, weight_decay: float = 1e-4):
        # 参数合法性校验
        if lr <= 0:
            raise ValueError(f"Invalid lr: {lr} (must >0)")
        if not (0 <= momentum < 1):
            raise ValueError(f"Invalid momentum: {momentum} (must ∈ [0,1))")
        if lambda0 <= 0:
            raise ValueError(f"Invalid λ₀: {lambda0} (must >0)")
        if alpha <= 0:
            raise ValueError(f"Invalid α: {alpha} (must >0)")

        defaults = dict(
            lr=lr, momentum=momentum, lambda0=lambda0,
            alpha=alpha, weight_decay=weight_decay
        )
        super().__init__(params, defaults)

        # 初始化动量缓存和自步阈值
        for group in self.param_groups:
            group['lambda_t'] = group['lambda0']  # 当前阈值（每epoch增长）
            for p in group['params']:
                self.state[p]['momentum_buffer'] = torch.zeros_like(p.data, device=p.device)

    @torch.no_grad()
    def step(self) -> None:
        """动量更新+参数更新"""
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue

                # 权重衰减
                if weight_decay != 0:
                    p.grad.add_(p.data, alpha=weight_decay)

                # 动量累积（公式：v_t = γ*v_{t-1} + g_t）
                momentum_buffer = self.state[p]['momentum_buffer']
                momentum_buffer.mul_(momentum).add_(p.grad)

                # 参数更新（公式：θ_{t+1} = θ_t - lr*v_t）
                p.data.add_(momentum_buffer, alpha=-lr)


def get_optimizer(model: nn.Module, optimizer_name: str, device: torch.device) -> optim.Optimizer:
    """获取优化器"""
    # 统一参数：λ₀=2.5，α=0.05，γ=0.9，lr=0.01，weight_decay=1e-4
    lambda0 = 2.5
    alpha = 0.05
    lr = 0.01
    momentum = 0.9
    weight_decay = 1e-4

    if optimizer_name == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, momentum=0., weight_decay=weight_decay)
    elif optimizer_name == 'sgdm':
        return optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    elif optimizer_name == 'adam':
        return optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    elif optimizer_name == 'rmsprop':
        return optim.RMSprop(model.parameters(), lr=lr, alpha=0.99, eps=1e-8, weight_decay=weight_decay)
    elif optimizer_name == 'spl-sgd':
        # SPL-SGD与SP-M-SGD参数完全一致
        return SPMSGDOptimizer(
            model.parameters(), lr=lr, momentum=0.,
            lambda0=lambda0, alpha=alpha, weight_decay=weight_decay
        )
    elif optimizer_name == 'sp-m-sgd':
        # 核心优化器：SP-M-SGD
        return SPMSGDOptimizer(
            model.parameters(), lr=lr, momentum=momentum,
            lambda0=lambda0, alpha=alpha, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")


# ---------------------------
# 4. 训练/评估函数
# ---------------------------
def train_one_epoch(
        model: nn.Module,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        device: torch.device
) -> Tuple[float, float, float, float]:
    """训练一个epoch：硬筛选+指标统计"""
    model.train()
    total_monitoring_loss = 0.0  # 监控损失：所有样本
    correct = 0
    total = 0
    grad_var = 0.0
    valid_steps = 0  # 有效梯度步数
    total_selection_ratio = 0.0  # 选中比例：所有batch平均
    num_batches = len(train_loader)

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()

        if isinstance(optimizer, SPMSGDOptimizer):
            # 1. 无梯度前向→计算所有样本损失
            with torch.no_grad():
                output_no_grad = model(data)
                loss_per_sample = F.cross_entropy(output_no_grad, target, reduction='none')

            # 2. 硬筛选：仅保留损失≤λ_t的样本
            lambda_t = optimizer.param_groups[0]['lambda_t']
            mask = loss_per_sample <= lambda_t
            selection_ratio = mask.float().mean().item()  # 当前batch选中比例
            total_selection_ratio += selection_ratio

            if not mask.any():
                # 无样本选中→跳过
                total_monitoring_loss += loss_per_sample.sum().item()
                continue

            # 3. 仅对选中样本反向传播
            selected_data = data[mask]
            selected_target = target[mask]
            output = model(selected_data)
            batch_loss = criterion(output, selected_target)
            batch_loss.backward()

            # 4. 统计指标
            with torch.no_grad():
                total_monitoring_loss += loss_per_sample.sum().item()
                pred = output_no_grad.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += data.size(0)
        else:
            # 普通优化器→正常前向/反向
            output = model(data)
            batch_loss = criterion(output, target)
            batch_loss.backward()

            # 统计指标
            total_monitoring_loss += batch_loss.item() * data.size(0)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += data.size(0)
            total_selection_ratio += 1.0  # 普通优化器选中所有样本

        # 优化器更新
        optimizer.step()

        # 梯度方差统计
        if not isinstance(optimizer, SPMSGDOptimizer) or mask.any():
            grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm += p.grad.norm().item() ** 2
            grad_var += grad_norm ** 0.5
            valid_steps += 1

    # 计算epoch级指标
    avg_monitoring_loss = total_monitoring_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    avg_grad_var = grad_var / valid_steps if valid_steps > 0 else 0.0
    avg_selection_ratio = total_selection_ratio / num_batches if num_batches > 0 else 0.0

    return avg_monitoring_loss, accuracy, avg_grad_var, avg_selection_ratio


@torch.no_grad()
def evaluate(
        model: nn.Module,
        test_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device
) -> Tuple[float, float]:
    """评估模型"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        total_loss += criterion(output, target).item() * data.size(0)
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += data.size(0)
    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def train_model(
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        num_epochs: int,
        device: torch.device,
        log_interval: int = 10
) -> Dict[str, List[float]]:
    """完整训练流程：每epoch增长阈值"""
    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': [],
        'grad_var': [], 'generalization_gap': [],
        'selection_ratio': []  # 自步学习指标
    }

    for epoch in range(num_epochs):
        # 训练一个epoch
        train_loss, train_acc, grad_var, selection_ratio = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        # 每epoch增长阈值（核心逻辑：λ_t = λ_{t-1} + α）
        if isinstance(optimizer, SPMSGDOptimizer):
            optimizer.param_groups[0]['lambda_t'] += optimizer.param_groups[0]['alpha']

        # 评估
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        # 泛化Gap
        generalization_gap = train_acc - test_acc

        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        history['grad_var'].append(grad_var)
        history['generalization_gap'].append(generalization_gap)
        history['selection_ratio'].append(selection_ratio)

        # 打印日志
        if (epoch + 1) % log_interval == 0:
            print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
            print(f"Grad Var: {grad_var:.4f} | Gen Gap: {generalization_gap:.4f}")
            if isinstance(optimizer, SPMSGDOptimizer):
                print(f"Selection Ratio: {selection_ratio:.2%} | Lambda: {optimizer.param_groups[0]['lambda_t']:.2f}")
            print("-" * 80)

    return history


# ---------------------------
# 5. 实验主函数
# ---------------------------
def run_experiment(
        optimizer_name: str,
        num_epochs: int,
        batch_size: int = 64,
        seed: int = 123
) -> Dict[str, List[float]]:
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # 加载MNIST数据
    train_loader, test_loader = get_mnist_dataloaders(batch_size)

    model = get_mnist_model(device)

    # 初始化优化器
    optimizer = get_optimizer(model, optimizer_name, device)

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 训练
    print(f"\nStart training {optimizer_name} on MNIST...")
    history = train_model(
        model, train_loader, test_loader, optimizer, criterion,
        num_epochs, device, log_interval=10
    )

    return history


def run_multiple_seeds(
        optimizer_name: str,
        num_epochs: int,
        batch_size: int = 64,
        seeds: List[int] = [123, 456, 789]
) -> Dict[str, List[float]]:
    """多种子实验（结果取均值±标准差，统计显著性）"""
    all_histories = []
    for seed in seeds:
        print(f"\n--- Running seed {seed} ---")
        history = run_experiment(optimizer_name, num_epochs, batch_size, seed)
        all_histories.append(history)

    # 计算均值+标准差
    avg_history = {}
    for key in all_histories[0].keys():
        avg_history[key] = np.mean([h[key] for h in all_histories], axis=0)
        avg_history[f'{key}_std'] = np.std([h[key] for h in all_histories], axis=0)

    return avg_history


# ---------------------------
# 6. 图表生成
# ---------------------------
def plot_training_curves(
        histories: Dict[str, Dict[str, List[float]]],
        save_path: str = './figures'
) -> None:
    """生成训练曲线：损失/准确率/选中比例"""
    os.makedirs(save_path, exist_ok=True)
    num_epochs = len(next(iter(histories.values()))['train_loss'])
    epochs = np.arange(1, num_epochs + 1)

    # 1. 训练损失曲线
    plt.figure(figsize=(10, 6))
    for name, hist in histories.items():
        plt.plot(epochs, hist['train_loss'], label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.title('Training Loss on MNIST')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f"{save_path}/mnist_train_loss.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    # 2. 测试准确率曲线
    plt.figure(figsize=(10, 6))
    for name, hist in histories.items():
        plt.plot(epochs, hist['test_acc'], label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title('Test Accuracy on MNIST')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f"{save_path}/mnist_test_acc.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    # 3. 选中比例曲线
    plt.figure(figsize=(10, 6))
    for name, hist in histories.items():
        if 'selection_ratio' in hist:
            plt.plot(epochs, np.array(hist['selection_ratio']) * 100, label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Selection Ratio (%)')
    plt.title('Sample Selection Ratio on MNIST')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f"{save_path}/mnist_selection_ratio.pdf", dpi=300, bbox_inches='tight')
    plt.close()


def plot_comparison_table(
        histories: Dict[str, Dict[str, List[float]]],
        save_path: str = './figures'
) -> None:
    """生成对比表格：准确率/收敛速度/泛化Gap"""
    os.makedirs(save_path, exist_ok=True)
    results = []

    for name, hist in histories.items():
        # 最终测试准确率
        final_acc = hist['test_acc'][-1]
        final_acc_std = hist['test_acc_std'][-1] if 'test_acc_std' in hist else 0.0

        # 收敛速度
        target_acc = 0.95
        conv_epoch = next((i + 1 for i, acc in enumerate(hist['test_acc']) if acc >= target_acc), '-')

        # 泛化Gap
        final_gen_gap = hist['generalization_gap'][-1]
        final_gen_gap_std = hist['generalization_gap_std'][-1] if 'generalization_gap_std' in hist else 0.0

        results.append({
            'optimizer': name,
            'test_acc': f"{final_acc:.4f} ± {final_acc_std:.4f}",
            'conv_epoch': conv_epoch,
            'gen_gap': f"{final_gen_gap:.4f} ± {final_gen_gap_std:.4f}"
        })

    # 打印表格
    print(f"\n{'=' * 100}")
    print("MNIST Results Summary")
    print(f"{'=' * 100}")
    print(f"{'Optimizer':<15} {'Test Acc':<15} {'Convergence Epoch':<20} {'Generalization Gap':<20}")
    print(f"{'=' * 100}")
    for res in results:
        print(f"{res['optimizer']:<15} {res['test_acc']:<15} {str(res['conv_epoch']):<20} {res['gen_gap']:<20}")
    print(f"{'=' * 100}")

    # 保存表格到文件
    with open(f"{save_path}/mnist_results.txt", 'w') as f:
        f.write("MNIST Results Summary\n")
        f.write(f"{'=' * 100}\n")
        f.write(f"{'Optimizer':<15} {'Test Acc':<15} {'Convergence Epoch':<20} {'Generalization Gap':<20}\n")
        f.write(f"{'=' * 100}\n")
        for res in results:
            f.write(f"{res['optimizer']:<15} {res['test_acc']:<15} {str(res['conv_epoch']):<20} {res['gen_gap']:<20}\n")
        f.write(f"{'=' * 100}\n")


# ---------------------------
# 7. 主程序（仅运行MNIST，SP-M-SGD前置）
# ---------------------------
if __name__ == '__main__':
    # 实验配置
    num_epochs = 50  # 要求的训练轮数
    batch_size = 64  # 要求的Batch Size
    optimizers = ['sp-m-sgd', 'sgdm', 'sgd', 'adam', 'rmsprop', 'spl-sgd']  # SP-M-SGD前置
    seeds = [123, 456, 789]  # 3个随机种子

    # 运行所有实验
    print(f"\n{'=' * 80}")
    print("Running Experiments on MNIST")
    print(f"{'=' * 80}")

    histories = {}
    for opt in optimizers:
        print(f"\n--- Optimizer: {opt} ---")
        avg_history = run_multiple_seeds(opt, num_epochs, batch_size, seeds)
        histories[opt] = avg_history

    # 生成图表
    plot_training_curves(histories)

    # 生成对比表格
    plot_comparison_table(histories)

    print(f"\nExperiments on MNIST Completed!")
    print(f"Results saved to ./figures/mnist_*")
    print(f"{'=' * 80}")

    print("\nAll Experiments Completed Successfully!")