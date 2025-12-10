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


# --------------------------- 全局配置 ---------------------------
def set_seed(seed: int = 123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()  # 固定随机种子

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


# --------------------------- 1. 数据加载 ---------------------------
def get_dataloaders(dataset_name: str, batch_size: int = 64) -> Tuple[DataLoader, DataLoader]:
    if dataset_name == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    elif dataset_name == 'cifar10':
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
        test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=min(os.cpu_count(), 4), pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=min(os.cpu_count(), 4), pin_memory=True
    )

    return train_loader, test_loader


# --------------------------- 2. 模型定义 ---------------------------
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(7 * 7 * 64, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class CIFAR10Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.fc1 = nn.Linear(4 * 4 * 256, 512)
        self.fc2 = nn.Linear(512, 10)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def get_model(dataset_name: str, device: torch.device) -> nn.Module:
    if dataset_name == 'mnist':
        model = MNISTModel().to(device)
    elif dataset_name == 'cifar10':
        model = CIFAR10Model().to(device)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return model


# --------------------------- 3. 优化器定义 ---------------------------
class SPMSGDOptimizer(optim.Optimizer):
    def __init__(self, params, lr: float = 0.01, momentum: float = 0.9,
                 lambda0: float = 2.5, alpha: float = 0.05, weight_decay: float = 0.):
        if lr <= 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0 <= momentum < 1):
            raise ValueError(f"Invalid momentum: {momentum}")
        if lambda0 <= 0:
            raise ValueError(f"Invalid initial threshold: {lambda0}")
        if alpha <= 0:
            raise ValueError(f"Invalid alpha: {alpha}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")

        defaults = dict(lr=lr, momentum=momentum, lambda0=lambda0, alpha=alpha, weight_decay=weight_decay)
        super().__init__(params, defaults)

        for group in self.param_groups:
            group['lambda_t'] = group['lambda0']
            for p in group['params']:
                self.state[p]['momentum_buffer'] = torch.zeros_like(p.data, device=p.device)

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue

                if weight_decay != 0:
                    p.grad.add_(p.data, alpha=weight_decay)

                momentum_buffer = self.state[p]['momentum_buffer']
                momentum_buffer.mul_(momentum).add_(p.grad)
                p.data.add_(momentum_buffer, alpha=-lr)


def get_optimizer(model: nn.Module, optimizer_name: str, lr: float, dataset_name: str,
                  device: torch.device) -> optim.Optimizer:
    if dataset_name == 'mnist':
        lambda0 = 2.5
        alpha = 0.05
    elif dataset_name == 'cifar10':
        lambda0 = 2.5
        alpha = 0.05
    else:
        lambda0 = 2.5
        alpha = 0.05

    if optimizer_name == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, momentum=0., weight_decay=1e-4)
    elif optimizer_name == 'sgdm':
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    elif optimizer_name == 'adam':
        return optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
    elif optimizer_name == 'rmsprop':
        return optim.RMSprop(model.parameters(), lr=lr, alpha=0.99, eps=1e-8, weight_decay=1e-4)
    elif optimizer_name == 'spl-sgd':
        return SPMSGDOptimizer(model.parameters(), lr=lr, momentum=0., lambda0=lambda0, alpha=alpha, weight_decay=1e-4)
    elif optimizer_name == 'sp-m-sgd':
        return SPMSGDOptimizer(model.parameters(), lr=lr, momentum=0.9, lambda0=lambda0, alpha=alpha, weight_decay=1e-4)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")


# --------------------------- 4. 训练/评估函数 ---------------------------
def train_one_epoch(
        model: nn.Module,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        device: torch.device
) -> Tuple[float, float, float, float, float]:  # 返回5个值
    """修复：分离监控/优化损失 + 梯度统计 + 选中比例"""
    model.train()
    total_monitoring_loss = 0.0
    total_optimization_loss = 0.0
    correct = 0
    total = 0
    grad_var_sum = 0.0
    valid_steps = 0
    total_selection_ratio = 0.0
    num_batches = len(train_loader)

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()

        if isinstance(optimizer, SPMSGDOptimizer):
            # 第一阶段：无梯度前向→筛选样本
            with torch.no_grad():
                output_no_grad = model(data)
                loss_per_sample = F.cross_entropy(output_no_grad, target, reduction='none')

            lambda_t = optimizer.param_groups[0]['lambda_t']
            mask = loss_per_sample <= lambda_t
            selection_ratio = mask.float().mean().item()
            total_selection_ratio += selection_ratio

            if not mask.any():
                # 跳过本轮，记录监控损失
                total_monitoring_loss += loss_per_sample.sum().item()
                continue

            # 第二阶段：仅选中样本构建计算图
            selected_data = data[mask]
            selected_target = target[mask]
            output = model(selected_data)
            batch_loss = criterion(output, selected_target)
            batch_loss.backward()

            # 统计指标
            with torch.no_grad():
                total_monitoring_loss += loss_per_sample.sum().item()
                total_optimization_loss += batch_loss.item() * selected_data.size(0)
                pred = output_no_grad.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += data.size(0)
        else:
            # 普通优化器
            output = model(data)
            batch_loss = criterion(output, target)
            batch_loss.backward()

            selection_ratio = 1.0
            total_selection_ratio += selection_ratio
            total_monitoring_loss += batch_loss.item() * data.size(0)
            total_optimization_loss += batch_loss.item() * data.size(0)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += data.size(0)

        optimizer.step()

        # 梯度方差统计
        if not isinstance(optimizer, SPMSGDOptimizer) or mask.any():
            grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm += p.grad.norm().item() ** 2
            grad_var_sum += grad_norm ** 0.5
            valid_steps += 1

    # 计算最终指标
    avg_monitoring_loss = total_monitoring_loss / total if total > 0 else 0.0

    # 计算总选中样本数
    avg_selection_ratio = total_selection_ratio / num_batches if num_batches > 0 else 0.0
    total_selected_samples = total * avg_selection_ratio if total > 0 else 0

    avg_optimization_loss = total_optimization_loss / total_selected_samples if total_selected_samples > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    avg_grad_var = grad_var_sum / valid_steps if valid_steps > 0 else 0.0

    return avg_monitoring_loss, avg_optimization_loss, accuracy, avg_grad_var, avg_selection_ratio


@torch.no_grad()
def evaluate(
        model: nn.Module,
        test_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device
) -> Tuple[float, float]:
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

    return total_loss / total, correct / total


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
    """完整训练流程：接收5个返回值 + 每epoch增长阈值"""
    history = {
        'train_monitoring_loss': [],
        'train_optimization_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': [],
        'grad_var': [],
        'generalization_gap': [],
        'selection_ratio': []
    }

    for epoch in range(num_epochs):
        # 训练：接收5个值
        train_monitoring_loss, train_optimization_loss, train_acc, grad_var, selection_ratio = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        # 每epoch增长阈值
        if isinstance(optimizer, SPMSGDOptimizer):
            optimizer.param_groups[0]['lambda_t'] += optimizer.param_groups[0]['alpha']

        # 评估
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        # 记录所有指标
        history['train_monitoring_loss'].append(train_monitoring_loss)
        history['train_optimization_loss'].append(train_optimization_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        history['grad_var'].append(grad_var)
        history['generalization_gap'].append(train_acc - test_acc)
        history['selection_ratio'].append(selection_ratio)

        # 打印日志
        if (epoch + 1) % log_interval == 0:
            print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
            print(f"Train Loss: {train_monitoring_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
            if isinstance(optimizer, SPMSGDOptimizer):
                print(f"Selection Ratio: {selection_ratio:.2%} | Lambda: {optimizer.param_groups[0]['lambda_t']:.2f}")
            print("-" * 80)

    return history


# --------------------------- 5. 实验主函数 ---------------------------
def run_experiment(
        dataset_name: str,
        optimizer_name: str,
        lr: float,
        num_epochs: int,
        batch_size: int = 64,
        seed: int = 123
) -> Dict[str, List[float]]:
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    train_loader, test_loader = get_dataloaders(dataset_name, batch_size)
    model = get_model(dataset_name, device)
    optimizer = get_optimizer(model, optimizer_name, lr, dataset_name, device)
    criterion = nn.CrossEntropyLoss()

    print(f"\nStart training {optimizer_name} on {dataset_name}...")
    history = train_model(model, train_loader, test_loader, optimizer, criterion, num_epochs, device)

    return history


def run_multiple_seeds(
        dataset_name: str,
        optimizer_name: str,
        lr: float,
        num_epochs: int,
        batch_size: int = 64,
        seeds: List[int] = [123, 456, 789]
) -> Dict[str, List[float]]:
    all_histories = []
    for seed in seeds:
        print(f"\n--- Running seed {seed} ---")
        history = run_experiment(dataset_name, optimizer_name, lr, num_epochs, batch_size, seed)
        all_histories.append(history)

    avg_history = {}
    for key in all_histories[0].keys():
        avg_history[key] = np.mean([h[key] for h in all_histories], axis=0)
        avg_history[f'{key}_std'] = np.std([h[key] for h in all_histories], axis=0)

    return avg_history


# --------------------------- 6. 图表生成 ---------------------------
def plot_training_curves(
        dataset_name: str,
        histories: Dict[str, Dict[str, List[float]]],
        save_path: str = './figures'
) -> None:
    os.makedirs(save_path, exist_ok=True)
    num_epochs = len(next(iter(histories.values()))['train_monitoring_loss'])
    epochs = np.arange(1, num_epochs + 1)

    # 监控损失
    plt.figure(figsize=(10, 6))
    for name, hist in histories.items():
        if 'train_monitoring_loss' in hist:
            plt.plot(epochs, hist['train_monitoring_loss'], label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Training Monitoring Loss')
    plt.title(f'Training Monitoring Loss on {dataset_name.upper()}')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f"{save_path}/{dataset_name}_train_monitoring_loss.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    # 优化损失
    plt.figure(figsize=(10, 6))
    for name, hist in histories.items():
        if 'train_optimization_loss' in hist:
            plt.plot(epochs, hist['train_optimization_loss'], label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Training Optimization Loss')
    plt.title(f'Training Optimization Loss on {dataset_name.upper()}')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f"{save_path}/{dataset_name}_train_optimization_loss.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    # 测试准确率
    plt.figure(figsize=(10, 6))
    for name, hist in histories.items():
        plt.plot(epochs, hist['test_acc'], label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title(f'Test Accuracy on {dataset_name.upper()}')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f"{save_path}/{dataset_name}_test_acc.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    # 选中比例
    plt.figure(figsize=(10, 6))
    for name, hist in histories.items():
        if 'selection_ratio' in hist:
            plt.plot(epochs, np.array(hist['selection_ratio']) * 100, label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Selection Ratio (%)')
    plt.title(f'Sample Selection Ratio on {dataset_name.upper()}')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f"{save_path}/{dataset_name}_selection_ratio.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    # 梯度方差
    plt.figure(figsize=(10, 6))
    for name, hist in histories.items():
        plt.plot(epochs, hist['grad_var'], label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Gradient Variance')
    plt.title(f'Gradient Variance on {dataset_name.upper()}')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f"{save_path}/{dataset_name}_grad_var.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    # 泛化Gap
    plt.figure(figsize=(10, 6))
    for name, hist in histories.items():
        plt.plot(epochs, hist['generalization_gap'], label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Generalization Gap')
    plt.title(f'Generalization Gap on {dataset_name.upper()}')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f"{save_path}/{dataset_name}_gen_gap.pdf", dpi=300, bbox_inches='tight')
    plt.close()


def plot_comparison_table(
        dataset_name: str,
        histories: Dict[str, Dict[str, List[float]]],
        save_path: str = './figures'
) -> None:
    os.makedirs(save_path, exist_ok=True)
    results = []

    for name, hist in histories.items():
        final_acc = hist['test_acc'][-1]
        final_acc_std = hist.get('test_acc_std', [0])[-1]

        target_acc = 0.95 if dataset_name == 'mnist' else 0.80
        conv_epoch = next((i + 1 for i, acc in enumerate(hist['test_acc']) if acc >= target_acc), '-')

        final_grad_var = hist['grad_var'][-1]
        final_grad_var_std = hist.get('grad_var_std', [0])[-1]
        final_gen_gap = hist['generalization_gap'][-1]
        final_gen_gap_std = hist.get('generalization_gap_std', [0])[-1]
        final_selection_ratio = hist.get('selection_ratio', [1.0])[-1]

        results.append({
            'optimizer': name,
            'test_acc': f"{final_acc:.4f} ± {final_acc_std:.4f}",
            'conv_epoch': conv_epoch,
            'grad_var': f"{final_grad_var:.4f} ± {final_grad_var_std:.4f}",
            'gen_gap': f"{final_gen_gap:.4f} ± {final_gen_gap_std:.4f}",
            'selection_ratio': f"{final_selection_ratio:.2%}" if 'selection_ratio' in hist else '100%'
        })

    print(f"\n{'=' * 150}")
    print(f"{dataset_name.upper()} Results Summary")
    print(f"{'=' * 150}")
    print(
        f"{'Optimizer':<15} {'Test Acc':<15} {'Convergence Epoch':<20} {'Gradient Variance':<20} {'Generalization Gap':<20} {'Selection Ratio':<15}")
    print(f"{'=' * 150}")
    for res in results:
        print(
            f"{res['optimizer']:<15} {res['test_acc']:<15} {str(res['conv_epoch']):<20} {res['grad_var']:<20} {res['gen_gap']:<20} {res['selection_ratio']:<15}")
    print(f"{'=' * 150}")

    with open(f"{save_path}/{dataset_name}_results.txt", 'w') as f:
        f.write(f"{dataset_name.upper()} Results Summary\n")
        f.write(f"{'=' * 150}\n")
        f.write(
            f"{'Optimizer':<15} {'Test Acc':<15} {'Convergence Epoch':<20} {'Gradient Variance':<20} {'Generalization Gap':<20} {'Selection Ratio':<15}\n")
        f.write(f"{'=' * 150}\n")
        for res in results:
            f.write(
                f"{res['optimizer']:<15} {res['test_acc']:<15} {str(res['conv_epoch']):<20} {res['grad_var']:<20} {res['gen_gap']:<20} {res['selection_ratio']:<15}\n")
        f.write(f"{'=' * 150}\n")


# --------------------------- 7. 主程序 ---------------------------
if __name__ == '__main__':
    dataset_list = ['cifar10']
    optimizers = ['sp-m-sgd', 'sgdm', 'sgd', 'adam', 'rmsprop', 'spl-sgd']

    lr_config = {
        'mnist': 0.01,
        'cifar10': 0.001
    }
    epochs_config = {
        'mnist': 50,
        'cifar10': 150
    }
    batch_size = 64
    seeds = [123, 456, 789]

    for dataset in dataset_list:
        print(f"\n{'=' * 80}")
        print(f"Running Experiments on {dataset.upper()}")
        print(f"{'=' * 80}")

        lr = lr_config[dataset]
        num_epochs = epochs_config[dataset]
        histories = {}

        for opt in optimizers:
            print(f"\n--- Optimizer: {opt} ---")
            avg_hist = run_multiple_seeds(dataset, opt, lr, num_epochs, batch_size, seeds)
            histories[opt] = avg_hist

        plot_training_curves(dataset, histories)
        plot_comparison_table(dataset, histories)

        print(f"\nExperiments on {dataset.upper()} Completed!")
        print(f"Results saved to ./figures/{dataset}_*")
        print(f"{'=' * 80}")

    print("\nAll Experiments Completed Successfully!")