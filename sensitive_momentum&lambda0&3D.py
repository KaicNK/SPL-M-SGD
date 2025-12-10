import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import pandas as pd
from tqdm import tqdm

# ---------------------------
# 1. 基础配置
# ---------------------------
plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'errorbar.capsize': 5,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.linewidth': 1.2,
    'text.usetex': False,
    'mathtext.fontset': 'cm',
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
})


# ---------------------------
# 工具函数：数值格式化
# ---------------------------
def format_param_value(param_name, value):
    formats = {
        'lr': '.3f',
        'momentum': '.2f',
        'alpha': '.2f',
        'lambda0': '.1f'
    }
    return f'{value:{formats.get(param_name, ".2f")}}'


# ---------------------------
# 2. 数据加载
# ---------------------------
def load_mnist_data(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, test_loader


# ---------------------------
# 3. 模型定义
# ---------------------------
class MNISTModel(nn.Module):
    def __init__(self):
        super(MNISTModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(7 * 7 * 64, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 7 * 7 * 64)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ---------------------------
# 4. SP-M-SGD优化器
# ---------------------------
class SPMSGDOptimizer(optim.Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.9, lambda0=2.5, alpha=0.05, weight_decay=1e-4):
        defaults = dict(lr=lr, momentum=momentum, lambda0=lambda0, alpha=alpha, weight_decay=weight_decay)
        super(SPMSGDOptimizer, self).__init__(params, defaults)
        for group in self.param_groups:
            group['lambda_t'] = group['lambda0']
            for p in group['params']:
                self.state[p]['momentum_buffer'] = torch.zeros_like(p.data)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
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


# ---------------------------
# 5. 训练函数（epoch=30）
# ---------------------------
def train_one_epoch(model, train_loader, optimizer, criterion, device, lambda_t):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for data, target in train_loader:
        data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
        optimizer.zero_grad()
        with torch.no_grad():
            output_no_grad = model(data)
            loss_per_sample = F.cross_entropy(output_no_grad, target, reduction='none')
        mask = loss_per_sample <= lambda_t
        if not mask.any():
            total_loss += loss_per_sample.sum().item()
            total += len(target)
            continue
        selected_data = data[mask]
        selected_target = target[mask]
        output = model(selected_data)
        batch_loss = criterion(output, selected_target)
        batch_loss.backward()
        total_loss += loss_per_sample.sum().item()
        pred = output_no_grad.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += len(target)
        optimizer.step()
    return total_loss / total, correct / total


def evaluate(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            output = model(data)
            total_loss += criterion(output, target).item() * len(target)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += len(target)
    return total_loss / total, correct / total


def train_model(model, train_loader, test_loader, optimizer, criterion, num_epochs, device, seed_idx):
    best_acc = 0.0
    for epoch in tqdm(range(num_epochs), desc=f"Seed {seed_idx + 1}/3 - Epoch", leave=False):
        lambda_t = optimizer.param_groups[0]['lambda_t']
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, lambda_t)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        optimizer.param_groups[0]['lambda_t'] += optimizer.param_groups[0]['alpha']
        if test_acc > best_acc:
            best_acc = test_acc
    return best_acc


# ---------------------------
# 6. 参数分析（epoch=30）
# ---------------------------
def analyze_single_parameter(param_name, param_values, fixed_params, device, train_loader, test_loader, num_epochs=30):
    criterion = nn.CrossEntropyLoss()
    results = []
    for param_val in tqdm(param_values, desc=f"Analyzing {param_name}", unit="param"):
        seed_accs = []
        for seed_idx, seed in enumerate([123, 456, 789]):
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = MNISTModel().to(device)
            opt_params = fixed_params.copy()
            opt_params[param_name] = param_val
            optimizer = SPMSGDOptimizer(model.parameters(), **opt_params)
            best_acc = train_model(model, train_loader, test_loader, optimizer, criterion, num_epochs, device, seed_idx)
            seed_accs.append(best_acc)
        mean_acc = np.mean(seed_accs)
        std_acc = np.std(seed_accs)
        results.append((param_val, mean_acc, std_acc))
    return results


def analyze_two_parameters(param1_name, param1_values, param2_name, param2_values, fixed_params, device, train_loader,
                           test_loader, num_epochs=30):
    criterion = nn.CrossEntropyLoss()
    results = np.zeros((len(param1_values), len(param2_values)))
    for i, param1_val in enumerate(tqdm(param1_values, desc=f"Analyzing {param1_name}", unit="param")):
        for j, param2_val in enumerate(tqdm(param2_values, desc=f"Analyzing {param2_name}", unit="param", leave=False)):
            seed_accs = []
            for seed_idx, seed in enumerate([123, 456, 789]):
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = MNISTModel().to(device)
                opt_params = fixed_params.copy()
                opt_params[param1_name] = param1_val
                opt_params[param2_name] = param2_val
                optimizer = SPMSGDOptimizer(model.parameters(), **opt_params)
                best_acc = train_model(model, train_loader, test_loader, optimizer, criterion, num_epochs, device,
                                       seed_idx)
                seed_accs.append(best_acc)
            results[i, j] = np.mean(seed_accs)
    return results


# ---------------------------
# 7. 绘图函数（核心修改：分参数动态y轴）
# ---------------------------
def plot_single_parameter(results, param_name, param_label, save_path):
    param_values, mean_accs, std_accs = zip(*results)
    plt.figure(figsize=(8, 5))

    # ---------------------------
    # 1. 分参数动态设置y轴范围
    # ---------------------------
    param_y_ranges = {
        'lambda0': (0.0, 1.0),  # λ₀：覆盖0.0~0.99，留余量
        'lr': (0.75, 1.0),  # η：覆盖0.86~0.99，突出骤降
        'momentum': (0.0, 1.0),  # γ：覆盖0.1~0.99，突出γ=0.99的骤降
        'alpha': (0.9910, 0.9926)  # α：放大波动区间，让0.0003的差异可见
    }
    y_min, y_max = param_y_ranges[param_name]

    # ---------------------------
    # 2. 绘制基础折线+误差棒
    # ---------------------------
    plt.errorbar(param_values, mean_accs, yerr=std_accs, fmt='-o', color='#1f77b4',
                 capsize=5, linewidth=2, markersize=6, markerfacecolor='#ff7f0e')

    # ---------------------------
    # 3. 红色五角星标记峰值
    # ---------------------------
    peak_idx = np.argmax(mean_accs)
    plt.scatter(
        param_values[peak_idx], mean_accs[peak_idx],
        marker='*', color='red', s=200, zorder=5,
        label=f'Peak: {mean_accs[peak_idx]:.4f}'
    )

    # ---------------------------
    # ---------------------------
    if param_name == 'lr':
        abnormal_indices = [i for i, val in enumerate(param_values) if val in [0.012, 0.017]]
        for idx in abnormal_indices:
            plt.scatter(
                param_values[idx], mean_accs[idx],
                marker='v', color='orange', s=150, zorder=4,
                label=f'Abnormal: {param_values[idx]:.3f} (Acc={mean_accs[idx]:.4f})' if idx == abnormal_indices[
                    0] else ""
            )

    # ---------------------------
    # 5. 轴范围与标签
    # ---------------------------
    plt.xlim(min(param_values), max(param_values))
    plt.ylim(y_min, y_max)
    plt.legend(loc='upper right' if param_name != 'alpha' else 'lower right')  # α的图例放右下角，避免遮挡
    plt.xlabel(param_label)
    plt.ylabel('Test Accuracy')
    plt.title(f'Impact of {param_label} on SP-M-SGD Performance')
    plt.grid(True, alpha=0.5, linestyle='--')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_two_parameters_3d(results, param1_name, param1_label, param1_values, param2_name, param2_label, param2_values,
                           save_path):
    X, Y = np.meshgrid(param1_values, param2_values)
    Z = results.T
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(
        X, Y, Z,
        cmap='viridis', edgecolor='none', alpha=0.8,
        vmin=np.min(Z), vmax=np.max(Z)
    )
    peak_idx = np.unravel_index(np.argmax(Z), Z.shape)
    peak_x = X[peak_idx]
    peak_y = Y[peak_idx]
    peak_z = Z[peak_idx]
    ax.scatter(peak_x, peak_y, peak_z, marker='*', color='red', s=300, zorder=10,
               label=f'Peak: {peak_z:.4f}')
    ax.set_xlabel(param1_label, fontsize=12, labelpad=15)
    ax.set_ylabel(param2_label, fontsize=12, labelpad=15)
    ax.set_zlabel('Test Accuracy', fontsize=12, labelpad=15)
    ax.set_zlim(0.0, 1.0)  # 三维图覆盖全范围
    ax.view_init(elev=30, azim=135)
    cbar = fig.colorbar(surf, ax=ax, shrink=0.8, aspect=20)
    cbar.set_label('Test Accuracy', fontsize=12)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_title(f'Performance of {param1_label} × {param2_label}', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ---------------------------
# 8. 表格生成
# ---------------------------
def generate_single_param_table(results, param_name, param_label, save_path):
    param_values, mean_accs, std_accs = zip(*results)
    formatted_params = [format_param_value(param_name, v) for v in param_values]
    df = pd.DataFrame({
        param_label: formatted_params,
        'Mean Test Accuracy': [f'{acc:.4f}' for acc in mean_accs],
        'Standard Deviation': [f'{std:.4f}' for std in std_accs]
    })
    # 去重
    df = df.drop_duplicates(subset=[param_label], keep='first')
    df.to_csv(save_path.replace('.pdf', '.csv'), index=False)
    with open(save_path.replace('.pdf', '.md'), 'w') as f:
        f.write(df.to_markdown(index=False))


def generate_two_param_table(results, param1_name, param1_label, param1_values, param2_name, param2_label,
                             param2_values, save_path):
    formatted_param1 = [format_param_value(param1_name, v) for v in param1_values]
    formatted_param2 = [format_param_value(param2_name, v) for v in param2_values]
    df = pd.DataFrame(results, index=formatted_param1, columns=formatted_param2)
    df.to_csv(save_path.replace('.pdf', '.csv'))
    with open(save_path.replace('.pdf', '.md'), 'w') as f:
        f.write(df.to_markdown())


# ---------------------------
# 9. 封装重复代码
# ---------------------------
def run_single_param_analysis(param_name, param_values, param_label, fixed_params, device, train_loader, test_loader,
                              num_epochs=30):
    results = analyze_single_parameter(
        param_name=param_name,
        param_values=param_values,
        fixed_params=fixed_params,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
        num_epochs=num_epochs
    )
    plot_single_parameter(
        results=results,
        param_name=param_name,
        param_label=param_label,
        save_path=f'param_sensitivity_plots/{param_name}_sensitivity.pdf'
    )
    generate_single_param_table(
        results=results,
        param_name=param_name,
        param_label=param_label,
        save_path=f'param_sensitivity_tables/{param_name}_sensitivity.pdf'
    )
    return results


# ---------------------------
# 10. 主函数
# ---------------------------
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    os.makedirs('param_sensitivity_plots', exist_ok=True)
    os.makedirs('param_sensitivity_tables', exist_ok=True)
    train_loader, test_loader = load_mnist_data(batch_size=128)
    fixed_params = {
        'lr': 0.01, 'momentum': 0.9, 'lambda0': 2.5, 'alpha': 0.05, 'weight_decay': 1e-4
    }

    # ---------------------------
    # 1. λ₀敏感性分析
    # ---------------------------
    print('Analyzing Initial Threshold λ₀...')
    lambda0_values = np.array([1.5, 1.7, 1.9, 2.1, 2.4, 2.6, 2.8, 3.0])
    run_single_param_analysis(
        param_name='lambda0',
        param_values=lambda0_values,
        param_label='Initial Threshold $\\lambda_0$',
        fixed_params=fixed_params,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader
    )

    # ---------------------------
    # 2. η（学习率）敏感性分析
    # ---------------------------
    print('Analyzing Learning Rate η...')
    eta_values = np.array([0.001, 0.004, 0.006, 0.009, 0.012, 0.015, 0.017, 0.02])
    run_single_param_analysis(
        param_name='lr',
        param_values=eta_values,
        param_label='Learning Rate $\\eta$',
        fixed_params=fixed_params,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader
    )

    # ---------------------------
    # 3. γ（动量）敏感性分析
    # ---------------------------
    print('Analyzing Momentum γ...')
    gamma_values = np.array([0.7, 0.76, 0.82, 0.87, 0.93, 0.99])
    run_single_param_analysis(
        param_name='momentum',
        param_values=gamma_values,
        param_label='Momentum $\\gamma$',
        fixed_params=fixed_params,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader
    )

    # ---------------------------
    # 4. α（增长步长）敏感性分析
    # ---------------------------
    print('Analyzing Growth Step α...')
    alpha_values = np.array([0.04, 0.05, 0.06])
    run_single_param_analysis(
        param_name='alpha',
        param_values=alpha_values,
        param_label='Growth Step $\\alpha$',
        fixed_params=fixed_params,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader
    )

    # ---------------------------
    # 5. λ₀×α三维交互图
    # ---------------------------
    print('Analyzing λ₀×α Interaction (3D)...')
    lambda0_3d = np.array([1.5, 2.0, 2.5, 3.0])
    alpha_3d = np.array([0.04, 0.05, 0.06])
    two_param_results = analyze_two_parameters(
        param1_name='lambda0',
        param1_values=lambda0_3d,
        param2_name='alpha',
        param2_values=alpha_3d,
        fixed_params=fixed_params,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader
    )
    plot_two_parameters_3d(
        results=two_param_results,
        param1_name='lambda0',
        param1_label='Initial Threshold $\\lambda_0$',
        param1_values=lambda0_3d,
        param2_name='alpha',
        param2_label='Growth Step $\\alpha$',
        param2_values=alpha_3d,
        save_path='param_sensitivity_plots/lambda0_alpha_3d.pdf'
    )
    generate_two_param_table(
        results=two_param_results,
        param1_name='lambda0',
        param1_label='Initial Threshold $\\lambda_0$',
        param1_values=lambda0_3d,
        param2_name='alpha',
        param2_label='Growth Step $\\alpha$',
        param2_values=alpha_3d,
        save_path='param_sensitivity_tables/lambda0_alpha_3d.pdf'
    )

    print('\n✅ All analysis completed!')
    print('📊 Plots: param_sensitivity_plots/')
    print('📋 Tables: param_sensitivity_tables/')


if __name__ == '__main__':
    main()