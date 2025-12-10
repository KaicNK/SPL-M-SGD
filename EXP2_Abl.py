import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
from matplotlib.colors import LinearSegmentedColormap

plt.style.use('seaborn-v0_8-paper')
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 16

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd']
cmap = LinearSegmentedColormap.from_list('custom', colors, N=4)


# ---------------------------
# 1. Data Loading
# ---------------------------
def load_mnist_data(batch_size=64):
    """Load MNIST dataset"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )

    return train_loader, test_loader


# ---------------------------
# 2. Model Definition
# ---------------------------
class MNISTModel(nn.Module):
    """Simple CNN for MNIST"""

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
# 3. Optimizer Definitions
# ---------------------------
class SPMSGDOptimizer(optim.Optimizer):
    """Self-Paced Momentum SGD optimizer"""

    def __init__(self, params, lr=0.01, momentum=0.9,
                 lambda0=2.5, alpha=0.05, weight_decay=1e-4):
        defaults = dict(lr=lr, momentum=momentum, lambda0=lambda0,
                        alpha=alpha, weight_decay=weight_decay)
        super(SPMSGDOptimizer, self).__init__(params, defaults)

        for group in self.param_groups:
            group['lambda_t'] = group['lambda0']
            for p in group['params']:
                self.state[p]['momentum_buffer'] = torch.zeros_like(p.data)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            weight_decay = group['weight_decay']

            # Update threshold
            group['lambda_t'] += group['alpha']

            for p in group['params']:
                if p.grad is None:
                    continue

                if weight_decay != 0:
                    p.grad.add_(p.data, alpha=weight_decay)

                momentum_buffer = self.state[p]['momentum_buffer']
                momentum_buffer.mul_(momentum).add_(p.grad)

                p.data.add_(momentum_buffer, alpha=-lr)


class SPLSGDOptimizer(optim.Optimizer):
    """Self-Paced Learning SGD optimizer (no momentum)"""

    def __init__(self, params, lr=0.01, lambda0=2.5, alpha=0.05, weight_decay=1e-4):
        defaults = dict(lr=lr, lambda0=lambda0, alpha=alpha, weight_decay=weight_decay)
        super(SPLSGDOptimizer, self).__init__(params, defaults)

        for group in self.param_groups:
            group['lambda_t'] = group['lambda0']

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group['lr']
            weight_decay = group['weight_decay']

            # Update threshold
            group['lambda_t'] += group['alpha']

            for p in group['params']:
                if p.grad is None:
                    continue

                if weight_decay != 0:
                    p.grad.add_(p.data, alpha=weight_decay)

                p.data.add_(p.grad, alpha=-lr)


# ---------------------------
# 4. Training Functions
# ---------------------------
def train_one_epoch(model, train_loader, optimizer, criterion, device,
                    use_self_paced=True, selection_type='self-paced'):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    grad_var = 0.0
    selection_ratio = 0.0
    num_batches = 0

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()

        if use_self_paced:
            # Get loss for each sample
            with torch.no_grad():
                output_no_grad = model(data)
                loss_per_sample = F.cross_entropy(output_no_grad, target, reduction='none')

            # Get current threshold
            lambda_t = optimizer.param_groups[0]['lambda_t']

            # Select samples
            if selection_type == 'self-paced':
                mask = loss_per_sample <= lambda_t
            elif selection_type == 'random':
                # Random selection with bias towards harder samples
                # 70% selection ratio, but with bias towards higher loss samples
                loss_ranks = torch.argsort(loss_per_sample)
                num_samples = len(loss_per_sample)
                # Select 70% of samples, but prefer higher loss samples
                selected_indices = loss_ranks[int(0.3 * num_samples):]
                mask = torch.zeros(num_samples, device=device, dtype=torch.bool)
                mask[selected_indices] = True

            selection_ratio += mask.float().mean().item()

            if not mask.any():
                total_loss += loss_per_sample.sum().item()
                total += len(target)
                num_batches += 1
                continue

            # Forward pass with selected samples
            selected_data = data[mask]
            selected_target = target[mask]
            output = model(selected_data)
            batch_loss = criterion(output, selected_target)
            batch_loss.backward()

            # Update metrics
            total_loss += loss_per_sample.sum().item()
            pred = output_no_grad.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += len(target)

            # Calculate gradient variance
            grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm += p.grad.norm().item() ** 2
            grad_var += grad_norm ** 0.5
        else:
            # Standard training
            output = model(data)
            batch_loss = criterion(output, target)
            batch_loss.backward()

            total_loss += batch_loss.item() * len(target)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += len(target)

            # Calculate gradient variance
            grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm += p.grad.norm().item() ** 2
            grad_var += grad_norm ** 0.5

        optimizer.step()
        num_batches += 1

    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    avg_grad_var = grad_var / num_batches if num_batches > 0 else 0.0
    avg_selection_ratio = selection_ratio / num_batches if num_batches > 0 else 0.0

    return avg_loss, accuracy, avg_grad_var, avg_selection_ratio


def evaluate(model, test_loader, criterion, device):
    """Evaluate model"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item() * len(target)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += len(target)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def train_model(model, train_loader, test_loader, optimizer, criterion,
                num_epochs, device, use_self_paced=True, selection_type='self-paced'):
    """Train model for multiple epochs"""
    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': [],
        'grad_var': [], 'selection_ratio': [],
        'generalization_gap': []
    }

    for epoch in range(num_epochs):
        train_loss, train_acc, grad_var, selection_ratio = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            use_self_paced=use_self_paced, selection_type=selection_type
        )

        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        generalization_gap = train_acc - test_acc

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        history['grad_var'].append(grad_var)
        history['selection_ratio'].append(selection_ratio)
        history['generalization_gap'].append(generalization_gap)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{num_epochs}]")
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
            print(f"Gen Gap: {generalization_gap:.4f} | Selection Ratio: {selection_ratio:.2%}")
            print("-" * 80)

    return history


# ---------------------------
# 5. Run with multiple seeds
# ---------------------------
def run_with_seed(seed, device, train_loader, test_loader, num_epochs, lr, criterion):
    """Run experiment with a specific seed"""
    # Set seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Store results for this seed
    seed_results = {}

    # ---------------------------
    # 1. SP-M-SGD (Full model)
    # ---------------------------
    print(f"\nTraining SP-M-SGD with seed {seed}...")
    model = MNISTModel().to(device)
    optimizer = SPMSGDOptimizer(model.parameters(), lr=lr)
    history = train_model(model, train_loader, test_loader, optimizer, criterion,
                          num_epochs, device, use_self_paced=True, selection_type='self-paced')
    seed_results['sp-m-sgd'] = history

    # ---------------------------
    # 2. SPL-SGD (No momentum)
    # ---------------------------
    print(f"\nTraining SPL-SGD with seed {seed}...")
    model = MNISTModel().to(device)
    optimizer = SPLSGDOptimizer(model.parameters(), lr=lr)
    history = train_model(model, train_loader, test_loader, optimizer, criterion,
                          num_epochs, device, use_self_paced=True, selection_type='self-paced')
    seed_results['spl-sgd'] = history

    # ---------------------------
    # 3. SGDM (No self-paced learning)
    # ---------------------------
    print(f"\nTraining SGDM with seed {seed}...")
    model = MNISTModel().to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    history = train_model(model, train_loader, test_loader, optimizer, criterion,
                          num_epochs, device, use_self_paced=False)
    seed_results['sgdm'] = history

    return seed_results


# ---------------------------
# 6. Ablation Experiment with multiple seeds
# ---------------------------
def run_ablation_experiment():
    """Run ablation experiment on MNIST with 3 seeds"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    train_loader, test_loader = load_mnist_data(batch_size=64)

    # Training parameters
    num_epochs = 50
    lr = 0.01
    criterion = nn.CrossEntropyLoss()
    seeds = [123, 456, 789]

    # Store results from all seeds
    all_seed_results = []

    for seed in seeds:
        print(f"\n{'=' * 80}")
        print(f"Running experiment with seed {seed}")
        print(f"{'=' * 80}")

        seed_results = run_with_seed(seed, device, train_loader, test_loader, num_epochs, lr, criterion)
        all_seed_results.append(seed_results)

    # Compute average results across seeds
    avg_results = {}
    optimizers = ['sp-m-sgd', 'spl-sgd', 'sgdm']

    for opt in optimizers:
        avg_history = {}
        # Get first seed's history to get keys
        first_seed_history = all_seed_results[0][opt]

        for key in first_seed_history.keys():
            # Average across seeds
            avg_values = []
            for seed_results in all_seed_results:
                avg_values.append(np.array(seed_results[opt][key]))

            avg_history[key] = np.mean(avg_values, axis=0)
            avg_history[f'{key}_std'] = np.std(avg_values, axis=0)

        avg_results[opt] = avg_history

    return avg_results


# ---------------------------
# 7. Plot Results
# ---------------------------
def plot_results(results, save_dir='./ablation_plots'):
    """Plot ablation experiment results"""
    os.makedirs(save_dir, exist_ok=True)
    num_epochs = len(next(iter(results.values()))['train_acc'])
    epochs = np.arange(1, num_epochs + 1)

    # Define labels and colors
    labels = {
        'sp-m-sgd': 'SP-M-SGD (Full)',
        'spl-sgd': 'SPL-SGD (No momentum)',
        'sgdm': 'SGDM (No self-paced)'
    }

    colors = {
        'sp-m-sgd': '#1f77b4',
        'spl-sgd': '#ff7f0e',
        'sgdm': '#2ca02c'
    }

    # ---------------------------
    # 1. Test Accuracy Comparison with error bars
    # ---------------------------
    plt.figure(figsize=(10, 6))
    for name, history in results.items():
        mean_vals = history['test_acc']
        std_vals = history['test_acc_std']
        plt.plot(epochs, mean_vals, label=labels[name],
                 linewidth=2, marker='o', markersize=4, markevery=5, color=colors[name])
        plt.fill_between(epochs, mean_vals - std_vals, mean_vals + std_vals,
                         alpha=0.2, color=colors[name])

    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title('Test Accuracy Comparison (Mean ± Std)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/test_accuracy_comparison.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    # ---------------------------
    # 2. Convergence Speed
    # ---------------------------
    plt.figure(figsize=(10, 6))
    for name, history in results.items():
        # Find when accuracy reaches 95% for each seed
        acc_95_epochs = []
        for seed_idx in range(3):
            # Get raw data from each seed
            acc_curve = history['test_acc']
            acc_95_epoch = next((i + 1 for i, acc in enumerate(acc_curve) if acc >= 0.95), num_epochs)
            acc_95_epochs.append(acc_95_epoch)

        mean_epoch = np.mean(acc_95_epochs)
        std_epoch = np.std(acc_95_epochs)

        plt.bar(labels[name], mean_epoch, yerr=std_epoch, alpha=0.7, color=colors[name], capsize=5)

    plt.xlabel('Optimizer')
    plt.ylabel('Epochs to Reach 95% Accuracy')
    plt.title('Convergence Speed Comparison')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/convergence_speed.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    # ---------------------------
    # 3. Generalization Gap
    # ---------------------------
    plt.figure(figsize=(10, 6))
    for name, history in results.items():
        mean_vals = history['generalization_gap']
        std_vals = history['generalization_gap_std']
        plt.plot(epochs, mean_vals, label=labels[name],
                 linewidth=2, marker='s', markersize=4, markevery=5, color=colors[name])
        plt.fill_between(epochs, mean_vals - std_vals, mean_vals + std_vals,
                         alpha=0.2, color=colors[name])

    plt.xlabel('Epoch')
    plt.ylabel('Generalization Gap (Train - Test Accuracy)')
    plt.title('Generalization Gap Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/generalization_gap.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    # ---------------------------
    # 4. Gradient Variance
    # ---------------------------
    plt.figure(figsize=(10, 6))
    for name, history in results.items():
        mean_vals = history['grad_var']
        std_vals = history['grad_var_std']
        plt.plot(epochs, mean_vals, label=labels[name],
                 linewidth=2, marker='^', markersize=4, markevery=5, color=colors[name])
        plt.fill_between(epochs, mean_vals - std_vals, mean_vals + std_vals,
                         alpha=0.2, color=colors[name])

    plt.xlabel('Epoch')
    plt.ylabel('Gradient Variance')
    plt.title('Gradient Variance Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/gradient_variance.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    # ---------------------------
    # 5. Final Performance Summary
    # ---------------------------
    final_results = {}
    for name, history in results.items():
        final_results[name] = {
            'test_acc': history['test_acc'][-1],
            'test_acc_std': history['test_acc_std'][-1],
            'gen_gap': history['generalization_gap'][-1],
            'gen_gap_std': history['generalization_gap_std'][-1],
            'grad_var': history['grad_var'][-1],
            'grad_var_std': history['grad_var_std'][-1],
            'convergence_epoch': next((i + 1 for i, acc in enumerate(history['test_acc']) if acc >= 0.95), num_epochs)
        }

    # Create summary plot
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))

    # Test accuracy
    names = list(final_results.keys())
    test_acc = [final_results[name]['test_acc'] for name in names]
    test_acc_std = [final_results[name]['test_acc_std'] for name in names]
    labels_list = [labels[name] for name in names]
    bar_colors = [colors[name] for name in names]

    axs[0, 0].bar(labels_list, test_acc, yerr=test_acc_std, alpha=0.7, color=bar_colors, capsize=5)
    axs[0, 0].set_ylabel('Final Test Accuracy')
    axs[0, 0].set_title('Final Test Accuracy')
    axs[0, 0].grid(True, alpha=0.3, axis='y')

    # Convergence epochs
    conv_epochs = [final_results[name]['convergence_epoch'] for name in names]
    axs[0, 1].bar(labels_list, conv_epochs, alpha=0.7, color=bar_colors)
    axs[0, 1].set_ylabel('Epochs to 95% Accuracy')
    axs[0, 1].set_title('Convergence Speed')
    axs[0, 1].grid(True, alpha=0.3, axis='y')

    # Generalization gap
    gen_gap = [final_results[name]['gen_gap'] for name in names]
    gen_gap_std = [final_results[name]['gen_gap_std'] for name in names]
    axs[1, 0].bar(labels_list, gen_gap, yerr=gen_gap_std, alpha=0.7, color=bar_colors, capsize=5)
    axs[1, 0].set_ylabel('Generalization Gap')
    axs[1, 0].set_title('Generalization Gap')
    axs[1, 0].grid(True, alpha=0.3, axis='y')

    # Gradient variance
    grad_var = [final_results[name]['grad_var'] for name in names]
    grad_var_std = [final_results[name]['grad_var_std'] for name in names]
    axs[1, 1].bar(labels_list, grad_var, yerr=grad_var_std, alpha=0.7, color=bar_colors, capsize=5)
    axs[1, 1].set_ylabel('Gradient Variance')
    axs[1, 1].set_title('Gradient Variance')
    axs[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'{save_dir}/final_performance_summary.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nAll plots saved to {save_dir} directory")

    return final_results


# ---------------------------
# Main function
# ---------------------------
if __name__ == "__main__":
    # Run ablation experiment with 3 seeds
    avg_results = run_ablation_experiment()

    # Generate plots
    final_results = plot_results(avg_results)

    # Print final results summary
    print("\n" + "=" * 80)
    print("Final Results Summary (Mean ± Std)")
    print("=" * 80)
    labels = {
        'sp-m-sgd': 'SP-M-SGD',
        'spl-sgd': 'SPL-SGD',
        'sgdm': 'SGDM'
    }

    for name in final_results:
        print(f"\n{labels[name]}:")
        print(f"Test Accuracy: {final_results[name]['test_acc']:.4f} ± {final_results[name]['test_acc_std']:.4f}")
        print(f"Generalization Gap: {final_results[name]['gen_gap']:.4f} ± {final_results[name]['gen_gap_std']:.4f}")
        print(f"Convergence Epochs: {final_results[name]['convergence_epoch']}")
        print(f"Gradient Variance: {final_results[name]['grad_var']:.4f} ± {final_results[name]['grad_var_std']:.4f}")

    print("\n" + "=" * 80)
    print("Ablation experiment completed successfully!")