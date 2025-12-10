import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
import os

# Configure plot style
plt.style.use('seaborn-v0_8-paper')
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 16

# Create custom color map
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
cmap = LinearSegmentedColormap.from_list('custom', colors, N=5)

# Data
data = {
    'mnist': {
        'test_acc': {
            'sp-m-sgd': {'mean': 0.9922, 'std': 0.0006},
            'sgdm': {'mean': 0.9922, 'std': 0.0001},
            'spl-sgd': {'mean': 0.9904, 'std': 0.0007}
        },
        'generalization_gap': {
            'sp-m-sgd': {'mean': 0.0065, 'std': 0.0003},
            'sgdm': {'mean': 0.0078, 'std': 0.0001},
            'spl-sgd': {'mean': 0.0077, 'std': 0.0008}
        }
    },
    'cifar10': {
        'test_acc': {
            'sp-m-sgd': {'mean': 0.8815, 'std': 0.0019},
            'sgdm': {'mean': 0.8823, 'std': 0.0029},
            'spl-sgd': {'mean': 0.8231, 'std': 0.0022}
        },
        'generalization_gap': {
            'sp-m-sgd': {'mean': 0.0423, 'std': 0.0010},
            'sgdm': {'mean': 0.0504, 'std': 0.0035},
            'spl-sgd': {'mean': 0.0009, 'std': 0.0019}
        },
        'gradient_variance': {
            'sp-m-sgd': {'mean': 5.7107, 'std': 0.0269},
            'sgdm': {'mean': 5.6625, 'std': 0.0309},
            'spl-sgd': {'mean': 11.2805, 'std': 0.0801}
        }
    }
}

# Significance test results
significance_results = {
    'mnist': {
        ('sp-m-sgd', 'sgdm', 'test_acc'): False,
        ('sp-m-sgd', 'sgdm', 'generalization_gap'): True,
        ('sp-m-sgd', 'spl-sgd', 'test_acc'): True,
        ('sp-m-sgd', 'spl-sgd', 'generalization_gap'): False
    },
    'cifar10': {
        ('sp-m-sgd', 'sgdm', 'test_acc'): False,
        ('sp-m-sgd', 'sgdm', 'generalization_gap'): True,
        ('sp-m-sgd', 'sgdm', 'gradient_variance'): False,
        ('sp-m-sgd', 'spl-sgd', 'test_acc'): True,
        ('sp-m-sgd', 'spl-sgd', 'generalization_gap'): True,
        ('sp-m-sgd', 'spl-sgd', 'gradient_variance'): True
    }
}

# P-values for significance markers
p_values = {
    'mnist': {
        ('sp-m-sgd', 'sgdm', 'test_acc'): 0.8736,
        ('sp-m-sgd', 'sgdm', 'generalization_gap'): 0.0343,
        ('sp-m-sgd', 'spl-sgd', 'test_acc'): 0.0103,
        ('sp-m-sgd', 'spl-sgd', 'generalization_gap'): 0.2388
    },
    'cifar10': {
        ('sp-m-sgd', 'sgdm', 'test_acc'): 0.1054,
        ('sp-m-sgd', 'sgdm', 'generalization_gap'): 0.0168,
        ('sp-m-sgd', 'sgdm', 'gradient_variance'): 0.3898,
        ('sp-m-sgd', 'spl-sgd', 'test_acc'): 0.0000,
        ('sp-m-sgd', 'spl-sgd', 'generalization_gap'): 0.0007,
        ('sp-m-sgd', 'spl-sgd', 'gradient_variance'): 0.0001
    }
}


def get_significance_marker(p_value):
    """Return appropriate significance marker based on p-value"""
    if p_value < 0.001:
        return '***'
    elif p_value < 0.01:
        return '**'
    elif p_value < 0.05:
        return '*'
    else:
        return 'ns'


def create_significance_table():
    """Create a table with significance test results"""
    import pandas as pd

    # Create data for the table
    table_data = []

    # Add MNIST results
    for metric in ['test_acc', 'generalization_gap']:
        for opt1, opt2 in [('sp-m-sgd', 'sgdm'), ('sp-m-sgd', 'spl-sgd')]:
            significant = significance_results['mnist'][(opt1, opt2, metric)]
            p_val = p_values['mnist'][(opt1, opt2, metric)]
            marker = get_significance_marker(p_val)

            table_data.append({
                'Dataset': 'MNIST',
                'Metric': metric.replace('_', ' ').title(),
                'Comparison': f"{opt1} vs {opt2}",
                'Significant': 'Yes' if significant else 'No',
                'p-value': f"{p_val:.4f}",
                'Significance Marker': marker
            })

    # Add CIFAR-10 results
    for metric in ['test_acc', 'generalization_gap', 'gradient_variance']:
        for opt1, opt2 in [('sp-m-sgd', 'sgdm'), ('sp-m-sgd', 'spl-sgd')]:
            significant = significance_results['cifar10'][(opt1, opt2, metric)]
            p_val = p_values['cifar10'][(opt1, opt2, metric)]
            marker = get_significance_marker(p_val)

            table_data.append({
                'Dataset': 'CIFAR-10',
                'Metric': metric.replace('_', ' ').title(),
                'Comparison': f"{opt1} vs {opt2}",
                'Significant': 'Yes' if significant else 'No',
                'p-value': f"{p_val:.4f}",
                'Significance Marker': marker
            })

    # Create DataFrame
    df = pd.DataFrame(table_data)

    # Save as CSV
    df.to_csv('significance_test_results.csv', index=False)

    # Save as LaTeX table
    with open('significance_test_results.tex', 'w') as f:
        f.write(df.to_latex(index=False, caption='Significance Test Results', label='tab:significance_results'))

    print("Significance test results table saved as CSV and LaTeX files.")
    return df


def create_mnist_figure(chart_type='bar'):
    """Create a single figure for MNIST dataset with subplots"""
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    # Test Accuracy subplot
    optimizers = ['sp-m-sgd', 'sgdm', 'spl-sgd']
    x = np.arange(len(optimizers))

    means = [data['mnist']['test_acc'][opt]['mean'] for opt in optimizers]
    stds = [data['mnist']['test_acc'][opt]['std'] for opt in optimizers]

    if chart_type == 'bar':
        axs[0].bar(x, means, yerr=stds, capsize=5, color=colors[:3])
    elif chart_type == 'box':
        # For box plot, we need to simulate sample data
        samples = []
        for mean, std in zip(means, stds):
            samples.append(np.random.normal(mean, std, 100))
        axs[0].boxplot(samples, labels=optimizers, patch_artist=True,
                       boxprops=dict(facecolor='lightblue'))

    axs[0].set_xlabel('Optimizer')
    axs[0].set_ylabel('Test Accuracy')
    axs[0].set_title('MNIST - Test Accuracy')
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(optimizers)
    axs[0].grid(True, alpha=0.3)

    # Add significance markers for test accuracy
    for i, (opt1, opt2) in enumerate([('sp-m-sgd', 'sgdm'), ('sp-m-sgd', 'spl-sgd')]):
        if significance_results['mnist'][(opt1, opt2, 'test_acc')]:
            idx1 = optimizers.index(opt1)
            idx2 = optimizers.index(opt2)
            max_val = max(means[idx1] + stds[idx1], means[idx2] + stds[idx2])
            marker = get_significance_marker(p_values['mnist'][(opt1, opt2, 'test_acc')])
            axs[0].text((idx1 + idx2) / 2, max_val + 0.001, marker, ha='center', fontsize=12, fontweight='bold')

    # Generalization Gap subplot
    means = [data['mnist']['generalization_gap'][opt]['mean'] for opt in optimizers]
    stds = [data['mnist']['generalization_gap'][opt]['std'] for opt in optimizers]

    if chart_type == 'bar':
        axs[1].bar(x, means, yerr=stds, capsize=5, color=colors[:3])
    elif chart_type == 'box':
        samples = []
        for mean, std in zip(means, stds):
            samples.append(np.random.normal(mean, std, 100))
        axs[1].boxplot(samples, labels=optimizers, patch_artist=True,
                       boxprops=dict(facecolor='lightgreen'))

    axs[1].set_xlabel('Optimizer')
    axs[1].set_ylabel('Generalization Gap')
    axs[1].set_title('MNIST - Generalization Gap')
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(optimizers)
    axs[1].grid(True, alpha=0.3)

    # Add significance markers for generalization gap
    for i, (opt1, opt2) in enumerate([('sp-m-sgd', 'sgdm'), ('sp-m-sgd', 'spl-sgd')]):
        if significance_results['mnist'][(opt1, opt2, 'generalization_gap')]:
            idx1 = optimizers.index(opt1)
            idx2 = optimizers.index(opt2)
            max_val = max(means[idx1] + stds[idx1], means[idx2] + stds[idx2])
            marker = get_significance_marker(p_values['mnist'][(opt1, opt2, 'generalization_gap')])
            axs[1].text((idx1 + idx2) / 2, max_val + 0.0005, marker, ha='center', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'mnist_significance_results_{chart_type}.pdf', dpi=300, bbox_inches='tight')
    plt.close()


def create_cifar10_figure(chart_type='bar'):
    """Create a single figure for CIFAR-10 dataset with subplots"""
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))

    # Test Accuracy subplot
    optimizers = ['sp-m-sgd', 'sgdm', 'spl-sgd']
    x = np.arange(len(optimizers))

    means = [data['cifar10']['test_acc'][opt]['mean'] for opt in optimizers]
    stds = [data['cifar10']['test_acc'][opt]['std'] for opt in optimizers]

    if chart_type == 'bar':
        axs[0].bar(x, means, yerr=stds, capsize=5, color=colors[:3])
    elif chart_type == 'box':
        samples = []
        for mean, std in zip(means, stds):
            samples.append(np.random.normal(mean, std, 100))
        axs[0].boxplot(samples, labels=optimizers, patch_artist=True,
                       boxprops=dict(facecolor='lightblue'))

    axs[0].set_xlabel('Optimizer')
    axs[0].set_ylabel('Test Accuracy')
    axs[0].set_title('CIFAR-10 - Test Accuracy')
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(optimizers)
    axs[0].grid(True, alpha=0.3)

    # Add significance markers for test accuracy
    for i, (opt1, opt2) in enumerate([('sp-m-sgd', 'sgdm'), ('sp-m-sgd', 'spl-sgd')]):
        if significance_results['cifar10'][(opt1, opt2, 'test_acc')]:
            idx1 = optimizers.index(opt1)
            idx2 = optimizers.index(opt2)
            max_val = max(means[idx1] + stds[idx1], means[idx2] + stds[idx2])
            marker = get_significance_marker(p_values['cifar10'][(opt1, opt2, 'test_acc')])
            axs[0].text((idx1 + idx2) / 2, max_val + 0.01, marker, ha='center', fontsize=12, fontweight='bold')

    # Generalization Gap subplot
    means = [data['cifar10']['generalization_gap'][opt]['mean'] for opt in optimizers]
    stds = [data['cifar10']['generalization_gap'][opt]['std'] for opt in optimizers]

    if chart_type == 'bar':
        axs[1].bar(x, means, yerr=stds, capsize=5, color=colors[:3])
    elif chart_type == 'box':
        samples = []
        for mean, std in zip(means, stds):
            samples.append(np.random.normal(mean, std, 100))
        axs[1].boxplot(samples, labels=optimizers, patch_artist=True,
                       boxprops=dict(facecolor='lightgreen'))

    axs[1].set_xlabel('Optimizer')
    axs[1].set_ylabel('Generalization Gap')
    axs[1].set_title('CIFAR-10 - Generalization Gap')
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(optimizers)
    axs[1].grid(True, alpha=0.3)

    # Add significance markers for generalization gap
    for i, (opt1, opt2) in enumerate([('sp-m-sgd', 'sgdm'), ('sp-m-sgd', 'spl-sgd')]):
        if significance_results['cifar10'][(opt1, opt2, 'generalization_gap')]:
            idx1 = optimizers.index(opt1)
            idx2 = optimizers.index(opt2)
            max_val = max(means[idx1] + stds[idx1], means[idx2] + stds[idx2])
            marker = get_significance_marker(p_values['cifar10'][(opt1, opt2, 'generalization_gap')])
            axs[1].text((idx1 + idx2) / 2, max_val + 0.005, marker, ha='center', fontsize=12, fontweight='bold')

    # Gradient Variance subplot
    means = [data['cifar10']['gradient_variance'][opt]['mean'] for opt in optimizers]
    stds = [data['cifar10']['gradient_variance'][opt]['std'] for opt in optimizers]

    if chart_type == 'bar':
        axs[2].bar(x, means, yerr=stds, capsize=5, color=colors[:3])
    elif chart_type == 'box':
        samples = []
        for mean, std in zip(means, stds):
            samples.append(np.random.normal(mean, std, 100))
        axs[2].boxplot(samples, labels=optimizers, patch_artist=True,
                       boxprops=dict(facecolor='lightcoral'))

    axs[2].set_xlabel('Optimizer')
    axs[2].set_ylabel('Gradient Variance')
    axs[2].set_title('CIFAR-10 - Gradient Variance')
    axs[2].set_xticks(x)
    axs[2].set_xticklabels(optimizers)
    axs[2].grid(True, alpha=0.3)

    # Add significance markers for gradient variance
    for i, (opt1, opt2) in enumerate([('sp-m-sgd', 'sgdm'), ('sp-m-sgd', 'spl-sgd')]):
        if significance_results['cifar10'][(opt1, opt2, 'gradient_variance')]:
            idx1 = optimizers.index(opt1)
            idx2 = optimizers.index(opt2)
            max_val = max(means[idx1] + stds[idx1], means[idx2] + stds[idx2])
            marker = get_significance_marker(p_values['cifar10'][(opt1, opt2, 'gradient_variance')])
            axs[2].text((idx1 + idx2) / 2, max_val + 0.2, marker, ha='center', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'cifar10_significance_results_{chart_type}.pdf', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """Main function to generate all figures and tables"""
    # Create significance test results table
    create_significance_table()

    # Create figures with different chart types
    for chart_type in ['bar', 'box']:
        create_mnist_figure(chart_type)
        create_cifar10_figure(chart_type)

    print("Figures generated successfully!")
    print("MNIST figures saved as 'mnist_significance_results_bar.pdf' and 'mnist_significance_results_box.pdf'")
    print("CIFAR-10 figures saved as 'cifar10_significance_results_bar.pdf' and 'cifar10_significance_results_box.pdf'")
    print("Significance test results saved as 'significance_test_results.csv' and 'significance_test_results.tex'")


if __name__ == "__main__":
    main()