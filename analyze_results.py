import re
import matplotlib.pyplot as plt
import numpy as np

# Parse log files
def parse_log_file(filepath):
    train_loss, val_loss = [], []
    train_acc, val_acc = [], []
    epochs = []
    
    with open(filepath, 'r') as f:
        for line in f:
            if 'Epoch' in line and 'Train Loss' in line:
                # Extract epoch number
                epoch_match = re.search(r'Epoch (\d+)/\d+', line)
                if epoch_match:
                    epochs.append(int(epoch_match.group(1)))
                
                # Extract metrics
                train_loss_match = re.search(r'Train Loss: ([\d.]+)', line)
                train_acc_match = re.search(r'Train Acc: ([\d.]+)', line)
                val_loss_match = re.search(r'Val Loss: ([\d.]+)', line)
                val_acc_match = re.search(r'Val Acc: ([\d.]+)', line)
                
                if train_loss_match:
                    train_loss.append(float(train_loss_match.group(1)))
                if train_acc_match:
                    train_acc.append(float(train_acc_match.group(1)))
                if val_loss_match:
                    val_loss.append(float(val_loss_match.group(1)))
                if val_acc_match:
                    val_acc.append(float(val_acc_match.group(1)))
    
    return epochs, train_loss, train_acc, val_loss, val_acc

# Parse all three log files
lstm_data = parse_log_file('logs/lstm_training.log')
ltc_data = parse_log_file('logs/lnn_training.log')  # LTC is in lnn_training.log
ncp_data = parse_log_file('logs/ncp_training.log')

# Create the plot
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Hand Gesture Segmentation - Model Training Comparison', fontsize=16, fontweight='bold')

models = [
    ('LSTM', lstm_data, 'blue'),
    ('LTC', ltc_data, 'green'),
    ('NCP', ncp_data, 'red')
]

# Plot Loss (First Row)
for idx, (model_name, data, color) in enumerate(models):
    epochs, train_loss, train_acc, val_loss, val_acc = data
    ax = axes[0, idx]
    
    ax.plot(epochs, train_loss, label='Train Loss', color=color, linewidth=2, alpha=0.7)
    ax.plot(epochs, val_loss, label='Val Loss', color=color, linewidth=2, linestyle='--', alpha=0.7)
    ax.set_title(f'{model_name} - Loss', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, 100)

# Plot Accuracy (Second Row)
for idx, (model_name, data, color) in enumerate(models):
    epochs, train_loss, train_acc, val_loss, val_acc = data
    ax = axes[1, idx]
    
    ax.plot(epochs, train_acc, label='Train Accuracy', color=color, linewidth=2, alpha=0.7)
    ax.plot(epochs, val_acc, label='Val Accuracy', color=color, linewidth=2, linestyle='--', alpha=0.7)
    ax.set_title(f'{model_name} - Accuracy', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, 100)
    ax.set_ylim(0, 1)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'model_comparison.png'")

# Print final metrics summary
print("\n" + "="*60)
print("FINAL METRICS SUMMARY (Epoch 100)")
print("="*60)
for model_name, data, _ in models:
    epochs, train_loss, train_acc, val_loss, val_acc = data
    print(f"\n{model_name}:")
    print(f"  Train Loss: {train_loss[-1]:.4f} | Train Acc: {train_acc[-1]:.4f}")
    print(f"  Val Loss:   {val_loss[-1]:.4f} | Val Acc:   {val_acc[-1]:.4f}")
print("="*60)

plt.show()