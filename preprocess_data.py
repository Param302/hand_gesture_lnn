import numpy as np
import pandas as pd
import os
import torch
from torch.utils.data import TensorDataset, DataLoader


def cut_in_seqs(data, seq_len, interleaved=False):
    X, y, t = data

    num_sequences = X.shape[0] // seq_len
    sequences = []

    for s in range(num_sequences):
        start = seq_len * s
        end = start + seq_len
        sequences.append((X[start:end], y[start:end], t[start:end]))

        if (interleaved and s < num_sequences - 1):
            start = seq_len * s + seq_len // 2
            end = start + seq_len
            sequences.append((X[start:end], y[start:end], t[start:end]))
    return sequences


def load_gesture_data(data_dir, seq_len=32):
    print("Loading gesture data...")
    print(f"Data directory: {data_dir}")

    files = [f for f in os.listdir(data_dir) if f.endswith("_va3.csv")]
    files.sort()

    labels = ('D', 'P', 'S', 'H', 'R')

    all_X, all_y, all_t = [], [], []

    for f in files:
        file_path = os.path.join(data_dir, f)
        print(f"Processing file: {file_path}")
        df = pd.read_csv(file_path)

        # extract features
        x_values = df.drop(columns=["Phase"]).values.astype(np.float32)

        # extract labels & do integer encoding
        y_values = df["Phase"].values
        y_encoded = np.array([labels.index(label)
                             for label in y_values], dtype=np.int64)

        # all time steps (dt) are 1.0 sec
        t_values = np.ones(len(x_values), dtype=np.float32)

        # windowing
        sequences = cut_in_seqs(
            (x_values, y_encoded, t_values), seq_len, interleaved=True)
        all_X.extend([seq[0] for seq in sequences])
        all_y.extend([seq[1] for seq in sequences])
        all_t.extend([seq[2] for seq in sequences])

    # Normalization
    X_tensor = torch.tensor(np.array(all_X))
    y_tensor = torch.tensor(np.array(all_y))
    t_tensor = torch.tensor(np.array(all_t))

    mean = X_tensor.mean(dim=(0, 1), keepdim=True)
    std = X_tensor.std(dim=(0, 1), keepdim=True)
    X_tensor = (X_tensor - mean) / std
    print(f"Preprocessing complete. Data shape: {X_tensor.shape}")

    return X_tensor, y_tensor, t_tensor


def create_dataloader(X, y, t, train_size=0.75, val_size=0.1, test_size=0.15, batch_size=32, shuffle=True):
    num_samples = X.shape[0]
    train_m = int(num_samples * train_size)
    val_m = int(num_samples * val_size)
    test_m = num_samples - train_m - val_m

    X_train, X_val, X_test = torch.split(X, [train_m, val_m, test_m])
    y_train, y_val, y_test = torch.split(y, [train_m, val_m, test_m])
    t_train, t_val, t_test = torch.split(t, [train_m, val_m, test_m])

    train_dataset = TensorDataset(X_train, y_train, t_train)
    val_dataset = TensorDataset(X_val, y_val, t_val)
    test_dataset = TensorDataset(X_test, y_test, t_test)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=shuffle)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    DATA_DIR = "D:/ML/Datasets/liquid_time_constant_networks/gesture"
    X, y, t = load_gesture_data(DATA_DIR, seq_len=32)
    print(f"Final data shapes - X: {X.shape}, y: {y.shape}, t: {t.shape}")

    train_loader, val_loader, test_loader = create_dataloader(
        X, y, t, batch_size=64)
    print(
        f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")

    for batch_X, batch_y, batch_t in train_loader:
        print(
            f"Batch X shape: {batch_X.shape}, Batch y shape: {batch_y.shape}, Batch t shape: {batch_t.shape}")
        print(f"Batch X sample: {batch_X[0]}")
        print(f"Batch y sample: {batch_y[0]}")
        print(f"Batch t sample: {batch_t[0]}")
        break  # just show the first batch
