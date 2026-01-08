import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models import ltc, lstm, ncp
from preprocess_data import load_gesture_data, create_dataloader


def train_model(model, train_loader, val_loader, num_epochs=50, learning_rate=0.001, device='cpu'):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        model.train()
        train_correct, train_total, train_loss = 0, 0, []
        val_correct, val_total, val_loss = 0, 0, []

        for batch_X, batch_y, batch_t in train_loader:
            batch_X, batch_y, batch_t = batch_X.to(
                device), batch_y.to(device), batch_t.to(device)

            optimizer.zero_grad()
            logits = model(batch_X, batch_t)

            loss = criterion(logits.view(-1, logits.size(-1)),
                             batch_y.view(-1).long())

            loss.backward()
            optimizer.step()

            train_loss.append(loss.item())

            # accuracy
            preds = torch.argmax(logits, dim=-1)
            train_correct += (preds == batch_y).sum().item()
            train_total += batch_y.numel()

        model.eval()

        with torch.no_grad():
            for batch_X, batch_y, batch_t in val_loader:
                batch_X, batch_y, batch_t = batch_X.to(
                    device), batch_y.to(device), batch_t.to(device)

                logits = model(batch_X, batch_t)

                loss = criterion(
                    logits.view(-1, logits.size(-1)), batch_y.view(-1).long())

                val_loss.append(loss.item())
                preds = torch.argmax(logits, dim=-1)
                val_correct += (preds == batch_y).sum().item()
                val_total += batch_y.numel()

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        logging.info(
            f"Epoch {epoch+1}/{num_epochs}, Train Loss: {np.mean(train_loss):.4f}, Train Acc: {train_acc:.4f}, Val Loss: {np.mean(val_loss):.4f}, Val Acc: {val_acc:.4f}")


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/ncp_training.log'),
            logging.StreamHandler()
        ]
    )

    DATA_DIR = "D:/ML/Datasets/liquid_time_constant_networks/gesture"
    X, y, t = load_gesture_data(DATA_DIR, seq_len=32)
    logging.info(f"Data shapes - X: {X.shape}, y: {y.shape}, t: {t.shape}")
    train_loader, val_loader, test_loader = create_dataloader(
        X, y, t, batch_size=64)
    logging.info(
        f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")
    input_size = X.shape[2]
    output_size = len(torch.unique(y))
    hidden_size = 64
    learning_rate = 0.01
    epochs = 100

    # Train LSTM Model
    # lstm_model = lstm.LSTMModel(input_size, hidden_size, output_size)
    # logging.info("Training LSTM Model")
    # train_model(lstm_model, train_loader, val_loader,
    #             num_epochs=epochs, learning_rate=learning_rate, device=device)

    # Train LTC Model
    # my_lnn = ltc.LTCModel(input_size, hidden_size, output_size)
    # logging.info("Training LTC Model")
    # train_model(my_lnn, train_loader, val_loader, num_epochs=epochs, learning_rate=learning_rate, device=device)
    
    # Train NCP Model
    ncp_model = ncp.NCPSModel(input_size, hidden_size, output_size)
    logging.info("Training NCP Model")
    train_model(ncp_model, train_loader, val_loader, num_epochs=epochs, learning_rate=learning_rate, device=device)
    
    # save the trained model
    # torch.save(lstm_model.state_dict(), 'models/checkpoints/lstm/lstm_epoch_100.pth')
    # torch.save(my_lnn.state_dict(), 'models/checkpoints/lnn/ltc_epoch_100.pth')
    torch.save(ncp_model.state_dict(), 'models/checkpoints/ncp/ncp_epoch_100.pth')