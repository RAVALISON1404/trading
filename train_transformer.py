import argparse
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.optim import Adam
from dataset import TimeSeriesDataset
from model_transformer import TransformerClassifier
import pandas as pd
from sklearn.model_selection import train_test_split
import os
from patterns_advanced import extract_advanced_patterns
from patterns_local import candlestick_patterns


def collate_fn(batch):
    xs, ys = zip(*batch)
    xs = torch.stack(xs)
    ys = torch.stack(ys)
    return xs, ys


def train(data_csv='XAUUSD_1.csv', seq_len=64, batch_size=64, epochs=5, lr=1e-4, device=None, use_patterns=True):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        # allow passing string like 'cuda' or 'cpu'
        device = torch.device(device if torch.cuda.is_available() or 'cpu' else 'cpu')

    print('Using device:', device)

    df = pd.read_csv(data_csv)
    df['time'] = pd.to_datetime(df['time'])
    df.set_index('time', inplace=True)

    # basic preprocessing: dropna
    df = df.dropna()

    # add pattern features
    if use_patterns:
        try:
            adv = extract_advanced_patterns(df)
            df = pd.concat([df, adv], axis=1)
        except Exception as e:
            print('Warning: failed to extract advanced patterns:', e)
        try:
            cs = candlestick_patterns(df)
            df = pd.concat([df, cs], axis=1)
        except Exception as e:
            print('Warning: failed to extract candlestick patterns:', e)

    # ensure target
    if 'target' not in df.columns:
        df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
        df.dropna(inplace=True)

    # keep only numeric features for model
    non_feature_cols = ['target']
    feature_cols = [c for c in df.columns if c not in non_feature_cols and pd.api.types.is_numeric_dtype(df[c])]

    # split
    train_df, val_df = train_test_split(df, test_size=0.2, shuffle=False)

    train_ds = TimeSeriesDataset(train_df, seq_len=seq_len, feature_cols=feature_cols)
    val_ds = TimeSeriesDataset(val_df, seq_len=seq_len, feature_cols=feature_cols)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = TransformerClassifier(input_dim=len(feature_cols), num_classes=2)
    model.to(device)

    opt = Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs+1):
        model.train()
        total_loss = 0.0
        total = 0
        correct = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)
        print(f"Epoch {epoch} Train loss: {total_loss/total:.4f} Acc: {correct/total:.4f}")

        # validation
        model.eval()
        vtotal = 0
        vcorrect = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                preds = logits.argmax(dim=1)
                vcorrect += (preds == yb).sum().item()
                vtotal += xb.size(0)
        print(f"Epoch {epoch} Val Acc: {vcorrect/vtotal:.4f}")

    # save model
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/transformer_classifier.pt')
    print('Model saved to models/transformer_classifier.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='XAUUSD_1.csv')
    parser.add_argument('--seq_len', type=int, default=64)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', default=None, help="'cuda' or 'cpu' or None for auto")
    parser.add_argument('--no-patterns', action='store_true', help='Disable advanced pattern features')
    args = parser.parse_args()
    train(data_csv=args.data, seq_len=args.seq_len, batch_size=args.batch, epochs=args.epochs, lr=args.lr, device=args.device, use_patterns=not args.no_patterns)
