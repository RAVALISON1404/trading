import pandas as pd
import torch
from torch.utils.data import Dataset


class TimeSeriesDataset(Dataset):
    """Dataset for supervised sequence modeling.

    Inputs:
    - df: pandas DataFrame with features and target column 'target'
    - seq_len: number of timesteps in input sequence
    - feature_cols: list of feature column names (if None, use all except 'target')
    """
    def __init__(self, df: pd.DataFrame, seq_len: int = 64, feature_cols=None, target_col: str = 'target'):
        self.df = df.copy()
        self.seq_len = seq_len
        if feature_cols is None:
            feature_cols = [c for c in df.columns if c != target_col]
        self.feature_cols = feature_cols
        self.target_col = target_col

        # ensure numeric
        self.X = self.df[self.feature_cols].astype(float).values
        self.y = self.df[self.target_col].astype(int).values

    def __len__(self):
        return max(0, len(self.df) - self.seq_len)

    def __getitem__(self, idx):
        x = self.X[idx:idx + self.seq_len]
        y = self.y[idx + self.seq_len]
        # return tensors
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

