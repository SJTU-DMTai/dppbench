"""DPPBench adapter for pytorch-tabnet 4.1.0."""
import numpy as np
import torch

from .torch_tabular import TorchTabularModel


class TabNet(TorchTabularModel):
    def __init__(self, n_d=16, n_a=16, n_steps=3, gamma=1.3,
                 lambda_sparse=0.001, virtual_batch_size=128, **kwargs):
        super().__init__(**kwargs)
        self.n_d, self.n_a, self.n_steps = int(n_d), int(n_a), int(n_steps)
        self.gamma = float(gamma)
        self.lambda_sparse = float(lambda_sparse)
        self.virtual_batch_size = int(virtual_batch_size)

    def fit(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor

        X = self._to_array(X_train, fit=True)
        X, raw_y = self._sample_train(X, np.asarray(y_train).reshape(-1))
        if len(X) < 2:
            raise ValueError("TabNet requires at least two training rows")
        self._x_mean = X.mean(axis=0)
        self._x_std = X.std(axis=0)
        self._x_std[self._x_std < 1e-6] = 1.0
        X = (X - self._x_mean) / self._x_std
        y = self._prepare_y_train(raw_y)
        constructor = TabNetClassifier if self.task == "binary" else TabNetRegressor
        device = torch.device(self.device)
        if device.type == "cuda" and device.index is not None:
            torch.cuda.set_device(device)
        self.model = constructor(
            n_d=self.n_d, n_a=self.n_a, n_steps=self.n_steps,
            gamma=self.gamma, lambda_sparse=self.lambda_sparse,
            seed=self.seed, device_name=device.type,
            optimizer_fn=torch.optim.Adam,
            optimizer_params={"lr": self.lr, "weight_decay": self.weight_decay},
            mask_type="sparsemax", verbose=0,
        )
        target = y.astype(np.int64) if self.task == "binary" else y.reshape(-1, 1)
        # Keep full epoch budgets consistent with the other tabular neural models.
        # Choose batch partitions without singleton batches for batch normalization.
        batch_size = min(max(2, self.batch_size), len(X))
        while len(X) % batch_size == 1:
            batch_size += 1
        virtual_size = min(max(4, self.virtual_batch_size), batch_size)
        self.model.fit(
            X, target, max_epochs=self.epochs, patience=0,
            batch_size=batch_size, virtual_batch_size=virtual_size,
            num_workers=0, drop_last=False,
        )
        return self

    def predict(self, X):
        X = (self._to_array(X, fit=False) - self._x_mean) / self._x_std
        if self.task == "binary":
            index = list(self.model.classes_).index(1)
            return self.model.predict_proba(X)[:, index]
        return self.model.predict(X).reshape(-1) * self._y_std + self._y_mean

    def feature_importance(self):
        return dict(zip(self.feature_names, self.model.feature_importances_.tolist()))
