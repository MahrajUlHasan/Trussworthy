"""A small PyTorch network wrapped as a scikit-learn classifier, so it reuses the same pipeline, CV and MLflow logging."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.class_weight import compute_class_weight


class TorchMLP(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=(256, 128), dropout=0.2, epochs=60, lr=1e-3, weight_decay=1e-4, batch_size=256, seed=0):
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.seed = seed

    def _net(self, n_in: int, n_out: int) -> torch.nn.Sequential:
        layers, size = [], n_in
        for h in self.hidden:
            layers += [torch.nn.Linear(size, h), torch.nn.ReLU(), torch.nn.Dropout(self.dropout)]
            size = h
        return torch.nn.Sequential(*layers, torch.nn.Linear(size, n_out))

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.classes_, target = np.unique(y, return_inverse=True)
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        target = torch.as_tensor(target)
        net = self._net(X.shape[1], len(self.classes_))
        # Same idea as class_weight="balanced" in the other models: mistakes on rare classes cost more.
        weight = compute_class_weight("balanced", classes=np.arange(len(self.classes_)), y=target.numpy())
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.as_tensor(weight, dtype=torch.float32))
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        shuffle = torch.Generator().manual_seed(self.seed)
        net.train()
        for _ in range(self.epochs):
            for batch in torch.randperm(len(X), generator=shuffle).split(self.batch_size):
                optimizer.zero_grad()
                loss_fn(net(X[batch]), target[batch]).backward()
                optimizer.step()
        # Plain numpy weights save safely with skops and keep torch objects out of the saved model.
        self.weights_ = [w.detach().numpy().copy() for w in net.state_dict().values()]
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X) -> np.ndarray:
        net = self._net(self.n_features_in_, len(self.classes_))
        net.load_state_dict(dict(zip(net.state_dict(), map(torch.as_tensor, self.weights_))))
        net.eval()  # turns dropout off
        with torch.no_grad():
            return torch.softmax(net(torch.as_tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
