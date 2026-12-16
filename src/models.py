"""Model implementations used by the training notebook."""

import numpy as np


class SpectrogramCNNClassifier:
    """Small PyTorch CNN classifier for 2D spectrogram-like representations."""

    def __init__(
        self,
        epochs=15,
        batch_size=64,
        learning_rate=0.001,
        random_state=42,
        device="cpu",
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.device = device

    @staticmethod
    def _torch():
        try:
            import torch
        except ImportError as error:
            raise ImportError(
                "The CNN model requires PyTorch. Install project dependencies "
                "with `python -m pip install -r requirements.txt`."
            ) from error
        return torch

    @staticmethod
    def _network(torch, class_count):
        class Network(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.Sequential(
                    torch.nn.Conv2d(1, 16, kernel_size=3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2),
                    torch.nn.Conv2d(16, 32, kernel_size=3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.AdaptiveAvgPool2d((4, 4)),
                    torch.nn.Flatten(),
                    torch.nn.Linear(32 * 4 * 4, class_count),
                )

            def forward(self, inputs):
                return self.layers(inputs)

        return Network()

    @staticmethod
    def _validate_features(features):
        try:
            raw_features = np.asarray(features)
            if np.iscomplexobj(raw_features):
                raise ValueError("Expected real-valued CNN features")
            features = np.asarray(raw_features, dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise ValueError("Expected numeric CNN features") from error
        if (
            features.ndim != 3
            or not len(features)
            or features.shape[1] < 2
            or features.shape[2] < 2
        ):
            raise ValueError(
                "Expected CNN features shaped (samples, rows, columns), "
                "with at least two rows and columns"
            )
        if not np.isfinite(features).all():
            raise ValueError("Expected finite CNN features")
        return features

    def fit(self, features, labels):
        torch = self._torch()
        features = self._validate_features(features)
        labels = np.asarray(labels)
        if labels.ndim != 1 or len(labels) != len(features):
            raise ValueError("Expected one label for each CNN feature")
        if self.epochs <= 0 or self.batch_size <= 0 or self.learning_rate <= 0:
            raise ValueError("epochs, batch_size, and learning_rate must be positive")

        self.classes_, encoded_labels = np.unique(labels, return_inverse=True)
        torch.manual_seed(self.random_state)
        device = torch.device(self.device)
        network = self._network(torch, len(self.classes_)).to(device)
        tensor_features = torch.from_numpy(
            np.ascontiguousarray(features[:, np.newaxis, :, :])
        )
        tensor_labels = torch.from_numpy(encoded_labels.astype(np.int64))
        generator = torch.Generator().manual_seed(self.random_state)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(tensor_features, tensor_labels),
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )
        class_counts = np.bincount(encoded_labels, minlength=len(self.classes_))
        class_weights = len(labels) / (len(self.classes_) * class_counts)
        loss_function = torch.nn.CrossEntropyLoss(
            weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        )
        optimizer = torch.optim.Adam(network.parameters(), lr=self.learning_rate)

        network.train()
        for _ in range(self.epochs):
            for batch_features, batch_labels in loader:
                batch_features = batch_features.to(device)
                batch_labels = batch_labels.to(device)
                optimizer.zero_grad()
                loss = loss_function(network(batch_features), batch_labels)
                loss.backward()
                optimizer.step()

        self.n_features_in_ = features.shape[1:]
        self.state_dict_ = {
            name: value.detach().cpu().numpy()
            for name, value in network.state_dict().items()
        }
        return self

    def predict_proba(self, features):
        torch = self._torch()
        features = self._validate_features(features)
        if features.shape[1:] != self.n_features_in_:
            raise ValueError(
                f"Expected CNN feature shape {self.n_features_in_}, "
                f"got {features.shape[1:]}"
            )

        device = torch.device(self.device)
        network = self._network(torch, len(self.classes_)).to(device)
        network.load_state_dict(
            {
                name: torch.as_tensor(value, device=device)
                for name, value in self.state_dict_.items()
            }
        )
        network.eval()
        tensor_features = torch.from_numpy(
            np.ascontiguousarray(features[:, np.newaxis, :, :])
        ).to(device)
        batches = []
        with torch.no_grad():
            for start in range(0, len(tensor_features), self.batch_size):
                logits = network(tensor_features[start:start + self.batch_size])
                batches.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(batches)

    def predict(self, features):
        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]
