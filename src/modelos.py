"""Model interface shared by the baseline, the Keras network and the tuning tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from sklearn.linear_model import LogisticRegression


@runtime_checkable
class ModeloRiesgo(Protocol):
    """Anything that can be trained and asked for stroke probabilities.

    Implementations: scikit-learn logistic regression (E-04) and the Keras
    wrapper (E-05). Both must return probabilities of the positive class (1).
    """

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ModeloRiesgo":
        """Train the model.

        Args:
            X: Feature matrix from ``preprocesar``.
            y: Binary target (``0`` or ``1``), shape ``(n,)``.

        Returns:
            The fitted model (``self``).
        """
        ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the probability of the positive class.

        Args:
            X: Feature matrix from ``preprocesar``.

        Returns:
            Array of shape ``(n,)`` with values in ``[0, 1]``.
        """
        ...


class RegresionLogisticaRiesgo:
    """Baseline: logistic regression with ``class_weight='balanced'`` (ADR-001).

    The class weights are computed by scikit-learn from the labels received in
    ``fit``, so they only depend on the training split.
    """

    def __init__(self, semilla: int = 42, max_iter: int = 1000) -> None:
        """Create an unfitted model.

        Args:
            semilla: Random seed passed to scikit-learn for reproducibility.
            max_iter: Maximum number of solver iterations.
        """
        self._modelo = LogisticRegression(
            class_weight="balanced",
            random_state=semilla,
            max_iter=max_iter,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegresionLogisticaRiesgo":
        """Train the logistic regression on the training split.

        Args:
            X: Feature matrix from ``preprocesar`` (fitted on the same training split).
            y: Binary target (``0`` or ``1``), shape ``(n,)``.

        Returns:
            The fitted model (``self``).
        """
        self._modelo.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the probability of the positive class (``stroke == 1``).

        Args:
            X: Feature matrix from ``preprocesar``.

        Returns:
            Array of shape ``(n,)`` with values in ``[0, 1]``.

        Raises:
            sklearn.exceptions.NotFittedError: If called before ``fit``.
        """
        return self._modelo.predict_proba(X)[:, 1]

    def coeficientes(self) -> np.ndarray:
        """Return the fitted coefficients, one per encoded feature.

        Raises:
            sklearn.exceptions.NotFittedError: If called before ``fit``.
        """
        return self._modelo.coef_.ravel()


def calcular_class_weight(y: np.ndarray) -> dict[int, float]:
    """Return inverse-frequency weights for the two classes (ADR-001).

    Same formula as scikit-learn's ``class_weight="balanced"``: each class
    receives ``n_samples / (n_classes * n_samples_class)``. ADR-001 uses these
    weights in training instead of resampling the data.

    Args:
        y: Binary target (``0`` or ``1``).

    Returns:
        Dictionary ``{0: weight_0, 1: weight_1}``.

    Raises:
        ValueError: If ``y`` does not contain exactly two classes.
    """
    y = np.asarray(y).ravel()
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError("Se esperaban dos clases (0 y 1) para calcular los pesos.")
    total = len(y)
    return {
        int(label): float(total / (len(classes) * count))
        for label, count in zip(classes, counts)
    }


class RedDensa:
    """Dense Keras network that implements :class:`ModeloRiesgo`.

    Covers the E-05 requirements: L2 regularisation, dropout, EarlyStopping and
    loss curves. Class weights follow ADR-001 (``class_weight`` and threshold
    tuning, without resampling).

    The Keras import happens inside the methods so that importing this module
    (for example, from the contract tests) does not load TensorFlow.
    """

    def __init__(
        self,
        hidden_units: tuple[int, ...] = (64, 32),
        dropout: float = 0.3,
        l2: float = 1e-4,
        learning_rate: float = 1e-3,
        epochs: int = 100,
        batch_size: int = 32,
        patience: int = 10,
        class_weight: str | dict[int, float] | None = "balanced",
        random_seed: int = 42,
        verbose: int = 0,
    ) -> None:
        """Configure the network without building it yet.

        Args:
            hidden_units: Units of each hidden ``Dense`` layer, in order.
            dropout: Dropout rate applied after every hidden layer.
            l2: L2 penalty applied to the kernels of the hidden layers.
            learning_rate: Adam learning rate.
            epochs: Maximum number of training epochs.
            batch_size: Mini-batch size.
            patience: Epochs without improvement before EarlyStopping.
            class_weight: ``"balanced"``, an explicit ``{0: w0, 1: w1}``
                dictionary, or ``None`` to train without class weights.
            random_seed: Seed used to make training reproducible.
            verbose: Keras verbosity (``0`` is silent).
        """
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.l2 = l2
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.class_weight = class_weight
        self.random_seed = random_seed
        self.verbose = verbose

        self.model: Any | None = None
        self.history: Any | None = None

    def _construir(self, n_features: int) -> Any:
        """Build and compile the Keras model for ``n_features`` inputs."""
        import keras
        from keras import layers, regularizers

        model = keras.Sequential(name="red_densa")
        model.add(keras.Input(shape=(n_features,)))
        for units in self.hidden_units:
            model.add(
                layers.Dense(
                    units,
                    activation="relu",
                    kernel_regularizer=regularizers.l2(self.l2),
                )
            )
            model.add(layers.Dropout(self.dropout))

        model.add(layers.Dense(1, activation="sigmoid"))
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="binary_crossentropy",
            metrics=[keras.metrics.AUC(name="auc")],
        )
        return model

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "RedDensa":
        """Train the network, using a validation set for EarlyStopping.

        Args:
            X: Training feature matrix from ``preprocesar``.
            y: Binary target for ``X``, shape ``(n,)``.
            X_val: Optional validation features. If omitted, Keras reserves the
                last 20 % of the training rows for validation.
            y_val: Validation target, required together with ``X_val``.

        Returns:
            The fitted instance (``self``).

        Raises:
            ValueError: If only one of ``X_val``/``y_val`` is given, or if
                ``class_weight`` is an unknown string.
        """
        import keras

        X = np.asarray(X, dtype="float32")
        y = np.asarray(y, dtype="float32").ravel()

        if (X_val is None) != (y_val is None):
            raise ValueError("X_val e y_val deben pasarse juntos.")

        keras.utils.set_random_seed(self.random_seed)
        self.model = self._construir(X.shape[1])

        validation_data = None
        validation_split = 0.0
        if X_val is not None:
            validation_data = (
                np.asarray(X_val, dtype="float32"),
                np.asarray(y_val, dtype="float32").ravel(),
            )
        else:
            validation_split = 0.2

        weights = self.class_weight
        if isinstance(weights, str):
            if weights != "balanced":
                raise ValueError("class_weight debe ser 'balanced', un diccionario o None.")
            weights = calcular_class_weight(y)

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=self.patience,
                restore_best_weights=True,
            )
        ]

        self.history = self.model.fit(
            X,
            y,
            validation_data=validation_data,
            validation_split=validation_split,
            epochs=self.epochs,
            batch_size=self.batch_size,
            class_weight=weights,
            callbacks=callbacks,
            verbose=self.verbose,
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the probability of stroke for each row of ``X``.

        Args:
            X: Feature matrix from ``preprocesar``.

        Returns:
            Array of shape ``(n,)`` with values in ``[0, 1]``.

        Raises:
            RuntimeError: If the network has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError("La red debe entrenarse antes de predecir.")
        X = np.asarray(X, dtype="float32")
        return np.asarray(self.model.predict(X, verbose=0)).ravel()


def guardar_curvas_perdida(historial: Any, ruta: Path) -> Path:
    """Save the training and validation loss curves as a PNG.

    Args:
        historial: Keras ``History`` returned by :meth:`RedDensa.fit`, or any
            object with an equivalent ``history`` dictionary.
        ruta: Destination ``.png`` path. Parent folders are created if missing.

    Returns:
        The path that was written.

    Raises:
        ValueError: If the history does not contain a ``loss`` series.
    """
    import matplotlib.pyplot as plt

    data = getattr(historial, "history", historial)
    if "loss" not in data:
        raise ValueError("El historial no contiene la curva de pérdida ('loss').")

    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(data["loss"], label="entrenamiento")
    if "val_loss" in data:
        ax.plot(data["val_loss"], label="validación")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida (binary crossentropy)")
    ax.set_title("Curvas de pérdida")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    return ruta
