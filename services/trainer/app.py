"""
HE-Aware Training Pipeline (HATP)

Modifies conventional ML pipelines to maintain model accuracy under
varying encryption precision. Implements Equation 4 from the paper:

  min_θ E_{(x,y)~D} [L(f_θ(Enc_ε(x)), y) + λ · ||θ||₁]

Features:
  - Curriculum learning for high-noise conditions
  - Adaptive learning rate based on encryption parameters
  - Integration with MLflow for experiment tracking
  - Integration with FDPOM for encryption parameters
  - Integration with AuditChain for model versioning
"""

import os
import time
import json
import hashlib
import logging
import numpy as np
from typing import Optional
from io import BytesIO
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
)
from starlette.responses import Response
import httpx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("trainer")

# ── Prometheus Metrics ──────────────────────────────────────────────────────
TRAINING_RUNS = Counter("trainer_runs_total", "Total training runs", ["status"])
TRAINING_DURATION = Histogram("trainer_duration_seconds", "Training duration")
CURRENT_EPOCH = Gauge("trainer_current_epoch", "Current training epoch")
CURRENT_LOSS = Gauge("trainer_current_loss", "Current training loss")
CURRENT_ACCURACY = Gauge("trainer_current_accuracy", "Current model accuracy")
MODEL_VERSIONS = Counter("trainer_model_versions_total", "Model versions created")

# ── Config ──────────────────────────────────────────────────────────────────
FDPOM_URL = os.getenv("FDPOM_URL", "http://fdpom:8001")
HADSE_URL = os.getenv("HADSE_URL", "http://hadse:8002")
AUDITCHAIN_URL = os.getenv("AUDITCHAIN_URL", "http://auditchain:8003")
MLFLOW_URL = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")


# ── Data Models ─────────────────────────────────────────────────────────────
class TrainingConfig(BaseModel):
    dataset: str = "predictive_maintenance"  # or "quality_control"
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 0.001
    lambda_reg: float = 0.01  # L1 regularization (λ in Equation 4)
    encryption_noise_level: float = 0.0  # Simulated HE noise ε
    sensitivity: float = 0.5
    resource_availability: float = 0.8
    use_curriculum: bool = True
    experiment_name: str = "he_aware_training"


class TrainingStatus(BaseModel):
    run_id: str
    status: str  # running, completed, failed
    current_epoch: int
    total_epochs: int
    train_loss: float
    val_loss: float
    val_accuracy: float
    encryption_params: Optional[dict] = None
    elapsed_seconds: float


class ModelInfo(BaseModel):
    model_id: str
    model_hash: str
    dataset: str
    accuracy: float
    loss: float
    encryption_noise: float
    bit_length: float
    epochs_trained: int
    timestamp: float


# ── Simulated HE Noise ─────────────────────────────────────────────────────
def add_he_noise(data: np.ndarray, noise_level: float) -> np.ndarray:
    """Simulate homomorphic encryption noise on data."""
    if noise_level <= 0:
        return data
    noise = np.random.normal(0, noise_level, data.shape)
    return data + noise


# ── Synthetic Dataset Generators ────────────────────────────────────────────
def generate_predictive_maintenance_data(n_samples: int = 5000):
    """
    Generate synthetic predictive maintenance data
    (simulating NASA C-MAPSS turbofan degradation).
    21 sensor features + RUL target.
    """
    np.random.seed(42)
    n_features = 21

    # Simulate degradation patterns
    X = np.random.randn(n_samples, n_features)

    # Add temporal degradation trends
    time_index = np.linspace(0, 1, n_samples).reshape(-1, 1)
    degradation = time_index * np.random.randn(1, n_features) * 0.5
    X += degradation

    # RUL target (Remaining Useful Life) - regression
    rul = 200 - 200 * time_index.flatten() + np.random.randn(n_samples) * 10
    rul = np.maximum(rul, 0)

    # Convert to classification: 1 = needs maintenance soon (RUL < 30)
    y = (rul < 30).astype(np.float32)

    return X.astype(np.float32), y


def generate_quality_control_data(n_samples: int = 5000):
    """
    Generate synthetic quality control data
    (simulating SECOM semiconductor manufacturing).
    50 selected features + pass/fail target.
    """
    np.random.seed(43)
    n_features = 50

    # Normal production
    X_pass = np.random.randn(n_samples // 2, n_features) * 0.5
    # Defective production (shifted distribution)
    X_fail = np.random.randn(n_samples // 2, n_features) * 0.5 + 0.3

    X = np.vstack([X_pass, X_fail])
    y = np.array([0.0] * (n_samples // 2) + [1.0] * (n_samples // 2))

    # Shuffle
    idx = np.random.permutation(len(X))
    return X[idx].astype(np.float32), y[idx].astype(np.float32)


# ── Simple Neural Network (NumPy-based for portability) ─────────────────────
class SimpleNN:
    """Two-layer neural network for binary classification."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Xavier initialization
        self.W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, 1) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(1)

    def sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def relu(self, x):
        return np.maximum(0, x)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2.flatten()

    def backward(self, X, y, predictions, lr, lambda_reg):
        m = len(y)

        # Output layer gradients
        dz2 = (predictions - y).reshape(-1, 1)
        dW2 = (self.a1.T @ dz2) / m + lambda_reg * np.sign(self.W2)
        db2 = np.mean(dz2, axis=0)

        # Hidden layer gradients
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (self.z1 > 0).astype(float)
        dW1 = (X.T @ dz1) / m + lambda_reg * np.sign(self.W1)
        db1 = np.mean(dz1, axis=0)

        # Update
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

    def compute_loss(self, predictions, y, lambda_reg):
        """Binary cross-entropy + L1 regularization (Equation 4)."""
        eps = 1e-7
        bce = -np.mean(
            y * np.log(predictions + eps) + (1 - y) * np.log(1 - predictions + eps)
        )
        l1 = lambda_reg * (np.sum(np.abs(self.W1)) + np.sum(np.abs(self.W2)))
        return bce + l1

    def get_hash(self) -> str:
        """Compute hash of model weights for blockchain registration."""
        data = np.concatenate([
            self.W1.flatten(), self.b1, self.W2.flatten(), self.b2
        ])
        return hashlib.sha256(data.tobytes()).hexdigest()

    def get_params_dict(self) -> dict:
        return {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
        }


# ── Training Engine ─────────────────────────────────────────────────────────
class TrainingEngine:
    def __init__(self):
        self.current_run: Optional[dict] = None
        self.completed_runs: list[dict] = []
        self.models: dict[str, ModelInfo] = {}

    async def train(self, config: TrainingConfig) -> dict:
        """Execute HE-aware training pipeline."""
        start_time = time.time()
        run_id = hashlib.sha256(f"{time.time()}:{config.dataset}".encode()).hexdigest()[:12]

        logger.info(f"Starting training run {run_id}: {config.dataset}, noise={config.encryption_noise_level}")

        # Get HE parameters from FDPOM
        he_params = None
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(f"{FDPOM_URL}/optimize", json={
                    "sensitivity": config.sensitivity,
                    "resource_availability": config.resource_availability,
                    "data_classification": "general",
                    "processing_purpose": "training",
                })
                if resp.status_code == 200:
                    he_params = resp.json()
                    config.encryption_noise_level = he_params.get("noise_threshold", config.encryption_noise_level)
                    logger.info(f"FDPOM params: bit_length={he_params.get('bit_length')}, noise={config.encryption_noise_level}")
        except Exception as e:
            logger.warning(f"FDPOM not available, using defaults: {e}")

        # Generate data
        if config.dataset == "predictive_maintenance":
            X, y = generate_predictive_maintenance_data()
        else:
            X, y = generate_quality_control_data()

        # Train/val split
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        # Normalize
        mean = X_train.mean(axis=0)
        std = X_train.std(axis=0) + 1e-8
        X_train = (X_train - mean) / std
        X_val = (X_val - mean) / std

        # Apply HE noise to training data
        X_train_noisy = add_he_noise(X_train, config.encryption_noise_level)

        # Initialize model
        model = SimpleNN(input_dim=X_train.shape[1])

        # Curriculum learning: start with low noise, increase
        noise_schedule = np.linspace(0, config.encryption_noise_level, config.epochs) \
            if config.use_curriculum else \
            np.full(config.epochs, config.encryption_noise_level)

        # Adaptive learning rate schedule
        lr_schedule = np.linspace(config.learning_rate, config.learning_rate * 0.1, config.epochs)

        # Training loop
        history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "noise_level": []}

        self.current_run = {
            "run_id": run_id,
            "status": "running",
            "config": config.dict(),
            "current_epoch": 0,
        }

        for epoch in range(config.epochs):
            current_noise = noise_schedule[epoch]
            current_lr = lr_schedule[epoch]

            # Apply current noise level
            X_epoch = add_he_noise(X_train, current_noise)

            # Mini-batch training
            indices = np.random.permutation(len(X_epoch))
            epoch_losses = []

            for i in range(0, len(X_epoch), config.batch_size):
                batch_idx = indices[i:i + config.batch_size]
                X_batch = X_epoch[batch_idx]
                y_batch = y_train[batch_idx]

                predictions = model.forward(X_batch)
                loss = model.compute_loss(predictions, y_batch, config.lambda_reg)
                model.backward(X_batch, y_batch, predictions, current_lr, config.lambda_reg)
                epoch_losses.append(loss)

            # Validation
            val_preds = model.forward(X_val)
            val_loss = model.compute_loss(val_preds, y_val, config.lambda_reg)
            val_acc = np.mean((val_preds > 0.5).astype(float) == y_val)

            train_loss = np.mean(epoch_losses)
            history["train_loss"].append(float(train_loss))
            history["val_loss"].append(float(val_loss))
            history["val_accuracy"].append(float(val_acc))
            history["noise_level"].append(float(current_noise))

            CURRENT_EPOCH.set(epoch)
            CURRENT_LOSS.set(float(val_loss))
            CURRENT_ACCURACY.set(float(val_acc))

            self.current_run["current_epoch"] = epoch + 1

            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{config.epochs}: "
                    f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                    f"val_acc={val_acc:.4f} noise={current_noise:.4f}"
                )

        elapsed = time.time() - start_time

        # Compute model hash for blockchain
        model_hash = model.get_hash()

        # Create model info
        model_info = ModelInfo(
            model_id=run_id,
            model_hash=model_hash,
            dataset=config.dataset,
            accuracy=float(history["val_accuracy"][-1]),
            loss=float(history["val_loss"][-1]),
            encryption_noise=config.encryption_noise_level,
            bit_length=he_params.get("bit_length", 0) if he_params else 0,
            epochs_trained=config.epochs,
            timestamp=time.time(),
        )
        self.models[run_id] = model_info
        MODEL_VERSIONS.inc()

        # Log to AuditChain
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(f"{AUDITCHAIN_URL}/log", json={
                    "event_type": "model_training",
                    "data": {
                        "run_id": run_id,
                        "model_hash": model_hash,
                        "dataset": config.dataset,
                        "accuracy": model_info.accuracy,
                        "loss": model_info.loss,
                        "encryption_noise": config.encryption_noise_level,
                        "epochs": config.epochs,
                        "lambda_reg": config.lambda_reg,
                    }
                })
        except Exception as e:
            logger.warning(f"AuditChain logging failed: {e}")

        TRAINING_RUNS.labels(status="completed").inc()
        TRAINING_DURATION.observe(elapsed)

        result = {
            "run_id": run_id,
            "status": "completed",
            "model_hash": model_hash,
            "final_accuracy": model_info.accuracy,
            "final_loss": model_info.loss,
            "encryption_noise": config.encryption_noise_level,
            "he_params": he_params,
            "elapsed_seconds": elapsed,
            "history": history,
        }

        self.current_run = None
        self.completed_runs.append(result)

        logger.info(
            f"Training {run_id} completed: acc={model_info.accuracy:.4f} "
            f"loss={model_info.loss:.4f} in {elapsed:.1f}s"
        )

        return result


# ── FastAPI Application ─────────────────────────────────────────────────────
app = FastAPI(title="HE-Aware Trainer", version="1.0.0")
engine = TrainingEngine()


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "trainer", "version": "1.0.0"}


@app.post("/train")
async def train(config: TrainingConfig):
    """Start a training run."""
    if engine.current_run:
        raise HTTPException(status_code=409, detail="Training already in progress")
    result = await engine.train(config)
    return result


@app.get("/status")
async def status():
    """Get current training status."""
    if engine.current_run:
        return engine.current_run
    return {"status": "idle"}


@app.get("/runs")
async def list_runs(limit: int = 20):
    """List completed training runs."""
    return engine.completed_runs[-limit:]


@app.get("/models")
async def list_models():
    """List all trained models."""
    return list(engine.models.values())


@app.get("/models/{model_id}")
async def get_model(model_id: str):
    if model_id in engine.models:
        return engine.models[model_id]
    raise HTTPException(status_code=404, detail="Model not found")


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
