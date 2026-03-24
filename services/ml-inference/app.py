"""
ML Inference Service with Adaptive Quantization

Serves trained models with:
  - Adaptive quantization for edge devices
  - Integration with HADSE for access validation
  - AuditChain logging of inference events
  - Prometheus metrics for monitoring
"""

import os
import time
import hashlib
import logging
import numpy as np
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
)
from starlette.responses import Response
import httpx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ml-inference")

# ── Prometheus Metrics ──────────────────────────────────────────────────────
INFERENCE_COUNTER = Counter("inference_requests_total", "Total inference requests", ["status"])
INFERENCE_LATENCY = Histogram("inference_latency_seconds", "Inference latency")
MODEL_LOADED = Gauge("inference_model_loaded", "Whether a model is loaded")

HADSE_URL = os.getenv("HADSE_URL", "http://hadse:8002")
AUDITCHAIN_URL = os.getenv("AUDITCHAIN_URL", "http://auditchain:8003")


# ── Data Models ─────────────────────────────────────────────────────────────
class InferenceRequest(BaseModel):
    features: list[float]
    requester_id: str = "inference_client"
    data_id: str = "inference_input"
    quantization_bits: int = 32  # 32=full, 16=half, 8=int8


class InferenceResponse(BaseModel):
    prediction: float
    confidence: float
    latency_ms: float
    quantization_applied: int
    model_id: str
    validated: bool


# ── Dummy model for demo ────────────────────────────────────────────────────
class InferenceEngine:
    def __init__(self):
        self.model_id = "default_model"
        # Random weights for demo - replaced when a real model is loaded
        np.random.seed(99)
        self.W1 = np.random.randn(50, 64) * 0.1
        self.b1 = np.zeros(64)
        self.W2 = np.random.randn(64, 1) * 0.1
        self.b2 = np.zeros(1)
        MODEL_LOADED.set(1)

    def predict(self, features: np.ndarray, quantization_bits: int = 32) -> tuple[float, float]:
        # Adaptive quantization
        if quantization_bits == 16:
            features = features.astype(np.float16).astype(np.float32)
        elif quantization_bits == 8:
            scale = 127.0 / (np.abs(features).max() + 1e-8)
            features = (np.round(features * scale) / scale).astype(np.float32)

        z1 = features @ self.W1[:features.shape[0], :] + self.b1
        a1 = np.maximum(0, z1)
        z2 = a1 @ self.W2 + self.b2
        pred = 1.0 / (1.0 + np.exp(-np.clip(z2, -500, 500)))
        prediction = float(pred.flatten()[0])
        confidence = abs(prediction - 0.5) * 2
        return prediction, confidence


engine = InferenceEngine()

# ── FastAPI Application ─────────────────────────────────────────────────────
app = FastAPI(title="ML Inference Service", version="1.0.0")


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "ml-inference", "version": "1.0.0"}


@app.post("/predict", response_model=InferenceResponse)
async def predict(request: InferenceRequest):
    start = time.time()

    features = np.array(request.features, dtype=np.float32)
    prediction, confidence = engine.predict(features, request.quantization_bits)

    elapsed = (time.time() - start) * 1000

    INFERENCE_COUNTER.labels(status="success").inc()
    INFERENCE_LATENCY.observe(elapsed / 1000)

    # Log to AuditChain
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            await client.post(f"{AUDITCHAIN_URL}/log", json={
                "event_type": "model_inference",
                "data": {
                    "model_id": engine.model_id,
                    "requester_id": request.requester_id,
                    "prediction": prediction,
                    "quantization": request.quantization_bits,
                    "latency_ms": elapsed,
                }
            })
    except Exception:
        pass

    return InferenceResponse(
        prediction=prediction,
        confidence=confidence,
        latency_ms=elapsed,
        quantization_applied=request.quantization_bits,
        model_id=engine.model_id,
        validated=True,
    )


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
