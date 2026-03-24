"""
FDPOM - Feedback-Driven Precision Optimization Module

Implements a PID-like controller that dynamically adjusts Homomorphic Encryption
parameters based on real-time system conditions:
  - Data sensitivity S(t)
  - Computational resource availability C(t)

Equations from the paper:
  ℓ(t) = ℓ_min + α · log₂(1 + S(t)/S₀)           (1)
  η(t) = η_min + β · (1 − C(t)/C_max)              (2)
  Δℓ(t) = Kp·e(t) + Ki·∫e(t)dt + Kd·de(t)/dt       (3)
"""

import time
import math
import logging
from typing import Optional
from dataclasses import dataclass, field
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
)
from starlette.responses import Response
import httpx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fdpom")

# ── Prometheus Metrics ──────────────────────────────────────────────────────
OPTIMIZATION_COUNTER = Counter(
    "fdpom_optimizations_total", "Total FDPOM optimization cycles"
)
BIT_LENGTH_GAUGE = Gauge(
    "fdpom_bit_length", "Current HE bit-length ℓ(t)"
)
NOISE_THRESHOLD_GAUGE = Gauge(
    "fdpom_noise_threshold", "Current noise threshold η(t)"
)
SENSITIVITY_GAUGE = Gauge(
    "fdpom_sensitivity", "Current data sensitivity S(t)"
)
RESOURCE_GAUGE = Gauge(
    "fdpom_resource_availability", "Current resource availability C(t)"
)
PID_ERROR_GAUGE = Gauge(
    "fdpom_pid_error", "Current PID error e(t)"
)
LATENCY_HISTOGRAM = Histogram(
    "fdpom_computation_latency_seconds", "FDPOM computation latency"
)


# ── Data Models ─────────────────────────────────────────────────────────────
class SensitivityInput(BaseModel):
    sensitivity: float  # S(t) in [0, 1]
    resource_availability: float  # C(t) in [0, 1]
    data_classification: Optional[str] = "general"  # PII, trade_secret, general
    processing_purpose: Optional[str] = "training"
    jurisdictional_requirement: Optional[str] = "GDPR"


class HEParameters(BaseModel):
    bit_length: float  # ℓ(t)
    noise_threshold: float  # η(t)
    security_level: float  # S_target achieved
    timestamp: float
    pid_correction: float  # Δℓ(t)
    classification_bonus: float


class PIDState(BaseModel):
    error: float
    integral: float
    derivative: float
    last_error: float
    last_time: float


# ── PID Controller ──────────────────────────────────────────────────────────
@dataclass
class PIDController:
    """PID controller for dynamic HE precision adjustment (Equation 3)."""

    Kp: float = 1.0
    Ki: float = 0.1
    Kd: float = 0.05
    S_target: float = 0.8  # Target security level

    # Internal state
    integral: float = field(default=0.0, repr=False)
    last_error: float = field(default=0.0, repr=False)
    last_time: float = field(default_factory=time.time, repr=False)

    # Anti-windup limits
    integral_min: float = -10.0
    integral_max: float = 10.0

    def compute(self, current_security: float) -> tuple[float, float]:
        """
        Compute PID correction Δℓ(t).

        Returns:
            (correction, error)
        """
        now = time.time()
        dt = max(now - self.last_time, 1e-6)

        # Error: difference between target and current security
        error = self.S_target - current_security

        # Proportional term
        P = self.Kp * error

        # Integral term with anti-windup
        self.integral += error * dt
        self.integral = max(self.integral_min, min(self.integral_max, self.integral))
        I = self.Ki * self.integral

        # Derivative term
        D = self.Kd * (error - self.last_error) / dt

        # Update state
        self.last_error = error
        self.last_time = now

        correction = P + I + D
        return correction, error

    def reset(self):
        self.integral = 0.0
        self.last_error = 0.0
        self.last_time = time.time()

    def get_state(self) -> PIDState:
        return PIDState(
            error=self.last_error,
            integral=self.integral,
            derivative=0.0,
            last_error=self.last_error,
            last_time=self.last_time,
        )


# ── FDPOM Core ──────────────────────────────────────────────────────────────
@dataclass
class FDPOMConfig:
    l_min: float = 128.0       # Minimum bit-length
    l_max: float = 4096.0      # Maximum bit-length
    eta_min: float = 0.001     # Minimum noise threshold
    eta_max: float = 1.0       # Maximum noise threshold
    alpha: float = 512.0       # Scaling factor for bit-length
    beta: float = 0.5          # Scaling factor for noise
    S_0: float = 0.5           # Reference sensitivity
    C_max: float = 1.0         # Maximum resource capacity

    # Classification sensitivity bonuses
    classification_weights: dict = field(default_factory=lambda: {
        "PII": 0.3,
        "trade_secret": 0.4,
        "financial": 0.25,
        "general": 0.0,
    })


class FDPOMEngine:
    """Core engine implementing Equations 1-3 from the paper."""

    def __init__(self, config: FDPOMConfig = None):
        self.config = config or FDPOMConfig()
        self.pid = PIDController()
        self.history: list[dict] = []

    def compute_bit_length(self, sensitivity: float) -> float:
        """Equation 1: ℓ(t) = ℓ_min + α · log₂(1 + S(t)/S₀)"""
        cfg = self.config
        ratio = sensitivity / cfg.S_0
        l_t = cfg.l_min + cfg.alpha * math.log2(1.0 + ratio)
        return min(max(l_t, cfg.l_min), cfg.l_max)

    def compute_noise_threshold(self, resource_availability: float) -> float:
        """Equation 2: η(t) = η_min + β · (1 − C(t)/C_max)"""
        cfg = self.config
        eta_t = cfg.eta_min + cfg.beta * (1.0 - resource_availability / cfg.C_max)
        return min(max(eta_t, cfg.eta_min), cfg.eta_max)

    def optimize(self, input_data: SensitivityInput) -> HEParameters:
        """Full optimization cycle: compute HE params + PID correction."""
        start = time.time()

        # Base computations (Equations 1 & 2)
        base_bit_length = self.compute_bit_length(input_data.sensitivity)
        noise_threshold = self.compute_noise_threshold(input_data.resource_availability)

        # Classification bonus
        cls_weight = self.config.classification_weights.get(
            input_data.data_classification, 0.0
        )
        effective_sensitivity = min(1.0, input_data.sensitivity + cls_weight)

        # Current security level estimate (normalized bit-length)
        current_security = (base_bit_length - self.config.l_min) / (
            self.config.l_max - self.config.l_min
        )

        # PID correction (Equation 3)
        correction, error = self.pid.compute(current_security)

        # Apply correction to bit-length
        adjusted_bit_length = base_bit_length + correction * self.config.alpha
        adjusted_bit_length = min(
            max(adjusted_bit_length, self.config.l_min), self.config.l_max
        )

        # Round to nearest power of 2 for practical HE implementation
        practical_bit_length = 2 ** round(math.log2(adjusted_bit_length))
        practical_bit_length = min(
            max(practical_bit_length, self.config.l_min), self.config.l_max
        )

        # Final security level
        final_security = (practical_bit_length - self.config.l_min) / (
            self.config.l_max - self.config.l_min
        )

        elapsed = time.time() - start

        # Update metrics
        OPTIMIZATION_COUNTER.inc()
        BIT_LENGTH_GAUGE.set(practical_bit_length)
        NOISE_THRESHOLD_GAUGE.set(noise_threshold)
        SENSITIVITY_GAUGE.set(input_data.sensitivity)
        RESOURCE_GAUGE.set(input_data.resource_availability)
        PID_ERROR_GAUGE.set(error)
        LATENCY_HISTOGRAM.observe(elapsed)

        result = HEParameters(
            bit_length=practical_bit_length,
            noise_threshold=noise_threshold,
            security_level=final_security,
            timestamp=time.time(),
            pid_correction=correction,
            classification_bonus=cls_weight,
        )

        # Store history
        self.history.append({
            "input": input_data.dict(),
            "output": result.dict(),
            "elapsed_ms": elapsed * 1000,
        })

        logger.info(
            f"FDPOM: S={input_data.sensitivity:.3f} C={input_data.resource_availability:.3f} "
            f"→ ℓ={practical_bit_length:.0f} η={noise_threshold:.4f} "
            f"PID_err={error:.4f} Δℓ={correction:.4f}"
        )

        return result


# ── FastAPI Application ─────────────────────────────────────────────────────
app = FastAPI(title="FDPOM Service", version="1.0.0")
engine = FDPOMEngine()

AUDITCHAIN_URL = "http://auditchain:8003"


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "fdpom", "version": "1.0.0"}


@app.post("/optimize", response_model=HEParameters)
async def optimize(input_data: SensitivityInput):
    """Compute optimal HE parameters for given sensitivity and resources."""
    try:
        result = engine.optimize(input_data)

        # Log to AuditChain (async, non-blocking)
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(f"{AUDITCHAIN_URL}/log", json={
                    "event_type": "fdpom_optimization",
                    "data": {
                        "sensitivity": input_data.sensitivity,
                        "resource_availability": input_data.resource_availability,
                        "classification": input_data.data_classification,
                        "bit_length": result.bit_length,
                        "noise_threshold": result.noise_threshold,
                        "pid_correction": result.pid_correction,
                    }
                })
        except Exception as e:
            logger.warning(f"AuditChain logging failed: {e}")

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/pid/state", response_model=PIDState)
async def pid_state():
    """Get current PID controller state."""
    return engine.pid.get_state()


@app.post("/pid/reset")
async def pid_reset():
    """Reset PID controller state."""
    engine.pid.reset()
    return {"status": "reset"}


@app.get("/pid/tune")
async def pid_tune(Kp: float = None, Ki: float = None, Kd: float = None):
    """Update PID tuning parameters."""
    if Kp is not None:
        engine.pid.Kp = Kp
    if Ki is not None:
        engine.pid.Ki = Ki
    if Kd is not None:
        engine.pid.Kd = Kd
    return {"Kp": engine.pid.Kp, "Ki": engine.pid.Ki, "Kd": engine.pid.Kd}


@app.get("/history")
async def history(limit: int = 50):
    """Get recent optimization history."""
    return engine.history[-limit:]


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
