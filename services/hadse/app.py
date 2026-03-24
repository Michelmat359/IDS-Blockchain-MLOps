"""
HADSE - HE-Aware Data Sovereignty Enforcers

Extends standard IDS connectors with cryptographic policy validation.
Each data access request triggers a verification process that checks
current encryption parameters against applicable data usage policies.

Validation (from the paper):
  Validate(D, P) = (ℓ(D) ≥ ℓ_P) ∧ (η(D) ≤ η_P)

The validation occurs at both initial access and during subsequent
processing stages, ensuring continuous compliance.
"""

import time
import logging
from typing import Optional
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
)
from starlette.responses import Response
import httpx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hadse")

# ── Prometheus Metrics ──────────────────────────────────────────────────────
VALIDATION_COUNTER = Counter(
    "hadse_validations_total", "Total validation requests", ["result"]
)
VALIDATION_LATENCY = Histogram(
    "hadse_validation_latency_seconds", "Validation latency"
)
ACTIVE_POLICIES = Gauge(
    "hadse_active_policies", "Number of active data usage policies"
)
ACCESS_GRANTS = Counter(
    "hadse_access_grants_total", "Total access grants issued"
)
ACCESS_DENIALS = Counter(
    "hadse_access_denials_total", "Total access denials"
)


# ── Data Models ─────────────────────────────────────────────────────────────
class DataUsagePolicy(BaseModel):
    """IDS data usage policy with HE requirements."""
    policy_id: str
    data_owner: str
    min_bit_length: float  # ℓ_P - minimum required encryption bit-length
    max_noise_threshold: float  # η_P - maximum allowed noise
    allowed_purposes: list[str] = ["training", "inference", "evaluation"]
    allowed_jurisdictions: list[str] = ["EU", "GDPR"]
    temporal_constraint: Optional[str] = None  # ISO duration
    max_access_count: Optional[int] = None
    created_at: float = None
    expires_at: Optional[float] = None


class ValidationRequest(BaseModel):
    """Request to validate data access."""
    data_id: str
    requester_id: str
    current_bit_length: float  # ℓ(D) from FDPOM
    current_noise_threshold: float  # η(D) from FDPOM
    purpose: str = "training"
    jurisdiction: str = "EU"


class ValidationResult(BaseModel):
    valid: bool
    policy_id: str
    bit_length_ok: bool
    noise_ok: bool
    purpose_ok: bool
    jurisdiction_ok: bool
    temporal_ok: bool
    access_count_ok: bool
    message: str
    timestamp: float
    access_token: Optional[str] = None  # Time-bound access token


class AccessGrant(BaseModel):
    grant_id: str
    data_id: str
    requester_id: str
    policy_id: str
    granted_at: float
    expires_at: float
    revoked: bool = False


# ── Policy Engine ───────────────────────────────────────────────────────────
class PolicyEngine:
    """Manages data usage policies and validates access requests."""

    def __init__(self):
        self.policies: dict[str, DataUsagePolicy] = {}
        self.access_log: list[dict] = []
        self.access_counts: dict[str, int] = {}
        self.grants: dict[str, AccessGrant] = {}

        # Preload default policies
        self._load_default_policies()

    def _load_default_policies(self):
        defaults = [
            DataUsagePolicy(
                policy_id="policy_pii_strict",
                data_owner="ids_manufacturing_consortium",
                min_bit_length=2048.0,
                max_noise_threshold=0.01,
                allowed_purposes=["training", "evaluation"],
                allowed_jurisdictions=["EU", "GDPR"],
                max_access_count=100,
                created_at=time.time(),
            ),
            DataUsagePolicy(
                policy_id="policy_general_data",
                data_owner="ids_manufacturing_consortium",
                min_bit_length=256.0,
                max_noise_threshold=0.5,
                allowed_purposes=["training", "inference", "evaluation"],
                allowed_jurisdictions=["EU", "GDPR", "US"],
                created_at=time.time(),
            ),
            DataUsagePolicy(
                policy_id="policy_trade_secret",
                data_owner="ids_manufacturing_consortium",
                min_bit_length=4096.0,
                max_noise_threshold=0.005,
                allowed_purposes=["training"],
                allowed_jurisdictions=["EU"],
                max_access_count=10,
                created_at=time.time(),
            ),
        ]
        for p in defaults:
            self.policies[p.policy_id] = p
        ACTIVE_POLICIES.set(len(self.policies))

    def validate(
        self, request: ValidationRequest, policy_id: str
    ) -> ValidationResult:
        """
        Validate(D, P) = (ℓ(D) ≥ ℓ_P) ∧ (η(D) ≤ η_P)
        Plus purpose, jurisdiction, temporal, and access count checks.
        """
        start = time.time()

        policy = self.policies.get(policy_id)
        if not policy:
            VALIDATION_COUNTER.labels(result="error").inc()
            return ValidationResult(
                valid=False,
                policy_id=policy_id,
                bit_length_ok=False,
                noise_ok=False,
                purpose_ok=False,
                jurisdiction_ok=False,
                temporal_ok=False,
                access_count_ok=False,
                message=f"Policy {policy_id} not found",
                timestamp=time.time(),
            )

        # Core validation: Equation from paper
        bit_length_ok = request.current_bit_length >= policy.min_bit_length
        noise_ok = request.current_noise_threshold <= policy.max_noise_threshold

        # Purpose check
        purpose_ok = request.purpose in policy.allowed_purposes

        # Jurisdiction check
        jurisdiction_ok = request.jurisdiction in policy.allowed_jurisdictions

        # Temporal constraint
        temporal_ok = True
        if policy.expires_at and time.time() > policy.expires_at:
            temporal_ok = False

        # Access count
        access_key = f"{request.data_id}:{policy_id}"
        current_count = self.access_counts.get(access_key, 0)
        access_count_ok = True
        if policy.max_access_count and current_count >= policy.max_access_count:
            access_count_ok = False

        # Overall validation
        valid = all([
            bit_length_ok, noise_ok, purpose_ok,
            jurisdiction_ok, temporal_ok, access_count_ok
        ])

        # Build message
        failures = []
        if not bit_length_ok:
            failures.append(
                f"bit_length {request.current_bit_length} < required {policy.min_bit_length}"
            )
        if not noise_ok:
            failures.append(
                f"noise {request.current_noise_threshold} > max {policy.max_noise_threshold}"
            )
        if not purpose_ok:
            failures.append(f"purpose '{request.purpose}' not in {policy.allowed_purposes}")
        if not jurisdiction_ok:
            failures.append(
                f"jurisdiction '{request.jurisdiction}' not in {policy.allowed_jurisdictions}"
            )
        if not temporal_ok:
            failures.append("policy expired")
        if not access_count_ok:
            failures.append(f"access count {current_count} >= max {policy.max_access_count}")

        message = "Access granted" if valid else f"Access denied: {'; '.join(failures)}"

        # Generate access token if valid
        access_token = None
        if valid:
            import hashlib
            token_data = f"{request.data_id}:{request.requester_id}:{time.time()}"
            access_token = hashlib.sha256(token_data.encode()).hexdigest()[:32]
            self.access_counts[access_key] = current_count + 1

            grant = AccessGrant(
                grant_id=access_token,
                data_id=request.data_id,
                requester_id=request.requester_id,
                policy_id=policy_id,
                granted_at=time.time(),
                expires_at=time.time() + 3600,  # 1-hour token
            )
            self.grants[access_token] = grant
            ACCESS_GRANTS.inc()
        else:
            ACCESS_DENIALS.inc()

        elapsed = time.time() - start
        VALIDATION_COUNTER.labels(result="granted" if valid else "denied").inc()
        VALIDATION_LATENCY.observe(elapsed)

        # Log access attempt
        self.access_log.append({
            "timestamp": time.time(),
            "data_id": request.data_id,
            "requester_id": request.requester_id,
            "policy_id": policy_id,
            "valid": valid,
            "failures": failures,
            "elapsed_ms": elapsed * 1000,
        })

        logger.info(f"HADSE: {message} [data={request.data_id}, policy={policy_id}]")

        return ValidationResult(
            valid=valid,
            policy_id=policy_id,
            bit_length_ok=bit_length_ok,
            noise_ok=noise_ok,
            purpose_ok=purpose_ok,
            jurisdiction_ok=jurisdiction_ok,
            temporal_ok=temporal_ok,
            access_count_ok=access_count_ok,
            message=message,
            timestamp=time.time(),
            access_token=access_token,
        )

    def revoke_grant(self, grant_id: str) -> bool:
        if grant_id in self.grants:
            self.grants[grant_id].revoked = True
            return True
        return False


# ── FastAPI Application ─────────────────────────────────────────────────────
app = FastAPI(title="HADSE Service", version="1.0.0")
engine = PolicyEngine()

AUDITCHAIN_URL = "http://auditchain:8003"


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "hadse", "version": "1.0.0"}


@app.post("/validate", response_model=ValidationResult)
async def validate(request: ValidationRequest, policy_id: str = "policy_general_data"):
    """Validate data access against IDS sovereignty policies."""
    result = engine.validate(request, policy_id)

    # Log to AuditChain
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(f"{AUDITCHAIN_URL}/log", json={
                "event_type": "hadse_validation",
                "data": {
                    "data_id": request.data_id,
                    "requester_id": request.requester_id,
                    "policy_id": policy_id,
                    "result": result.valid,
                    "bit_length": request.current_bit_length,
                    "noise": request.current_noise_threshold,
                }
            })
    except Exception as e:
        logger.warning(f"AuditChain logging failed: {e}")

    return result


@app.get("/policies")
async def list_policies():
    """List all registered data usage policies."""
    return list(engine.policies.values())


@app.post("/policies")
async def create_policy(policy: DataUsagePolicy):
    """Register a new data usage policy."""
    policy.created_at = time.time()
    engine.policies[policy.policy_id] = policy
    ACTIVE_POLICIES.set(len(engine.policies))
    return {"status": "created", "policy_id": policy.policy_id}


@app.delete("/policies/{policy_id}")
async def delete_policy(policy_id: str):
    if policy_id in engine.policies:
        del engine.policies[policy_id]
        ACTIVE_POLICIES.set(len(engine.policies))
        return {"status": "deleted"}
    raise HTTPException(status_code=404, detail="Policy not found")


@app.post("/revoke/{grant_id}")
async def revoke_access(grant_id: str):
    """Revoke an access grant (smart contract triggers auto-revocation)."""
    if engine.revoke_grant(grant_id):
        return {"status": "revoked", "grant_id": grant_id}
    raise HTTPException(status_code=404, detail="Grant not found")


@app.get("/access-log")
async def access_log(limit: int = 50):
    return engine.access_log[-limit:]


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
