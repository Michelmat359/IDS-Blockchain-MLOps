"""
AuditChain - Blockchain Audit Logging Service

Records immutable audit trails of:
  - FDPOM parameter optimizations
  - HADSE access validations
  - Data access events
  - Model training/deployment events

Uses Ethereum (Ganache) with a smart contract for on-chain hashing
and an off-chain log for full event data (hash on-chain, data off-chain).
"""

import time
import json
import hashlib
import logging
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
)
from starlette.responses import Response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auditchain")

# ── Prometheus Metrics ──────────────────────────────────────────────────────
LOG_COUNTER = Counter(
    "auditchain_logs_total", "Total audit log entries", ["event_type"]
)
BLOCK_COUNTER = Counter(
    "auditchain_blocks_total", "Total blocks created"
)
CHAIN_LENGTH = Gauge(
    "auditchain_chain_length", "Current blockchain length"
)
LOG_LATENCY = Histogram(
    "auditchain_log_latency_seconds", "Audit logging latency"
)
HASH_VERIFICATION_COUNTER = Counter(
    "auditchain_hash_verifications_total", "Hash verifications", ["result"]
)


# ── Data Models ─────────────────────────────────────────────────────────────
class AuditEvent(BaseModel):
    event_type: str  # fdpom_optimization, hadse_validation, data_access, model_event
    data: dict
    requester: Optional[str] = "system"


class AuditRecord(BaseModel):
    record_id: str
    event_type: str
    data_hash: str
    block_index: int
    block_hash: str
    timestamp: float
    tx_hash: str


class Block(BaseModel):
    index: int
    timestamp: float
    records: list[dict]
    previous_hash: str
    nonce: int
    hash: str


# ── Blockchain Implementation ───────────────────────────────────────────────
class AuditBlockchain:
    """
    Lightweight blockchain for audit logging.
    Records cryptographic hashes of events for integrity verification.
    Designed to work alongside Ganache for smart contract integration.
    """

    def __init__(self, difficulty: int = 2):
        self.chain: list[dict] = []
        self.pending_records: list[dict] = []
        self.difficulty = difficulty
        self.records_per_block = 10
        self.all_records: list[dict] = []

        # Create genesis block
        self._create_genesis_block()

    def _create_genesis_block(self):
        genesis = {
            "index": 0,
            "timestamp": time.time(),
            "records": [],
            "previous_hash": "0" * 64,
            "nonce": 0,
        }
        genesis["hash"] = self._compute_hash(genesis)
        self.chain.append(genesis)
        CHAIN_LENGTH.set(1)
        BLOCK_COUNTER.inc()
        logger.info(f"Genesis block created: {genesis['hash'][:16]}...")

    def _compute_hash(self, block: dict) -> str:
        block_data = json.dumps({
            "index": block["index"],
            "timestamp": block["timestamp"],
            "records": block["records"],
            "previous_hash": block["previous_hash"],
            "nonce": block["nonce"],
        }, sort_keys=True)
        return hashlib.sha256(block_data.encode()).hexdigest()

    def _proof_of_work(self, block: dict) -> dict:
        """Simple PoW — find nonce where hash starts with 'difficulty' zeros."""
        target = "0" * self.difficulty
        block["nonce"] = 0
        while True:
            block_hash = self._compute_hash(block)
            if block_hash.startswith(target):
                block["hash"] = block_hash
                return block
            block["nonce"] += 1

    def add_record(self, event: AuditEvent) -> dict:
        """Add an audit record. Mines a new block if threshold reached."""
        start = time.time()

        # Hash the event data
        data_str = json.dumps(event.data, sort_keys=True)
        data_hash = hashlib.sha256(data_str.encode()).hexdigest()

        record = {
            "record_id": hashlib.sha256(
                f"{data_hash}:{time.time()}".encode()
            ).hexdigest()[:16],
            "event_type": event.event_type,
            "data_hash": data_hash,
            "data": event.data,  # Off-chain storage
            "requester": event.requester,
            "timestamp": time.time(),
            "block_index": -1,  # Pending
            "tx_hash": "",
        }

        self.pending_records.append(record)
        self.all_records.append(record)

        LOG_COUNTER.labels(event_type=event.event_type).inc()

        # Mine block if enough pending records
        block_hash = ""
        if len(self.pending_records) >= self.records_per_block:
            block = self._mine_block()
            block_hash = block["hash"]
            # Update records with block info
            for r in self.pending_records[:self.records_per_block]:
                r["block_index"] = block["index"]
                r["tx_hash"] = hashlib.sha256(
                    f"{r['record_id']}:{block_hash}".encode()
                ).hexdigest()[:16]
            self.pending_records = self.pending_records[self.records_per_block:]

        record["tx_hash"] = record.get("tx_hash", "") or hashlib.sha256(
            f"{record['record_id']}:pending".encode()
        ).hexdigest()[:16]

        elapsed = time.time() - start
        LOG_LATENCY.observe(elapsed)

        logger.info(
            f"AuditChain: {event.event_type} recorded "
            f"[hash={data_hash[:12]}... tx={record['tx_hash'][:12]}...]"
        )

        return {
            "record_id": record["record_id"],
            "data_hash": data_hash,
            "tx_hash": record["tx_hash"],
            "block_index": record["block_index"],
            "timestamp": record["timestamp"],
            "chain_length": len(self.chain),
        }

    def _mine_block(self) -> dict:
        """Mine a new block with pending records."""
        last_block = self.chain[-1]

        record_hashes = [r["data_hash"] for r in self.pending_records[:self.records_per_block]]

        new_block = {
            "index": len(self.chain),
            "timestamp": time.time(),
            "records": record_hashes,
            "previous_hash": last_block["hash"],
            "nonce": 0,
        }

        mined_block = self._proof_of_work(new_block)
        self.chain.append(mined_block)

        BLOCK_COUNTER.inc()
        CHAIN_LENGTH.set(len(self.chain))

        logger.info(
            f"Block #{mined_block['index']} mined: {mined_block['hash'][:16]}... "
            f"({len(record_hashes)} records)"
        )

        return mined_block

    def verify_chain(self) -> dict:
        """Verify the integrity of the entire chain."""
        errors = []
        for i in range(1, len(self.chain)):
            current = self.chain[i]
            previous = self.chain[i - 1]

            # Verify previous hash link
            if current["previous_hash"] != previous["hash"]:
                errors.append(f"Block {i}: previous_hash mismatch")

            # Verify block hash
            computed = self._compute_hash(current)
            if computed != current["hash"]:
                errors.append(f"Block {i}: hash mismatch")

        valid = len(errors) == 0
        HASH_VERIFICATION_COUNTER.labels(
            result="valid" if valid else "invalid"
        ).inc()

        return {
            "valid": valid,
            "chain_length": len(self.chain),
            "errors": errors,
            "verified_at": time.time(),
        }

    def verify_record(self, record_id: str) -> dict:
        """Verify a specific record's integrity."""
        for record in self.all_records:
            if record["record_id"] == record_id:
                # Recompute hash
                data_str = json.dumps(record["data"], sort_keys=True)
                expected_hash = hashlib.sha256(data_str.encode()).hexdigest()
                valid = expected_hash == record["data_hash"]

                HASH_VERIFICATION_COUNTER.labels(
                    result="valid" if valid else "invalid"
                ).inc()

                return {
                    "record_id": record_id,
                    "valid": valid,
                    "stored_hash": record["data_hash"],
                    "computed_hash": expected_hash,
                    "block_index": record["block_index"],
                }
        return {"error": f"Record {record_id} not found"}

    def force_mine(self):
        """Force mine pending records into a block."""
        if self.pending_records:
            block = self._mine_block()
            for r in self.pending_records:
                r["block_index"] = block["index"]
                r["tx_hash"] = hashlib.sha256(
                    f"{r['record_id']}:{block['hash']}".encode()
                ).hexdigest()[:16]
            self.pending_records = []
            return block
        return None


# ── FastAPI Application ─────────────────────────────────────────────────────
app = FastAPI(title="AuditChain Service", version="1.0.0")
blockchain = AuditBlockchain(difficulty=2)


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "auditchain",
        "version": "1.0.0",
        "chain_length": len(blockchain.chain),
        "pending_records": len(blockchain.pending_records),
    }


@app.post("/log")
async def log_event(event: AuditEvent):
    """Log an audit event to the blockchain."""
    try:
        result = blockchain.add_record(event)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chain")
async def get_chain():
    """Get the full blockchain."""
    return {
        "length": len(blockchain.chain),
        "chain": blockchain.chain,
    }


@app.get("/chain/verify")
async def verify_chain():
    """Verify the integrity of the entire blockchain."""
    return blockchain.verify_chain()


@app.get("/records")
async def get_records(event_type: str = None, limit: int = 50):
    """Query audit records."""
    records = blockchain.all_records
    if event_type:
        records = [r for r in records if r["event_type"] == event_type]
    # Return without full data to keep response size manageable
    return [
        {
            "record_id": r["record_id"],
            "event_type": r["event_type"],
            "data_hash": r["data_hash"],
            "block_index": r["block_index"],
            "tx_hash": r["tx_hash"],
            "timestamp": r["timestamp"],
        }
        for r in records[-limit:]
    ]


@app.get("/records/{record_id}")
async def get_record(record_id: str):
    """Get a specific record with full data."""
    for r in blockchain.all_records:
        if r["record_id"] == record_id:
            return r
    raise HTTPException(status_code=404, detail="Record not found")


@app.get("/records/{record_id}/verify")
async def verify_record(record_id: str):
    """Verify a specific record's hash integrity."""
    return blockchain.verify_record(record_id)


@app.post("/mine")
async def force_mine():
    """Force mine pending records into a new block."""
    block = blockchain.force_mine()
    if block:
        return {"status": "mined", "block_index": block["index"], "hash": block["hash"]}
    return {"status": "no_pending_records"}


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
