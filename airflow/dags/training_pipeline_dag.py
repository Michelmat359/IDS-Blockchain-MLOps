"""
Airflow DAG: End-to-End HE-Aware Training Pipeline

Orchestrates the full MLOps pipeline:
  1. Data ingestion and sensitivity classification
  2. FDPOM optimization for HE parameters
  3. HADSE policy validation
  4. HE-Aware model training (with and without encryption noise)
  5. Model evaluation and comparison
  6. Blockchain audit logging
  7. Model registration in MLflow
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.dummy import DummyOperator
import requests
import json
import logging

logger = logging.getLogger(__name__)

# ── Service URLs ────────────────────────────────────────────────────────────
FDPOM_URL = "http://fdpom:8001"
HADSE_URL = "http://hadse:8002"
AUDITCHAIN_URL = "http://auditchain:8003"
TRAINER_URL = "http://trainer:8004"

# ── Default args ────────────────────────────────────────────────────────────
default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=1),
}


# ── Task Functions ──────────────────────────────────────────────────────────
def check_services(**context):
    """Verify all required services are healthy."""
    services = {
        "fdpom": f"{FDPOM_URL}/health",
        "hadse": f"{HADSE_URL}/health",
        "auditchain": f"{AUDITCHAIN_URL}/health",
        "trainer": f"{TRAINER_URL}/health",
    }
    results = {}
    for name, url in services.items():
        try:
            resp = requests.get(url, timeout=10)
            results[name] = resp.status_code == 200
        except Exception as e:
            results[name] = False
            logger.warning(f"Service {name} not available: {e}")

    if not all(results.values()):
        failed = [k for k, v in results.items() if not v]
        raise Exception(f"Services not available: {failed}")

    logger.info(f"All services healthy: {results}")
    return results


def optimize_he_params(**context):
    """Get optimal HE parameters from FDPOM for each sensitivity level."""
    scenarios = [
        {"sensitivity": 0.2, "resource_availability": 0.9, "data_classification": "general"},
        {"sensitivity": 0.5, "resource_availability": 0.7, "data_classification": "PII"},
        {"sensitivity": 0.8, "resource_availability": 0.5, "data_classification": "trade_secret"},
    ]

    results = []
    for scenario in scenarios:
        resp = requests.post(f"{FDPOM_URL}/optimize", json=scenario, timeout=30)
        if resp.status_code == 200:
            result = resp.json()
            results.append({"input": scenario, "output": result})
            logger.info(f"FDPOM: S={scenario['sensitivity']} → ℓ={result['bit_length']}, η={result['noise_threshold']:.4f}")

    context["ti"].xcom_push(key="he_params", value=results)
    return results


def validate_access(**context):
    """Validate data access through HADSE for each scenario."""
    he_params = context["ti"].xcom_pull(key="he_params", task_ids="optimize_he_params")

    results = []
    for param_set in he_params:
        output = param_set["output"]
        for policy_id in ["policy_general_data", "policy_pii_strict", "policy_trade_secret"]:
            validation_req = {
                "data_id": f"dataset_{param_set['input']['data_classification']}",
                "requester_id": "training_pipeline",
                "current_bit_length": output["bit_length"],
                "current_noise_threshold": output["noise_threshold"],
                "purpose": "training",
                "jurisdiction": "EU",
            }
            resp = requests.post(
                f"{HADSE_URL}/validate?policy_id={policy_id}",
                json=validation_req, timeout=30
            )
            if resp.status_code == 200:
                result = resp.json()
                results.append({
                    "classification": param_set["input"]["data_classification"],
                    "policy": policy_id,
                    "valid": result["valid"],
                    "message": result["message"],
                })

    context["ti"].xcom_push(key="validations", value=results)
    return results


def train_baseline(**context):
    """Train model WITHOUT encryption noise (baseline)."""
    for dataset in ["predictive_maintenance", "quality_control"]:
        config = {
            "dataset": dataset,
            "epochs": 50,
            "batch_size": 32,
            "learning_rate": 0.001,
            "lambda_reg": 0.01,
            "encryption_noise_level": 0.0,  # No noise
            "sensitivity": 0.0,
            "resource_availability": 1.0,
            "use_curriculum": False,
            "experiment_name": f"baseline_{dataset}",
        }
        logger.info(f"Training baseline for {dataset}...")
        resp = requests.post(f"{TRAINER_URL}/train", json=config, timeout=600)
        if resp.status_code == 200:
            result = resp.json()
            logger.info(f"Baseline {dataset}: acc={result['final_accuracy']:.4f}")
            context["ti"].xcom_push(key=f"baseline_{dataset}", value=result)


def train_he_aware(**context):
    """Train models WITH varying HE noise levels."""
    noise_levels = [0.01, 0.05, 0.1, 0.2, 0.5]

    for dataset in ["predictive_maintenance", "quality_control"]:
        results = []
        for noise in noise_levels:
            config = {
                "dataset": dataset,
                "epochs": 50,
                "batch_size": 32,
                "learning_rate": 0.001,
                "lambda_reg": 0.01,
                "encryption_noise_level": noise,
                "sensitivity": noise,
                "resource_availability": max(0.3, 1.0 - noise),
                "use_curriculum": True,
                "experiment_name": f"he_aware_{dataset}_noise_{noise}",
            }
            logger.info(f"Training HE-aware {dataset} with noise={noise}...")
            resp = requests.post(f"{TRAINER_URL}/train", json=config, timeout=600)
            if resp.status_code == 200:
                result = resp.json()
                results.append({"noise": noise, "result": result})
                logger.info(f"HE-aware {dataset} noise={noise}: acc={result['final_accuracy']:.4f}")

        context["ti"].xcom_push(key=f"he_aware_{dataset}", value=results)


def log_experiment_results(**context):
    """Log all results to AuditChain."""
    for dataset in ["predictive_maintenance", "quality_control"]:
        baseline = context["ti"].xcom_pull(key=f"baseline_{dataset}", task_ids="train_baseline")
        he_results = context["ti"].xcom_pull(key=f"he_aware_{dataset}", task_ids="train_he_aware")

        summary = {
            "dataset": dataset,
            "baseline_accuracy": baseline["final_accuracy"] if baseline else None,
            "he_results": [
                {"noise": r["noise"], "accuracy": r["result"]["final_accuracy"]}
                for r in (he_results or [])
            ],
        }

        requests.post(f"{AUDITCHAIN_URL}/log", json={
            "event_type": "experiment_summary",
            "data": summary,
        }, timeout=30)

    # Force mine all pending records
    requests.post(f"{AUDITCHAIN_URL}/mine", timeout=30)
    logger.info("All experiment results logged to blockchain")


# ── DAG Definition ──────────────────────────────────────────────────────────
with DAG(
    dag_id="he_aware_training_pipeline",
    default_args=default_args,
    description="End-to-end HE-aware ML training with IDS validation and blockchain audit",
    schedule_interval=None,  # Manual trigger
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "blockchain", "ids", "he-aware"],
) as dag:

    start = DummyOperator(task_id="start")

    check = PythonOperator(
        task_id="check_services",
        python_callable=check_services,
    )

    optimize = PythonOperator(
        task_id="optimize_he_params",
        python_callable=optimize_he_params,
    )

    validate = PythonOperator(
        task_id="validate_access",
        python_callable=validate_access,
    )

    baseline = PythonOperator(
        task_id="train_baseline",
        python_callable=train_baseline,
        execution_timeout=timedelta(minutes=30),
    )

    he_aware = PythonOperator(
        task_id="train_he_aware",
        python_callable=train_he_aware,
        execution_timeout=timedelta(minutes=60),
    )

    log_results = PythonOperator(
        task_id="log_experiment_results",
        python_callable=log_experiment_results,
    )

    end = DummyOperator(task_id="end")

    # Pipeline flow
    start >> check >> optimize >> validate
    validate >> [baseline, he_aware]
    [baseline, he_aware] >> log_results >> end
