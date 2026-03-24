"""
Dashboard UI - Web interface for the Trustworthy MLOps Framework

Provides an overview of all system components and allows:
  - Viewing FDPOM optimization parameters
  - Monitoring HADSE policy validations
  - Inspecting the AuditChain blockchain
  - Triggering training runs
  - Viewing system health
"""

import os
import json
from flask import Flask, render_template, jsonify, request
import httpx

app = Flask(__name__)

SERVICES = {
    "fdpom": os.getenv("FDPOM_URL", "http://fdpom:8001"),
    "hadse": os.getenv("HADSE_URL", "http://hadse:8002"),
    "auditchain": os.getenv("AUDITCHAIN_URL", "http://auditchain:8003"),
    "trainer": os.getenv("TRAINER_URL", "http://trainer:8004"),
    "inference": os.getenv("INFERENCE_URL", "http://ml-inference:8005"),
}


def call_service(service: str, path: str, method: str = "GET", data: dict = None):
    url = f"{SERVICES[service]}{path}"
    try:
        with httpx.Client(timeout=10.0) as client:
            if method == "GET":
                resp = client.get(url)
            else:
                resp = client.post(url, json=data)
            return resp.json()
    except Exception as e:
        return {"error": str(e)}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def api_health():
    results = {}
    for name, url in SERVICES.items():
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{url}/health")
                results[name] = resp.json() if resp.status_code == 200 else {"status": "error"}
        except Exception:
            results[name] = {"status": "unavailable"}
    return jsonify(results)


@app.route("/api/fdpom/optimize", methods=["POST"])
def api_fdpom_optimize():
    return jsonify(call_service("fdpom", "/optimize", "POST", request.json))


@app.route("/api/fdpom/history")
def api_fdpom_history():
    return jsonify(call_service("fdpom", "/history"))


@app.route("/api/hadse/validate", methods=["POST"])
def api_hadse_validate():
    policy_id = request.args.get("policy_id", "policy_general_data")
    return jsonify(call_service("hadse", f"/validate?policy_id={policy_id}", "POST", request.json))


@app.route("/api/hadse/policies")
def api_hadse_policies():
    return jsonify(call_service("hadse", "/policies"))


@app.route("/api/auditchain/chain")
def api_auditchain_chain():
    return jsonify(call_service("auditchain", "/chain"))


@app.route("/api/auditchain/verify")
def api_auditchain_verify():
    return jsonify(call_service("auditchain", "/chain/verify"))


@app.route("/api/auditchain/records")
def api_auditchain_records():
    return jsonify(call_service("auditchain", "/records"))


@app.route("/api/trainer/train", methods=["POST"])
def api_trainer_train():
    return jsonify(call_service("trainer", "/train", "POST", request.json))


@app.route("/api/trainer/models")
def api_trainer_models():
    return jsonify(call_service("trainer", "/models"))


@app.route("/api/trainer/runs")
def api_trainer_runs():
    return jsonify(call_service("trainer", "/runs"))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8888, debug=True)
