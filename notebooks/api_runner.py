import json
import logging

# Ensure workspace root is in sys.path
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.append("/workspace")

from deployment.api.main import app

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def run_api_verification_suite():
    """
    Executes an automated, in-memory integration verification suite for our
    FastAPI service. Uses TestClient to boot the app lifespan (querying the local database
    model registry, loading and caching binary trees), and runs diagnostic HTTP requests.
    """
    logger.info("Initializing Automated API Integration Testing Suite...")

    # 1. Instantiate the TestClient inside a context manager to trigger lifespan events
    try:
        with TestClient(app) as client:
            logger.info("TestClient initialized, database model loaded successfully.")

            # -------------------------------------------------------------
            # TEST 1: Healthcheck Endpoint
            # -------------------------------------------------------------
            logger.info("TEST 1: Querying /health route...")
            response = client.get("/health")
            assert (
                response.status_code == 200
            ), f"Expected 200, got {response.status_code}"
            health_data = response.json()
            logger.info(f"Health Response: {health_data}")
            assert health_data["status"] == "healthy", "Server should be healthy"
            assert health_data["model_loaded"] is True, "Model must be loaded"
            assert (
                health_data["model_version"] == "v1.0.0"
            ), f"Unexpected version: {health_data['model_version']}"
            logger.info("TEST 1 PASSED: Health checks verified.")

            # -------------------------------------------------------------
            # TEST 2: Single Valid Prediction (Obvious Password Reset)
            # -------------------------------------------------------------
            logger.info("TEST 2: Querying /predict route with high-confidence query...")
            payload = {"text": "Can you help me reset my password?"}
            response = client.post("/predict", json=payload)
            assert (
                response.status_code == 200
            ), f"Expected 200, got {response.status_code}"
            predict_data = response.json()
            logger.info(f"Prediction Response: {predict_data}")
            assert (
                predict_data["intent"] == "password_reset"
            ), f"Expected password_reset, got {predict_data['intent']}"
            assert (
                predict_data["confidence"] >= 0.60
            ), f"Expected high confidence, got {predict_data['confidence']}"
            logger.info(
                "TEST 2 PASSED: High-confidence single intent prediction verified."
            )

            # -------------------------------------------------------------
            # TEST 3: SLA Confidence Fallback Routing (Gibberish Input)
            # -------------------------------------------------------------
            logger.info(
                "TEST 3: Querying /predict with low-confidence / gibberish query..."
            )
            payload = {"text": "orange juice apple banana"}
            response = client.post("/predict", json=payload)
            assert (
                response.status_code == 200
            ), f"Expected 200, got {response.status_code}"
            fallback_data = response.json()
            logger.info(f"Fallback Response: {fallback_data}")
            # Gibberish input should trigger the 60% confidence safeguard and route to human_agent
            assert (
                fallback_data["intent"] == "human_agent"
            ), f"Fallback failed! Expected human_agent, got {fallback_data['intent']}"
            logger.info(
                "TEST 3 PASSED: Low-confidence safety routing to human agent verified."
            )

            # -------------------------------------------------------------
            # TEST 4: Pydantic Schema Validation Limits (Empty Input)
            # -------------------------------------------------------------
            logger.info(
                "TEST 4: Querying /predict with empty text (Schema Violation)..."
            )
            payload = {"text": ""}
            response = client.post("/predict", json=payload)
            # Should be rejected by Pydantic with 422 Unprocessable Entity
            assert (
                response.status_code == 422
            ), f"Expected 422, got {response.status_code}"
            logger.info(
                f"Empty text validation rejected correctly. Details: {response.json()['detail'][0]['msg']}"
            )
            logger.info("TEST 4 PASSED: Empty text constraint enforced.")

            # -------------------------------------------------------------
            # TEST 5: Pydantic Schema Validation Limits (Excessive Input)
            # -------------------------------------------------------------
            logger.info(
                "TEST 5: Querying /predict with exceptionally long string (Schema Violation)..."
            )
            payload = {"text": "A" * 600}  # Over our 500 character cap
            response = client.post("/predict", json=payload)
            assert (
                response.status_code == 422
            ), f"Expected 422, got {response.status_code}"
            logger.info(
                f"Long text validation rejected correctly. Details: {response.json()['detail'][0]['msg']}"
            )
            logger.info("TEST 5 PASSED: Maximum character constraint enforced.")

            # -------------------------------------------------------------
            # TEST 6: Batch Inference Endpoint
            # -------------------------------------------------------------
            logger.info("TEST 6: Querying /predict/batch with multiple queries...")
            batch_payload = {
                "queries": [
                    {"text": "Can you help me reset my password?"},
                    {
                        "text": "The product arrived damaged, I need a refund immediately."
                    },
                    {"text": "Transfer me to a human representative."},
                ]
            }
            response = client.post("/predict/batch", json=batch_payload)
            assert (
                response.status_code == 200
            ), f"Expected 200, got {response.status_code}"
            batch_data = response.json()
            logger.info(f"Batch Response: {batch_data}")
            assert len(batch_data["predictions"]) == 3, "Expected 3 batch responses"
            assert (
                batch_data["predictions"][0]["intent"] == "password_reset"
            ), f"Expected password_reset, got {batch_data['predictions'][0]['intent']}"
            assert (
                batch_data["predictions"][1]["intent"] == "refund_request"
            ), f"Expected refund_request, got {batch_data['predictions'][1]['intent']}"
            assert (
                batch_data["predictions"][2]["intent"] == "human_agent"
            ), f"Expected human_agent, got {batch_data['predictions'][2]['intent']}"
            logger.info(
                "TEST 6 PASSED: Mass batch vectorized inferences completed cleanly."
            )

            # -------------------------------------------------------------
            # Compile and export test report
            # -------------------------------------------------------------
            summary_report = {
                "health_check_status": health_data["status"],
                "active_model_version": health_data["model_version"],
                "test_suite_status": "success",
                "tests_executed": [
                    "test_health_route",
                    "test_high_confidence_inference",
                    "test_low_confidence_fallback",
                    "test_schema_empty_string_rejection",
                    "test_schema_max_character_rejection",
                    "test_vector_batch_inference",
                ],
                "api_base_url": "http://localhost:8000",
            }

            reports_dir = Path("/workspace/reports")
            reports_dir.mkdir(parents=True, exist_ok=True)
            report_path = reports_dir / "api_integration_summary.json"

            with open(report_path, "w") as f:
                json.dump(summary_report, f, indent=4)

            logger.info(
                f"All 6 API integration test assertions passed successfully! Report logged to {report_path}"
            )

    except Exception:
        logger.exception("Critical testing suite failure")
        sys.exit(1)


if __name__ == "__main__":
    run_api_verification_suite()
