import sys
import unittest
import json
import time
from pathlib import Path

# Ensure /workspace is in path
sys.path.append("/workspace")

def run_test_suite_and_save_summary():
    print("Initializing Phase 13 testing runner...")
    reports_dir = Path("/workspace/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    # Load test suite
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir="/workspace/tests", pattern="test_*.py")
    
    # Run tests programmatically
    runner = unittest.TextTestRunner(verbosity=2)
    start_time = time.time()
    result = runner.run(suite)
    duration = time.time() - start_time
    
    # Compile results
    summary = {
        "tests_run": result.testsRun,
        "failures_count": len(result.failures),
        "errors_count": len(result.errors),
        "skipped_count": len(result.skipped),
        "was_successful": result.wasSuccessful(),
        "duration_seconds": duration,
        "failures_details": [
            {
                "test_case": str(test),
                "traceback": err
            } for test, err in result.failures
        ],
        "errors_details": [
            {
                "test_case": str(test),
                "traceback": err
            } for test, err in result.errors
        ]
    }
    
    output_path = reports_dir / "testing_summary.json"
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=4)
        
    print(f"\nPhase 13 tests completed programmatically!")
    print(f"Tests Run: {result.testsRun}, Failures: {len(result.failures)}, Errors: {len(result.errors)}")
    print(f"Test summary written to: {output_path}")

if __name__ == "__main__":
    run_test_suite_and_save_summary()
