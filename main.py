#!/usr/bin/env python3
"""Mock LMEval adapter for testing and development.

This mock adapter has the same interface as the real LMEval adapter but returns
simulated results without running actual evaluations. Useful for:
- Testing the eval-hub service end-to-end
- Development without GPU resources
- CI/CD pipelines

Configuration is provided via a job spec JSON file mounted at /meta/job.json in Kubernetes.
The callback_url in the job spec defines where status updates and results are sent.

Required environment variables:
- REGISTRY_URL: OCI registry URL

Optional environment variables:
- EVALHUB_JOB_SPEC_PATH: path to the job spec JSON (defaults to /meta/job.json in k8s mode)
- MOCK_DELAY_SECONDS: delay between phases to simulate work (default: 2)
- MOCK_SCORE_MIN: minimum mock score (default: 0.5)
- MOCK_SCORE_MAX: maximum mock score (default: 0.95)
"""

import json
import logging
import os
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evalhub import __version__ as evalhub_sdk_version
from evalhub.adapter import (
    DefaultCallbacks,
    EvaluationResult,
    ErrorInfo,
    FrameworkAdapter,
    JobCallbacks,
    JobPhase,
    JobResults,
    JobSpec,
    JobStatus,
    JobStatusUpdate,
    MessageInfo,
    OCIArtifactSpec,
)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Mock configuration from environment
MOCK_DELAY_SECONDS = float(os.getenv("MOCK_DELAY_SECONDS", "2"))
MOCK_SCORE_MIN = float(os.getenv("MOCK_SCORE_MIN", "0.5"))
MOCK_SCORE_MAX = float(os.getenv("MOCK_SCORE_MAX", "0.95"))


def _jsonable(value: Any) -> Any:
    """Best-effort conversion to JSON-serializable types."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def _status_message(text: str, code: str = "status_update") -> MessageInfo:
    return MessageInfo(message=text, message_code=code)


def _mock_delay(seconds: float = MOCK_DELAY_SECONDS) -> None:
    """Simulate work by sleeping."""
    if seconds > 0:
        logger.info(f"Simulating work for {seconds:.1f}s...")
        time.sleep(seconds)


def _generate_mock_score() -> float:
    """Generate a random mock score within configured bounds."""
    return round(random.uniform(MOCK_SCORE_MIN, MOCK_SCORE_MAX), 4)


# Predefined mock metrics for common benchmarks
MOCK_METRICS = {
    "arc_challenge": ["acc", "acc_norm"],
    "arc_easy": ["acc", "acc_norm"],
    "hellaswag": ["acc", "acc_norm"],
    "mmlu": ["acc"],
    "truthfulqa": ["mc1", "mc2"],
    "winogrande": ["acc"],
    "gsm8k": ["exact_match", "flexible_extract"],
    "boolq": ["acc"],
    "piqa": ["acc", "acc_norm"],
    "openbookqa": ["acc", "acc_norm"],
}


def _get_metrics_for_benchmark(benchmark_id: str) -> list[str]:
    """Get appropriate metrics for a benchmark."""
    # Check if we have predefined metrics
    for known_benchmark, metrics in MOCK_METRICS.items():
        if known_benchmark in benchmark_id.lower():
            return metrics
    # Default metrics
    return ["acc", "f1"]


class MockLMEvalAdapter(FrameworkAdapter):
    """Mock LM Evaluation Harness adapter for testing.

    This adapter simulates the LMEval adapter behavior without running
    actual evaluations. It reports realistic progress through all phases
    and generates plausible mock results.
    """

    def run_benchmark_job(self, config: JobSpec, callbacks: JobCallbacks) -> JobResults:
        """Run mock LMEval benchmark with evalhub callbacks.

        Args:
            config: Job specification to execute
            callbacks: Callback handler for status and results

        Returns:
            JobResults: Mock evaluation results

        Raises:
            RuntimeError: If mock evaluation is configured to fail
        """
        start_time = time.time()

        try:
            job_id = config.id
            benchmark_id = config.benchmark_id
            model_name = config.model.name
            num_examples = config.num_examples or 100

            # Adapter-specific params from benchmark_config
            benchmark_cfg = config.benchmark_config
            num_fewshot = int(benchmark_cfg.get("num_few_shot", 0))

            # Check if mock should fail (for testing error handling)
            if benchmark_cfg.get("mock_fail", False):
                raise RuntimeError("Mock configured to fail for testing")

            # Phase 1: Initialization
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.INITIALIZING,
                    progress=0.0,
                    message=_status_message(
                        f"[MOCK] Initializing evaluation for {benchmark_id}"
                    ),
                )
            )

            logger.info("=" * 60)
            logger.info("MOCK LMEval Adapter - Simulated Evaluation")
            logger.info("=" * 60)
            logger.info(f"Job ID: {job_id}")
            logger.info(f"Model: {model_name}")
            logger.info(f"Benchmark: {benchmark_id}")
            logger.info(f"Examples limit: {num_examples}")
            logger.info(f"Few-shot: {num_fewshot}")
            logger.info(f"Mock delay: {MOCK_DELAY_SECONDS}s per phase")
            logger.info("=" * 60)

            _mock_delay()

            # Phase 2: Loading data
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.LOADING_DATA,
                    progress=0.1,
                    message=_status_message(
                        f"[MOCK] Loading benchmark data for {benchmark_id}"
                    ),
                )
            )

            _mock_delay()

            # Phase 3: Running evaluation (simulate longer)
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.RUNNING_EVALUATION,
                    progress=0.2,
                    message=_status_message(f"[MOCK] Running evaluation on {model_name}"),
                )
            )

            # Simulate progress updates during evaluation
            for progress in [0.3, 0.4, 0.5, 0.6, 0.7]:
                _mock_delay(MOCK_DELAY_SECONDS / 2)
                callbacks.report_status(
                    JobStatusUpdate(
                        status=JobStatus.RUNNING,
                        phase=JobPhase.RUNNING_EVALUATION,
                        progress=progress,
                        message=_status_message(
                            f"[MOCK] Evaluation progress: {int(progress * 100)}%"
                        ),
                    )
                )

            # Phase 4: Post-processing
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.POST_PROCESSING,
                    progress=0.8,
                    message=_status_message("[MOCK] Processing evaluation results"),
                )
            )

            _mock_delay()

            # Generate mock results
            metrics = _get_metrics_for_benchmark(benchmark_id)
            evaluation_results = []
            overall_score = None

            for metric_name in metrics:
                score = _generate_mock_score()
                evaluation_results.append(
                    EvaluationResult(
                        metric_name=metric_name,
                        metric_value=score,
                    )
                )
                if overall_score is None:
                    overall_score = score

            # Mock stderr (standard error) value
            if len(metrics) > 0:
                evaluation_results.append(
                    EvaluationResult(
                        metric_name=f"{metrics[0]}_stderr",
                        metric_value=round(random.uniform(0.01, 0.05), 4),
                    )
                )

            duration = time.time() - start_time

            # Create job results
            job_results = JobResults(
                id=job_id,
                benchmark_id=benchmark_id,
                model_name=model_name,
                results=evaluation_results,
                overall_score=overall_score,
                num_examples_evaluated=num_examples,
                duration_seconds=duration,
                completed_at=datetime.now(UTC),
                evaluation_metadata={
                    "lmeval_version": "mock-1.0.0",
                    "framework": "mock-lm-evaluation-harness",
                    "mock": True,
                    "mock_delay_seconds": MOCK_DELAY_SECONDS,
                    "config": {
                        "num_fewshot": num_fewshot,
                        "benchmark_id": benchmark_id,
                        "model_name": model_name,
                    },
                    "job_spec": _jsonable(config.model_dump()),
                },
            )

            # Phase 5: Persist artifacts
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.RUNNING,
                    phase=JobPhase.PERSISTING_ARTIFACTS,
                    progress=0.9,
                    message=_status_message("[MOCK] Persisting evaluation artifacts"),
                )
            )

            # Save results to file
            output_dir = Path(__file__).parent / "output"
            output_dir.mkdir(parents=True, exist_ok=True)

            results_file = output_dir / f"results_{job_id}.json"
            with open(results_file, "w") as f:
                json.dump(
                    job_results.model_dump(mode="json"),
                    f,
                    indent=2,
                    default=str,
                )

            # Create OCI artifact
            oci_spec = OCIArtifactSpec(
                files=[results_file],
                base_path=output_dir,
                title=f"Mock LMEval Results - {benchmark_id}",
                description=f"Mock evaluation results for {model_name} on {benchmark_id}",
                annotations={
                    "org.opencontainers.image.created": datetime.now(UTC).isoformat(),
                    "org.evalhub.benchmark": benchmark_id,
                    "org.evalhub.model": model_name,
                    "org.evalhub.job_id": job_id,
                    "org.evalhub.mock": "true",
                },
                id=job_id,
                benchmark_id=benchmark_id,
                model_name=model_name,
            )

            oci_result = callbacks.create_oci_artifact(oci_spec)
            job_results.oci_artifact = oci_result
            logger.info(f"OCI artifact created: {oci_result.reference}")

            # Return results (will be reported by entrypoint)
            return job_results

        except Exception as e:
            logger.error(f"Mock evaluation failed: {e}", exc_info=True)

            # Report failure
            callbacks.report_status(
                JobStatusUpdate(
                    status=JobStatus.FAILED,
                    phase=JobPhase.COMPLETED,
                    progress=0.0,
                    message=_status_message(
                        "[MOCK] Evaluation failed", code="evaluation_failed"
                    ),
                    error=ErrorInfo(
                        message=str(e),
                        message_code="evaluation_failed",
                    ),
                    error_details={"exception_type": type(e).__name__},
                )
            )

            raise RuntimeError(f"Mock evaluation failed: {e}") from e


def main() -> int:
    """Main entry point.

    The adapter automatically loads:
    - Settings from environment variables (REGISTRY_URL, etc.)
    - JobSpec from /meta/job.json (mounted via ConfigMap in Kubernetes)

    Returns:
        int: Exit code (0 for success, 1 for failure)
    """
    try:
        # Option 1: Pass job spec path directly (no env var needed)
        adapter = MockLMEvalAdapter(job_spec_path="/meta/job.json")

        # Option 2: Use environment variable
        # export EVALHUB_JOB_SPEC_PATH=/path/to/job.json
        # adapter = MockLMEvalAdapter()

        # Option 3: Auto-detect (uses /meta/job.json in k8s mode)
        # adapter = MockLMEvalAdapter()

        logger.info("=" * 80)
        logger.info("Mock LMEval EvalHub Adapter")
        logger.info("=" * 80)
        logger.info(f"EvalHub SDK version: {evalhub_sdk_version}")
        logger.info("⚠️  THIS IS A MOCK ADAPTER - NO ACTUAL EVALUATION IS PERFORMED")
        logger.info("=" * 80)
        logger.info(f"Loaded job spec from: {adapter.settings.resolved_job_spec_path}")
        logger.info("Job spec configuration:")
        logger.info(f"  Job ID: {adapter.job_spec.id}")
        logger.info(f"  Benchmark: {adapter.job_spec.benchmark_id}")
        logger.info(f"  Model: {adapter.job_spec.model.name}")
        logger.info(f"  Examples: {adapter.job_spec.num_examples}")
        few_shot = adapter.job_spec.benchmark_config.get("num_few_shot")
        logger.info(f"  Few-shot: {few_shot}")
        logger.info("=" * 80)
        logger.info(f"Callback URL: {adapter.job_spec.callback_url}")
        logger.info(f"Provider ID: lm_evaluation_harness")
        logger.info(f"OCI registry configured: {adapter.settings.registry_url}")
        logger.info(f"Mock delay: {MOCK_DELAY_SECONDS}s per phase")
        logger.info(f"Mock score range: [{MOCK_SCORE_MIN}, {MOCK_SCORE_MAX}]")
        logger.info("=" * 80)

        # Initialize callbacks using job spec callback_url and adapter settings
        callbacks = DefaultCallbacks(
            job_id=adapter.job_spec.id,
            benchmark_id=adapter.job_spec.benchmark_id,
            provider_id="lm_evaluation_harness",  # Mock uses same provider ID as real adapter
            sidecar_url=adapter.job_spec.callback_url,
            registry_url=adapter.settings.registry_url,
            registry_username=adapter.settings.registry_username,
            registry_password=adapter.settings.registry_password,
            insecure=bool(adapter.settings.registry_insecure),
        )

        # Run mock evaluation
        results = adapter.run_benchmark_job(adapter.job_spec, callbacks)

        logger.info("=" * 80)
        logger.info("Mock evaluation completed successfully")
        logger.info(f"Overall score: {results.overall_score}")
        logger.info(f"Examples evaluated: {results.num_examples_evaluated}")
        logger.info(f"Duration: {results.duration_seconds:.2f}s")
        logger.info("=" * 80)

        # Report final results
        callbacks.report_results(results)

        # Report metrics to MLflow (if experiment is configured)
        callbacks.report_metrics_to_mlflow(results, adapter.job_spec)

        return 0

    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
