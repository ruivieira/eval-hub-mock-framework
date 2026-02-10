# Mock LMEval Adapter

A lightweight mock implementation of the LMEval adapter for testing and development purposes.

## Purpose

This mock adapter has the same interface as the real LMEval adapter but returns simulated results without running actual evaluations. It's useful for:

- **Testing the eval-hub service end-to-end** without GPU resources
- **Development** when you don't need real evaluation results
- **CI/CD pipelines** for integration testing
- **Demos** that need predictable timing

## Features

- Same interface as the real LMEval adapter (uses `evalhub.adapter` SDK)
- Reports realistic progress through all evaluation phases
- Generates plausible mock results with configurable score ranges
- Creates OCI artifacts with mock results
- Configurable delays to simulate work

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `EVALHUB_JOB_SPEC_PATH` | `/opt/app-root/src/meta/job.json` | Path to the job spec JSON |
| `REGISTRY_URL` | (required) | OCI registry URL for artifact storage |
| `REGISTRY_USERNAME` | (optional) | Registry username |
| `REGISTRY_PASSWORD` | (optional) | Registry password/token |
| `MOCK_DELAY_SECONDS` | `2` | Delay between phases to simulate work |
| `MOCK_SCORE_MIN` | `0.5` | Minimum mock score |
| `MOCK_SCORE_MAX` | `0.95` | Maximum mock score |

### Benchmark Config Options

In the job spec's `benchmark_config`, you can set:

```json
{
  "benchmark_config": {
    "mock_fail": true,  // Force the mock to fail (for testing error handling)
    "num_few_shot": 5   // Reported in results (no effect on mock)
  }
}
```

## Building

```bash
# Build the container image
just build-mock-lmeval

# Push to registry
just push-mock-lmeval

# Or build and push in one command
just release-mock-lmeval
```

## Usage

The mock adapter is used the same way as the real LMEval adapter. The eval-hub service just needs to use the mock image instead:

```yaml
# In your operator config or job spec
image: quay.io/ruimvieira/mock-lmeval:latest
```

## Mock Results

The adapter generates realistic-looking results based on the benchmark type:

| Benchmark | Metrics Generated |
|-----------|------------------|
| `arc_challenge`, `arc_easy` | `acc`, `acc_norm` |
| `hellaswag` | `acc`, `acc_norm` |
| `mmlu` | `acc` |
| `truthfulqa` | `mc1`, `mc2` |
| `winogrande` | `acc` |
| `gsm8k` | `exact_match`, `flexible_extract` |
| `boolq`, `piqa`, `openbookqa` | `acc`, `acc_norm` |
| (other) | `acc`, `f1` |

All scores are randomly generated within the configured range (`MOCK_SCORE_MIN` to `MOCK_SCORE_MAX`).

## Development

To run locally (outside container):

```bash
cd mock-lmeval
pip install -r requirements.txt

# Set required environment variables
export REGISTRY_URL=quay.io/your-org
export EVALHUB_JOB_SPEC_PATH=./test-job.json

# Run the adapter
python main.py
```
