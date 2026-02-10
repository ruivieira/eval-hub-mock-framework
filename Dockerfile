# Mock LMEval Adapter
# Lightweight container for testing and development
FROM registry.access.redhat.com/ubi9/python-311:latest

USER root

# Install skopeo for OCI artifact pushing
RUN dnf install -y skopeo && dnf clean all

# Switch back to default user
USER default

WORKDIR /opt/app-root/src

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the mock adapter
COPY main.py .

# Create output directory
RUN mkdir -p /opt/app-root/src/output && chmod g+rwx /opt/app-root/src/output

# Create meta directory for job spec mounting
RUN mkdir -p /opt/app-root/src/meta && chmod g+rwx /opt/app-root/src/meta

# Environment variables
ENV PYTHONUNBUFFERED=1
ENV EVALHUB_JOB_SPEC_PATH=/opt/app-root/src/meta/job.json

# Default mock configuration (can be overridden)
ENV MOCK_DELAY_SECONDS=2
ENV MOCK_SCORE_MIN=0.5
ENV MOCK_SCORE_MAX=0.95

# Run as non-root user
USER 65532:65532

# Entry point
CMD ["python", "main.py"]
