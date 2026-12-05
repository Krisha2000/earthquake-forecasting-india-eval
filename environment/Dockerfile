# Candidate CPU base for dependency experimentation, not the recorded GPU runtime.
# Building this image or running GPU workloads has not been validated.
FROM python:3.13.3-slim
WORKDIR /workspace
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
CMD ["python", "--version"]
