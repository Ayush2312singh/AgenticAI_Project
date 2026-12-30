# Image used to run an uploaded project's own tests, isolated from the host.
FROM python:3.12-slim

# A non-root user, so the test code does not run as root.
RUN useradd --create-home --uid 1000 runner
WORKDIR /work

RUN pip install --no-cache-dir --default-timeout=60 pytest==9.2.0 pytest-timeout==2.4.0 \
 && rm -rf /root/.cache

USER runner