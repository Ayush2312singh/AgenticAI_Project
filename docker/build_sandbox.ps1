# Build (or rebuild) the sandbox image used to run uploaded projects' tests.
# Run this once after cloning the project, and again whenever sandbox.Dockerfile changes.
docker build -t agentic-sandbox:py312 -f docker/sandbox.Dockerfile .
