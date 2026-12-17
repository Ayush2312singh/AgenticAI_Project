from fastapi import FastAPI

app = FastAPI(title="Agentic Dev Assistant")


@app.get("/health")
def health():
    return {"status": "ok"}