from fastapi import FastAPI

from backend.api import repositories

app = FastAPI(title="Agentic Dev Assistant")
app.include_router(repositories.router)


@app.get("/health")
def health():
    return {"status": "ok"}
