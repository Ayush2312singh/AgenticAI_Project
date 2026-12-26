from dotenv import load_dotenv
from fastapi import FastAPI

from backend.api import repositories

load_dotenv()  # reads GROQ_API_KEY and other settings from the .env file, if there is one

app = FastAPI(title="Agentic Dev Assistant")
app.include_router(repositories.router)


@app.get("/health")
def health():
    return {"status": "ok"}
