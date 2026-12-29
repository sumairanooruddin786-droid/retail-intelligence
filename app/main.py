from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .agents import DATA, STORE, manager
from .core import ROOT, OUT

app = FastAPI(title="Retail Intelligence")

class Ask(BaseModel):
    query: str = Field(min_length=2, max_length=500)

@app.get("/")
def home(): return FileResponse(ROOT / "static" / "index.html")

@app.get("/api/dashboard")
def dashboard(): return {**DATA, "embedding": STORE.kind}

@app.post("/api/ask")
def ask(body: Ask): return manager(body.query)

@app.get("/api/reviews.csv")
def reviews(): return FileResponse(OUT / "classified_reviews.csv", filename="classified_reviews.csv")
