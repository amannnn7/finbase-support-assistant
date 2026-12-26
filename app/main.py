import logging
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

load_dotenv()

from . import llm
from .rag import Retriever

app = FastAPI(title="FinBase Customer Support Assistant")
retriever = Retriever()
log = logging.getLogger("finbase")


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    history: list[Message] = []


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent.parent / "static" / "index.html")


@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        query = llm.standalone_question(request.question, request.history)
        return llm.answer(query, retriever.search(query, 8))
    except Exception:
        log.exception("chat failed")
        raise HTTPException(502, "The assistant is unavailable right now. Please try again.")
