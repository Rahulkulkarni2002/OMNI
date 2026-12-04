from fastapi import FastAPI
from pydantic import BaseModel
import time

from agent import run_agent
from trajectory_log import log_trajectory

app = FastAPI()


class QuestionRequest(BaseModel):
    question: str


class Source(BaseModel):
    title: str
    url: str


class ReasoningStep(BaseModel):
    tool: str
    detail: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[Source]
    reasoning: list[ReasoningStep]


@app.get("/")
async def root():
    return {"status": "Omni backend is running"}


@app.post("/ask", response_model=AnswerResponse)
async def ask(request: QuestionRequest):
    started = time.time()
    result = run_agent(request.question)
    log_trajectory(request.question, result, time.time() - started)
    return AnswerResponse(
        answer=result["answer"],
        sources=[Source(**s) for s in result["sources"]],
        reasoning=[ReasoningStep(**r) for r in result["reasoning"]],
    )


if __name__ == "__main__":
    import uvicorn
    import os
    # Port 8000 by default; set OMNI_PORT to use another one (e.g. when 8000 is taken)
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("OMNI_PORT", "8000")))
