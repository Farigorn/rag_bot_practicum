import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_pipeline import answer_question
from settings import RAG_SECURITY_ENABLED, RAG_TOP_K

logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Bot API")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    limit: int = Field(default=RAG_TOP_K, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Поле question не должно быть пустым.",
        )

    try:
        answer = answer_question(
            query=question,
            limit=request.limit,
            security_enabled=RAG_SECURITY_ENABLED,
        )
    except Exception as exc:
        logger.exception("Ошибка при обработке RAG-запроса")
        raise HTTPException(
            status_code=500,
            detail="Не удалось обработать RAG-запрос.",
        ) from exc

    return AskResponse(answer=answer)
