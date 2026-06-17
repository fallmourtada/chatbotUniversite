from fastapi import FastAPI
from pydantic import BaseModel

from rag import poser_question

app = FastAPI(
    title="API RAG Universitaire"
)

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def home():
    return {
        "message": "API RAG opérationnelle"
    }

@app.post("/question")
def question(data: QuestionRequest):

    reponse = poser_question(data.question)

    return {
        "question": data.question,
        "reponse": reponse
    }
