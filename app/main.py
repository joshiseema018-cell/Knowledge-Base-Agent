from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from app.agent import ask_agent
from app.llm import AgentError
from app.config import PROJECT_DIR

app = FastAPI(title="Knowledge Base RAG Agent")
templates = Jinja2Templates(directory=str(PROJECT_DIR / "templates"))

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"question": "", "answer": None, "sources": [], "error": None},
    )

@app.post("/", response_class=HTMLResponse)
async def submit_question(request: Request, question: str = Form(...)):
    if not question.strip():
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "question": question, "answer": None, "sources": [],
                "error": "Please enter a question.",
            },
        )
    try:
        result = ask_agent(question)
        context = {
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "error": None,
        }
    except AgentError as exc:
        context = {
            "question": question, "answer": None, "sources": [],
            "error": str(exc),
        }
    return templates.TemplateResponse(
        request=request, name="index.html", context=context
    )
