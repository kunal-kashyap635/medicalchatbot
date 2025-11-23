from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from schema.user_input import ChatQuery
from model.chatbot_model import ask_medbot

app = FastAPI(title="Medical Chatbot API")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/health")
def healthcheck():
    return {"status": "OK", "Author": "Kunal Kashyap", "Version": "1.0.0"}

@app.post("/chat")
def chat_with_bot(data: ChatQuery):
    try:
        answer = ask_medbot(data.question)
        return JSONResponse(status_code=200, content={"response": answer})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
