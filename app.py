import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from fastapi import FastAPI, Query
from src.retriever import query_channel
from fastapi.responses import JSONResponse

app = FastAPI()

@app.get("/")
def home():
    return {'message': 'YouTube channel RAG application'}


@app.get("/query")
def rag_query(
    question: str = Query(..., description="Question to ask for particular youtube channel"),
    channel_link: str = Query(..., description="YouTube channel link")
    ):
    result = query_channel(question, channel_link)
    
    return JSONResponse(status_code=200, content=result)

    
    