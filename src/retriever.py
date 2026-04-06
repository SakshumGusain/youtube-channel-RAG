from injection import index_channel
from fetch_channel import get_embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from openai import OpenAI
import os
from dotenv import load_dotenv
import re


load_dotenv()


client = OpenAI(
    api_key=os.getenv('GEMINI_KEY'),
    base_url=os.getenv('GEMINI_BASE_URL')
)

def sanitize_collection_name(url: str) -> str:
    name = re.sub(r'https?://(www\.)?youtube\.com/@?', '', url)
    name = re.sub(r'[^a-zA-Z0-9_-]', '_', name)
    return name.strip('_').lower()


def query_channel(question: str, channel_link: str):
    index_channel(channel_url=channel_link)
    embedding_model = FastEmbedEmbeddings()
    
    vector_store = QdrantVectorStore.from_existing_collection(
        url="http://localhost:6333",
        collection_name=sanitize_collection_name(channel_link),
        embedding=embedding_model,
    )
    
    results = vector_store.similarity_search(query=question)

    context = "\n\n".join([
        f"[Video: https://youtube.com/watch?v={doc.metadata['video_id']}]\n{doc.page_content}"
        for doc in results
    ])

    sources = list({
        f"https://youtube.com/watch?v={doc.metadata['video_id']}"
        for doc in results
    })

    SYSTEM_PROMPT = f"""
        Answer the question using ONLY the YouTube transcript context below.
        Include which video(s) the information came from.
        If the answer is not found in the context, say "I don't know based on the available transcripts."

        Context:
        {context}

        Sources:
        {chr(10).join(sources)}
        
        Question: {question}
        Answer: 
    """
    
    response = client.chat.completions.create(
        model="gemini-3-flash-preview",
        messages=[
            {'role': 'system', 'content': SYSTEM_PROMPT.format(context=context)},
            {'role': 'user', 'content': question}
        ]
    )
    
    return {
        'answer': response.choices[0].message.content,
        'sources': sources
    }
    