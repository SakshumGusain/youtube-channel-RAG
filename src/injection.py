from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_core.documents import Document
from fetch_channel import get_channel_video_ids, get_embeddings, get_transcript, chunk_text
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
import time
import re

def sanitize_collection_name(url: str) -> str:
    name = re.sub(r'https?://(www\.)?youtube\.com/@?', '', url)
    name = re.sub(r'[^a-zA-Z0-9_-]', '_', name)
    return name.strip('_').lower()


def index_channel(channel_url: str):
    """Fetch, transcribe, chunk, embed and store"""
    
    print(f"Fetching video IDs from channel...")
    video_ids = get_channel_video_ids(channel_url)

    indexed = 0
    all_documents = []
    for video_id in video_ids:
        transcript = get_transcript(video_id)
        time.sleep(2)
        if not transcript:
            continue
        
        
        chunks = chunk_text(transcript)
        documents = [
            Document(
                page_content=chunk,
                metadata={
                    "video_id": video_id,
                    "channel_url": channel_url,
                    "chunk_index": i,
                }
            )
            for i, chunk in enumerate(chunks)
        ]
        all_documents.extend(documents)
        print(f"Indexed {indexed} videos.")
        indexed += 1
    
    embedding_model = FastEmbedEmbeddings()
            
    vector_store = QdrantVectorStore.from_documents(
        documents=all_documents,
        embedding=embedding_model,
        url="http://localhost:6333",
        collection_name=sanitize_collection_name(channel_url)
    )
            
