from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from fetch_channel import get_channel_video_ids, get_embeddings, get_transcript, chunk_text


def index_channel(channel_url: str):
    """Fetch, transcribe, chunk, embed and store"""
    print(f"Fetching video IDs from channel...")
    video_ids = get_channel_video_ids(channel_url)

    indexed = 0
    for video_id in video_ids:
        transcript = get_transcript(video_id)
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
        embeddings = get_embeddings(chunks)
            
        vector_store = QdrantVectorStore.from_documents(
            documents=documents,
            embedding=embeddings,
            url="http://localhost:6333",
            collection_name="youtube channel"
        )
        indexed += 1

    print(f"Indexed {indexed} videos.")
            
