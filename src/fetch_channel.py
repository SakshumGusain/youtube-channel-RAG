from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.proxies import WebshareProxyConfig
from yt_dlp import YoutubeDL
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
from fastembed import TextEmbedding
import os


def get_channel_video_ids(channel_url: str) -> List[str]:
    """Fetch all video ID's from YouTube channel"""
    ydl_opts = {
        'extract_flat': True,
        'quiet': True,
        'playlistend': 1
    }
    
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(channel_url, download=False)
        return [entry['id'] for entry in info['entries']]
    
def get_transcript(video_id: str) -> str:
    """Fetch transcript for a single video"""
    try:
        ytt_api = YouTubeTranscriptApi(
            proxy_config=WebshareProxyConfig(
                proxy_username=os.getenv('PROXY_USERNAME'),
                proxy_password=os.getenv('PROXY_PASSWORD')
            )
        )
        transcript = ytt_api.fetch(video_id, languages=['en'])
        return " ".join([chunk.get('text') for chunk in transcript.to_raw_data()])
    except Exception as e:
        print(f"Skipping {video_id}: {e}")
        return None # skipping video with no transcription
    
def chunk_text(text: str, chunk_size: int = 500) -> list[str]:
    """Splitting transcript into overlapping text"""
    chunking_method = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=100
    )
    
    chunks = chunking_method.split_text(text=text)
    return chunks

def get_embeddings(text: List[str] | str):
    """creating embedding general function for injection and well as retrieval phase"""
    embedding_model = TextEmbedding()
    response = embedding_model.embed(text)
    return list(next(response))
