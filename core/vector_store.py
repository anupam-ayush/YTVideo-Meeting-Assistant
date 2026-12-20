import os
import re
from datetime import datetime
import chromadb

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_embedding_model = None

def get_embedding():
    # return HuggingFaceEmbeddings(
    #     model_name = EMBEDDING_MODEL,
    #     model_kwargs = {"device": "cpu"}
    # )

    #caching so that it prevents from re-initialisation everytime
    #reuse of same object
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    return _embedding_model



######################################
def make_collection_name(title: str) -> str:
    """
    Making meeting title into a unique, Chroma-valid collection name for retrieval.
    """

    new_collection_name = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    new_collection_name = new_collection_name[:40].strip("_") or "meeting"
    stamp = datetime.now().strftime("%H%M%S_%d%m%Y") #"%Y%m%d_%H%M%S")
    return f"{new_collection_name}_{stamp}"



def list_saved_collections() -> list[str]:
    """
    Return all saved meeting collection names (newest first).
    """

    if not os.path.exists(CHROMA_DIR):
        return []
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    columns = client.list_collections()
    #chromav0.6< returns string otherwise returns Collection() objects
    #hence uniforming
    names = [c.name if hasattr(c, "name") else str(c) for c in columns]

    return list(names)




##########################################





def build_vector_store(transcript: str, title: str = "", summary: str = "", collection_name: str = COLLECTION_NAME) -> Chroma:
    print(f"Building vector store '{collection_name}'...")

    #splitting the text
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 150
    )

    chunks = splitter.split_text(transcript)
    
    #storing chunks as docs for text embedding
    docs = [
        Document(page_content = chunk, metadata = {'chunk_index': i})
        for i, chunk in enumerate(chunks)
    ]

    #deleting the past videos rag files if present
    #otherwise use different collection name everytime to prevent mixing
    # try:
    #     client.delete_collection(collection_name)
    # except Exception:
    #     pass    # collection didn't exist yet

    # Store title + summary as an overview doc so global & metadata questions work in Option 2
    if title or summary:
        overview_text = f"Meeting Title: {title}\n\nMeeting Summary:\n{summary}"
        docs.insert(0, Document(page_content=overview_text, metadata={"type": "overview"}))
    
    
    #storing docs into chroma db
    embeddings = get_embedding()
    vector_store = Chroma.from_documents(
        documents= docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=CHROMA_DIR
    )

    return vector_store


def load_vector_store(collection_name: str = COLLECTION_NAME) -> Chroma:
    embeddings = get_embedding()
    # retrieving the location of db
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function= embeddings,
        persist_directory=CHROMA_DIR
    )

    return vector_store


def get_retriever(vector_store: Chroma, k: int = 8):

    ## using similarity search
    # return vector_store.as_retriever(
    #     search_type = 'similarity',
    #     search_kwargs = {"k": k}
    # )
    #using mmr search
    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": 14, "lambda_mult": 0.6},
    )
