
from rag import pdf_processing
from rag import embedding_model
import numpy as np
from langchain_core.tools import tool
from sentence_transformers import SentenceTransformer
import faiss  
from rag.retrieval import search_chunks 
    
@tool 
def search_document(question:str) ->str:
    """ search the leaded pdf document for relevant information"""
    
    return search_chunks(question)