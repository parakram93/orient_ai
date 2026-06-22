from .embeddings import embedding_model
import faiss
import numpy as np
import pickle



def search_chunks(question:str, k:int = 3):

    index = faiss.read_index(
    "vectorstore/index.faiss"
    )
    with open("vectorstore/chunks.pkl", "rb") as f:
        document_chunks = pickle.load(f)    
    query_embedding = embedding_model.encode([question], convert_to_numpy= True)
    
    query_embedding = np.array(query_embedding, dtype = "float32")
    
    distances, indices = index.search(query_embedding, k) #"Find k chunk vectors most similar to query vector"

    retrieved_chunks = []
    for idx in indices[0]:
        retrieved_chunks.append(document_chunks[idx].page_content)
        
    return "\n\n".join(retrieved_chunks)

