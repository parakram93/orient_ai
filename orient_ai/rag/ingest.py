from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from .embeddings import embedding_model
import numpy as np
import faiss
import pickle
import os
def pdf_processing(pdf_path):


   
    
    reader = PdfReader(pdf_path)
    
    full_text  = []

    for i, page in enumerate(reader.pages):

        text = page.extract_text()

        if text:

            full_text.append(
                Document(
                    page_content=text,
                    metadata={"page": i + 1}
                )
            )
                
    print("chunking document")
    
    splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50
    )
    chunks = splitter.split_documents(full_text)
    chunk_texts = [
    chunk.page_content
    for chunk in chunks
    ]
    
    embeddings = embedding_model.encode(chunk_texts, convert_to_numpy=True)
    embeddings = np.array(embeddings,
                          dtype = "float32")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension) #faiss searches nearest neighbour. we used this instead of top k 
    index.add(embeddings)
    os.makedirs(
    "vectorstore",
    exist_ok=True
)
    faiss.write_index(index, "vectorstore/index.faiss")
    
    with open("vectorstore/chunks.pkl", "wb") as f :
        pickle.dump(chunks,f)
    print("PDF Created successfully")
    
    