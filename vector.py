#import chroma
from pydoc import doc
from re import search
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
import os
import pandas as pd


embedding_model = OllamaEmbeddings(model="mxbai-embed-large") # type: ignore

df = pd.read_csv(r"D:\Projects\practice\RAG_Tutorial\realistic_restaurant_reviews.csv")



add_documents = not os.path.exists("chroma_db")

documents = []
ids = []

if add_documents:
     for i,row in df.iterrows():
          document = Document(
               page_content=row["Review"],
               metadata={"date": row["Date"]}
          )
          documents.append(document)
          ids.append(str(i))

vector_store  = Chroma(collection_name="restaurant_reviews", embedding_function=embedding_model,persist_directory="chroma_db")

if add_documents:
     vector_store.add_documents(documents=documents, ids=ids)


retriever = vector_store.as_retriever(
     search_kwargs={"k": 5}
)