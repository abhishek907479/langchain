"""
Ingest data/faq.csv into the 'faq' croma collection.
Run once (or whenever the csv changes): python ingest_faq.py
"""


import os
import pandas as pd
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, embeddings

CHROMA_DIR = "chroma_store"
COLLECTION = "faq"
CSV_PATH = os.path.join("data","faq.csv")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_faq_documents(csv_path: str)-> list[Document]:
    df = pd.read_csv(csv_path)
    docs = []
    for _, row in df.iterrows():
        content = f"Q: {row['question']}\nA: {row['answer']}"
        docs.append(Document(
            page_content=content,
            metadata={"source": "faq","category":row["category"], "faq_id": str(row["id"])}
        ))
    return docs


def main():

    print("Loading FAQ documents from CSV...")
    docs = load_faq_documents(CSV_PATH)
    print(f" {len(docs)} FAQ entries loaded.")

    print("Initialising embedding model")
    embeddings = HuggingFaceEmbeddings(model=EMBED_MODEL)

    print(f"embeddings and storing in chroma collection '{COLLECTION}'...")
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=CHROMA_DIR,
     )
    print(f" Done . {vectorstore._collection.count()} vectors stored.")


if __name__ == "__main__":
    main()
