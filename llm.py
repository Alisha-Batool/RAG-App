import os
from groq import Groq
from retriever import get_retriever
from config import *

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def query_rag(query):
    retriever = get_retriever()
    docs = retriever.get_relevant_documents(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
Answer the question using ONLY the context below.
If the answer is not present, say "Not found".

Context:
{context}

Question:
{query}
Answer:
"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return {
        "result": response.choices[0].message.content,
        "source_documents": docs
    }