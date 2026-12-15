
import os
import uuid
import fitz

from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama


# =====================================================
# 1. CONFIGURATION
# =====================================================

UPLOAD_DIR = "uploaded_manuals"
CHROMA_DIR = "chroma_db"

EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:latest"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)


# =====================================================
# 2. INITIALIZE FASTAPI
# =====================================================

app = FastAPI(
    title="Grounded RAG Customer Support API",
    description="Customer support chatbot using product manuals",
    version="1.0"
)


# =====================================================
# 3. INITIALIZE OLLAMA MODELS
# =====================================================

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0
)


# =====================================================
# 4. INITIALIZE CHROMA DATABASE
# =====================================================

vectorstore = Chroma(
    collection_name="product_manuals",
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR
)


# =====================================================
# 5. TEXT SPLITTER
# =====================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)


# =====================================================
# 6. REQUEST MODEL
# =====================================================

class QuestionRequest(BaseModel):

    question: str


# =====================================================
# 7. POST /upload
# =====================================================

@app.post("/upload")

async def upload_manual(
    file: UploadFile = File(...)
):

    # Validate PDF file

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    try:

        # Read uploaded PDF

        pdf_bytes = await file.read()

        if not pdf_bytes:

            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty."
            )

        original_filename = Path(file.filename).name

        # Save PDF with a unique filename

        unique_filename = (
            str(uuid.uuid4()) + "_" + original_filename
        )

        file_path = os.path.join(
            UPLOAD_DIR,
            unique_filename
        )

        with open(file_path, "wb") as f:

            f.write(pdf_bytes)


        # =================================================
        # 8. EXTRACT TEXT PAGE BY PAGE
        # =================================================

        pdf_document = fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        documents = []

        for page_index, page in enumerate(pdf_document):

            page_text = page.get_text("text").strip()

            if not page_text:
                continue

            documents.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "source": original_filename,
                        "page": page_index + 1
                    }
                )
            )

        pdf_document.close()

        if not documents:

            raise HTTPException(
                status_code=400,
                detail="No readable text found in the PDF."
            )


        # =================================================
        # 9. SPLIT DOCUMENTS INTO CHUNKS
        # =================================================

        chunks = text_splitter.split_documents(
            documents
        )


        # =================================================
        # 10. STORE EMBEDDINGS IN CHROMADB
        # =================================================

        chunk_ids = [
            str(uuid.uuid4())
            for _ in chunks
        ]

        vectorstore.add_documents(
            documents=chunks,
            ids=chunk_ids
        )


        return {

            "message": "Product manual uploaded successfully!",

            "filename": original_filename,

            "total_pages": len(documents),

            "total_chunks": len(chunks)

        }

    except HTTPException:

        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =====================================================
# 11. GROUNDED SYSTEM PROMPT
# =====================================================

grounded_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are a customer support assistant.

        You must follow these rules strictly:

        1. Answer questions ONLY using the provided context.

        2. Do not use your own knowledge or outside information.

        3. Do not invent product specifications,
           warranty details, company information,
           or any other facts.

        4. If the answer is not explicitly available
           in the provided context, respond with exactly:

           Information not found in documents.

        5. For every factual answer, include the source
           filename and page number.

        6. Use this citation format:

           [Source: filename, Page: page_number]

        7. If the context does not contain enough
           information to answer the question,
           do not guess.

        Retrieved Context:

        {context}
        """
    ),

    (
        "human",
        """
        Customer Question:

        {question}

        Provide an answer based only on the retrieved context.
        """
    )

])


# =====================================================
# 12. POST /grounded-ask
# =====================================================

@app.post("/grounded-ask")

def grounded_ask(request: QuestionRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        # =================================================
        # 13. RETRIEVE TOP 3 RELEVANT CHUNKS
        # =================================================

        retrieved_docs = vectorstore.similarity_search(
            question,
            k=3
        )

        if not retrieved_docs:

            return {
                "question": question,
                "answer": "Information not found in documents.",
                "sources": [],
                "retrieved_chunks": 0
            }


        # =================================================
        # 14. PREPARE CONTEXT WITH CITATIONS
        # =================================================

        context_parts = []

        sources = []

        for doc in retrieved_docs:

            filename = doc.metadata.get(
                "source",
                "Unknown"
            )

            page_number = doc.metadata.get(
                "page",
                "Unknown"
            )

            context_parts.append(

                f"""
                Product Manual Content:

                {doc.page_content}

                Source: {filename}
                Page: {page_number}
                """

            )

            source_info = {

                "filename": filename,

                "page": page_number

            }

            if source_info not in sources:

                sources.append(source_info)


        context = "\n\n".join(context_parts)


        # =================================================
        # 15. GENERATE GROUNDED ANSWER
        # =================================================

        chain = grounded_prompt | llm

        response = chain.invoke({

            "context": context,

            "question": question

        })

        answer = response.content.strip()


        # =================================================
        # 16. RETURN ANSWER AND CITATIONS
        # =================================================

        return {

            "question": question,

            "answer": answer,

            "sources": sources,

            "retrieved_chunks": len(retrieved_docs)

        }


    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =====================================================
# 17. ROOT ENDPOINT
# =====================================================

@app.get("/")

def home():

    return {

        "message": "Grounded RAG Customer Support API is running!",

        "endpoints": [

            "/upload",

            "/grounded-ask"

        ]

    }
