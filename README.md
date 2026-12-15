# Grounded RAG with FastAPI

A document-grounded Retrieval-Augmented Generation (RAG) application built using **FastAPI, LangChain, ChromaDB, and Ollama**.

This project demonstrates how to build a chatbot that answers questions using information retrieved from uploaded PDF product manuals. It uses grounded prompting to reduce hallucinations and provides source citations so users can identify where the information came from.

## Features

- **PDF Upload:** Upload product manuals through a FastAPI endpoint.
- **Text Extraction:** Extract text from PDF documents using PyMuPDF.
- **Text Chunking:** Split extracted text into smaller chunks using RecursiveCharacterTextSplitter.
- **Embeddings:** Generate document embeddings using Ollama's `nomic-embed-text` model.
- **Vector Database:** Store and retrieve document chunks using ChromaDB.
- **Semantic Retrieval:** Retrieve the top 3 relevant chunks based on the user's question.
- **Grounded Prompting:** Instruct the LLM to answer only using the retrieved document context.
- **Source Citations:** Include the source filename and page number in answers.
- **Fallback Handling:** Return `Information not found in documents.` when the answer is unavailable in the uploaded documents.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| FastAPI | Backend API development |
| LangChain | RAG pipeline and document processing |
| ChromaDB | Vector database |
| Ollama | Local LLM and embedding models |
| Llama 3.2 | Answer generation |
| Nomic Embed Text | Text embeddings |
| PyMuPDF | PDF text extraction |
| Postman | API testing |

## Project Structure

```text
grounded-rag-fastapi/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── screenshots/
│   ├── pdf-upload.png
│   └── grounded-response.png
│
├── uploaded_manuals/
└── chroma_db/
```

The `uploaded_manuals` and `chroma_db` folders are created and populated when the application runs. Their contents are excluded from Git.

## How It Works

1. The user uploads a PDF product manual through the `/upload` endpoint.
2. The application extracts text from each PDF page.
3. Extracted text is split into smaller chunks.
4. Each chunk is converted into an embedding using `nomic-embed-text`.
5. The embeddings and document metadata are stored in ChromaDB.
6. The user submits a question through `/grounded-ask`.
7. ChromaDB retrieves the top 3 relevant document chunks.
8. The retrieved context is passed to the LLM using a grounded prompt.
9. The LLM generates an answer with source filename and page citations.
10. If the information is unavailable in the retrieved context, the application returns a fallback response.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Check application status |
| POST | `/upload` | Upload and process a PDF manual |
| POST | `/grounded-ask` | Ask questions using uploaded documents |

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/grounded-rag-fastapi.git
cd grounded-rag-fastapi
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install and start Ollama

Download Ollama from:

https://ollama.com/

Pull the required models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:latest
```

Make sure Ollama is running before starting the application.

### 5. Run the FastAPI application

```bash
uvicorn main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

## Testing with Postman

### 1. Upload a PDF

- Method: `POST`
- URL: `http://127.0.0.1:8000/upload`
- Body: `form-data`
- Key: `file`
- Type: `File`
- Select a PDF product manual and send the request.

### 2. Ask a question

- Method: `POST`
- URL: `http://127.0.0.1:8000/grounded-ask`
- Body: `raw`
- Format: `JSON`

Example request:

```json
{
    "question": "What is the warranty period?"
}
```

The response contains the generated answer, source information, and retrieved chunks.

## Example Test Scenarios

| Question | Expected Behaviour |
|---|---|
| What is the warranty period? | Answer based on the uploaded manual |
| How long is the battery warranty? | Retrieve the relevant warranty information |
| What is excluded from the warranty? | Provide the exclusions mentioned in the manual |
| Who is the company CEO? | Return the fallback if this information is unavailable |

## Postman Screenshots

Screenshots of the PDF upload and grounded question-answering API tests are available in the `screenshots/` folder.

## Key Learning Outcomes

- Building a RAG application using FastAPI.
- Processing and extracting text from PDF documents.
- Creating embeddings and storing them in a vector database.
- Performing semantic retrieval using ChromaDB.
- Implementing grounded prompting to reduce hallucinations.
- Providing source citations with filename and page metadata.
- Handling questions when the required information is unavailable.

## Future Improvements

- Add support for multiple document formats.
- Implement relevance-score thresholds before generating answers.
- Add document deletion and management endpoints.
- Improve citation validation and answer verification.
- Build a simple frontend for document upload and question answering.

---

**Note:** This is a learning project demonstrating document-grounded question answering. Prompt-based grounding alone does not guarantee that every generated answer is factual