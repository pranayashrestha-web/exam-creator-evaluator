# AI Exam Creator & Answer Evaluator

## Purpose
A practical AI learning project that generates chapter-grounded exams from an uploaded PDF or TXT chapter, then evaluates student answers with marks, explanations, and personalized feedback.

## Main Features
- **Module 1 – AI Exam Creator:** Upload a single chapter (PDF or TXT), configure difficulty (`Easy`, `Medium`, `Hard`), question types (`MCQ`, `True/False`, `Short Answer`), and question count, and generate an exam with an answer key and explanations.
- **Module 2 – AI Answer Evaluator:** Accept student answers, automatically grade MCQ and True/False questions, semantically evaluate short answers with full or partial marks, explain deductions, show correct answers, and generate a final evaluation report.

## Technology Stack
- **Language & UI:** Python, Streamlit
- **Document Processing & Chunking:** PyPDF, LangChain (`langchain`, `langchain-community`, `langchain-text-splitters`)
- **Local Embeddings & Vector Store:** `BAAI/bge-base-en-v1.5` (`sentence-transformers`, `langchain-huggingface`), `faiss-cpu`
- **Cloud LLM & Validation:** Google Gemini API (`langchain-google-genai`), Pydantic
- **Configuration:** `python-dotenv`

## Setup Instructions
1. Navigate to the project directory:
   ```bash
   cd ai-exam-creator
   ```
2. Create and activate the virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies *(planned for the next step)*:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` and fill in your credentials locally *(planned for a later step)*:
   ```bash
   cp .env.example .env
   ```

## Current Development Status
**Stage:** Day 1 – Step 1: Project Initialization.

Only the folder structure, virtual environment, dependency list, and configuration templates are in place. No application functionality has been implemented yet, and dependencies have not been installed.
