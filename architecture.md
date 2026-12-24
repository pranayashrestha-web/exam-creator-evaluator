# AI Exam Creator & Answer Evaluator — Architecture

## Purpose and current scope

The application generates chapter-grounded exams from one uploaded PDF or TXT file. An instructor configures the focus topic, difficulty, question types, question count, and retrieval size. The app extracts and indexes the chapter, retrieves relevant passages, asks Google Gemini to generate structured questions, validates the response, and displays a student-facing exam preview and a separate instructor answer key.

The README also describes student answer evaluation as a project goal. The current application does not accept or grade student submissions; `src/evaluation/` contains no evaluator implementation. The generated schemas are designed to carry answers and marking criteria that could support a future evaluator.

## Architecture diagram

```text
                         Browser
                            |
                            v
                 Streamlit application
                       app.py
              / widgets, session state \
             v                           v
   src/ui/exam_ui.py                 Result rendering
   pipeline orchestration       Student Preview | Answer Key
             |
             | uploaded bytes + exam settings
             v
     src/document/loader.py
       PDF text / TXT decode
             |
             | LangChain Documents:
             | page_content + source/page metadata
             v
    src/document/chunker.py
      overlapping text chunks
             |
             v
 src/retrieval/vector_store.py <--- src/embeddings/embedder.py
    LangChain FAISS store             BGE embeddings
             |
             | focus-topic similarity search (top_k)
             v
 src/generation/question_generator.py
    prompt + retrieved context + exam rules
             |
             v
 src/generation/gemini_client.py ---> Google Gemini API
             |                         structured response
             v
       Pydantic schemas
 (shape, types, and exam integrity validation)
             |
             v
       ExamResult in Streamlit session state
```

## Main components

| Component | Responsibility |
| --- | --- |
| `app.py` | Defines the Streamlit page, configuration widgets, upload control, generation button, error display, session-state handling, and result tabs. |
| `config/settings.py` | Loads `.env` values and resolves Gemini API key/model and embedding model settings. |
| `src/ui/exam_ui.py` | Orchestrates document loading, chunking, vector-store construction, request creation, and generation. It also formats and renders exam content. |
| `src/document/loader.py` | Extracts text from PDFs page by page or decodes TXT bytes; attaches source and page metadata. |
| `src/document/chunker.py` | Splits LangChain documents into overlapping text chunks while preserving metadata. |
| `src/embeddings/embedder.py` | Configures and caches the local Hugging Face BGE embedding model; validates embedding inputs and vectors. |
| `src/retrieval/vector_store.py` | Builds and queries a LangChain FAISS vector store. It also exposes local save/load helpers, which the current UI pipeline does not call. |
| `src/generation/question_generator.py` | Retrieves context, builds the grounding and question-type prompt, calls Gemini, and verifies generated question rules and source references. |
| `src/generation/gemini_client.py` | Creates/caches the Gemini chat client and requests structured output using a Pydantic schema. |
| `src/generation/schemas.py` | Defines request, question, answer, citation, generated-payload, and final-result models and validation rules. |
| `src/evaluation/` | Reserved for future evaluation work; no answer-grading flow is currently implemented. |

## Request and data flow

1. **Configure and upload**
   - The instructor selects difficulty, allowed question types, question count, focus-topic query, and `top_k` in `app.py`.
   - The app accepts a single `.pdf` or `.txt` file and reads its bytes when generation is requested.
   - Basic UI checks reject a missing upload, no selected question types, a blank topic, or an empty file before starting the pipeline.

2. **Load the document**
   - `load_document()` chooses the loader from the filename extension.
   - `load_pdf()` uses `pypdf.PdfReader` to extract each page's text. Pages with no text are skipped. Each resulting LangChain `Document` includes the filename, 1-based page number, and file type in metadata.
   - `load_txt()` decodes UTF-8 (accepting a UTF-8 byte-order mark) and records the filename and file type. TXT documents have no page number.

3. **Split into chunks**
   - `split_documents()` uses LangChain's `RecursiveCharacterTextSplitter`.
   - Defaults are 800 characters per chunk and 150 characters of overlap. It tries paragraph, line, sentence, word, and character boundaries in that order.
   - Source metadata is copied to each chunk so a later result can identify where retrieved text came from.

4. **Build the vector store**
   - `build_vector_store()` embeds the chunks and creates a LangChain FAISS store.
   - The configured default embedding model is `BAAI/bge-base-en-v1.5`. The wrapper normalizes document and query embeddings and applies the BGE retrieval instruction to queries.
   - In the active UI flow this index is built in memory for each generation request. Save/load helpers exist in `src/retrieval/vector_store.py`, but are not used by `run_exam_generation_pipeline()`.

5. **Retrieve context**
   - `generate_exam()` searches the FAISS store with the instructor's focus-topic query and requests `top_k` matching chunks.
   - Each retrieved chunk is assigned an ID such as `C1`. Its filename and page are taken from document metadata.
   - If retrieval returns no chunks, generation ends with an insufficient-context `ExamResult` and a user-facing message.

6. **Generate structured questions**
   - The prompt includes the requested count, difficulty, allowed question types, topic query, type-specific constraints, grounding rules, and retrieved text.
   - Difficulty is expressed as prompt guidance: Easy emphasizes direct recall, Medium conceptual relationships, and Hard application/reasoning based on the supplied context.
   - Gemini receives only the retrieved context assembled for this request, not the entire original PDF as a single prompt.
   - `invoke_structured()` requests output in the `GeneratedExamPayload` shape. The schemas define fields for MCQ options, True/False answers, short-answer model answers and marking points, explanations, and source references.

7. **Validate and ground the response**
   - Pydantic validates field types, required content, question-type-specific fields, positive marks, and that short-answer marking-point marks sum to the question's marks.
   - The generator additionally checks that question IDs are unique, question types and difficulty match the request, and questions are not exact duplicates after text normalization.
   - Citations are checked against retrieved chunk IDs. The app replaces cited filename/page details with authoritative metadata from the retrieved documents rather than trusting Gemini to invent them.
   - If Gemini reports insufficient context, the app can return fewer than requested questions with a message. Otherwise, it requires the requested question count.

8. **Store and display the result**
   - On successful pipeline completion, `app.py` stores the `ExamResult`, filename, and a configuration signature in `st.session_state`.
   - The Student Exam Preview displays question text, options or response guidance, marks, and sources; it omits answers and explanations.
   - The Instructor Answer Key displays correct answers, explanations, and short-answer marking points.
   - These are separate tabs, not separate authenticated roles. Anyone who can use the app can switch to the answer-key tab.

## Runtime configuration

`config/settings.py` loads the project's `.env` file with `python-dotenv`, without overriding variables already present in the process environment.

| Variable | Purpose | Fallback |
| --- | --- | --- |
| `GEMINI_API_KEY` | Gemini API credential; `GOOGLE_API_KEY` is also accepted as a compatibility fallback. | No key; generation fails with a configuration error. |
| `GEMINI_MODEL` | Gemini model name. | `gemini-3.5-flash` |
| `EMBEDDING_MODEL` | Hugging Face embedding model ID. | `BAAI/bge-base-en-v1.5` |

The repository's `.env.example` is a template; the actual `.env` should remain local and contain the user's own configuration.

## Error handling

- **Unsupported file extension, unreadable/empty TXT, or no extractable PDF text:** the loader raises a `ValueError`. Scanned PDFs are not OCR-processed.
- **Invalid chunking parameters or invalid/empty documents:** chunking and vector-store validation raise errors rather than continuing with unusable data.
- **Embedding model load failure or invalid vectors:** the embedder reports an error; it checks vector dimensions and that values are finite numbers.
- **Missing Gemini key:** configuration fails with instructions to configure the key.
- **Gemini API/network/quota failure:** the client wraps request errors; the UI maps recognized API, network, and quota errors to user-friendly messages.
- **Malformed structured output or unverifiable citations:** validation fails, and the UI reports an invalid-output or source-verification error rather than displaying the invalid result.
- **Insufficient retrieval/context:** an empty retrieval or Gemini's insufficient-context response is represented as an insufficient-context result; the UI can show a warning and fewer questions.
- **Previous result after settings change:** the app retains the previous successful result in session state and displays a notice when its stored signature differs from the current settings. It replaces that result only after a later generation succeeds.

## Current boundaries and limitations

- There is no student submission UI, automatic grading, partial-credit calculation for submitted answers, or evaluation report yet.
- PDF support extracts embedded text only; there is no OCR for image-only pages.
- Retrieval quality depends on the embedding model, chunk boundaries, focus query, and `top_k`. The app does not have a separate relevance threshold or reranker.
- Difficulty and grounding rules are instructions to Gemini, not independent guarantees of educational quality or factual correctness. Schema validation checks structure and consistency, not truth.
- Source-reference verification confirms that citations point to retrieved chunks; it does not prove that every generated claim is fully supported by the cited passage.
- The answer-key tab is not access-controlled.
- The current configuration signature includes filename and file size, not a hash of uploaded file contents. A different file with the same name and size may not be recognized as a changed upload by that comparison.
