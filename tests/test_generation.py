import os
from unittest.mock import patch

from langchain_core.documents import Document
from pydantic import ValidationError

from config.settings import get_gemini_api_key
from src.generation.gemini_client import (
    clear_gemini_client_cache,
    get_gemini_client,
    invoke_structured,
)
from src.generation.question_generator import generate_exam
from src.generation.schemas import (
    Difficulty,
    ExamGenerationRequest,
    GeneratedExamPayload,
    MCQOption,
    MarkingPoint,
    Question,
    QuestionType,
    SourceReference,
)


class FakeStructuredRunnable:
    """Minimal runnable mimicking client.with_structured_output(schema)."""

    def __init__(self, response, captured_prompts: list[str], error: Exception | None = None):
        self.response = response
        self.captured_prompts = captured_prompts
        self.error = error

    def invoke(self, prompt: str):
        self.captured_prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.response


class FakeGeminiClient:
    """Fake Gemini client for offline unit testing without API calls."""

    def __init__(self, response, model: str = "gemini-3.5-flash", error: Exception | None = None):
        self.model = model
        self.response = response
        self.error = error
        self.captured_prompts: list[str] = []
        self.last_schema = None

    def with_structured_output(self, schema):
        self.last_schema = schema
        return FakeStructuredRunnable(self.response, self.captured_prompts, error=self.error)


def _assert_raises(expected_exc, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except expected_exc:
        return
    raise AssertionError(
        f"Expected {expected_exc.__name__} for args={args}, kwargs={kwargs}, "
        f"but no error was raised."
    )


def _valid_mcq_kwargs() -> dict:
    return {
        "question_id": "Q1",
        "question_type": QuestionType.MCQ,
        "difficulty": Difficulty.EASY,
        "question_text": "Which organelle produces most of the cell's ATP?",
        "marks": 1,
        "correct_answer": "A",
        "explanation": "Mitochondria generate ATP used as chemical energy.",
        "options": [
            MCQOption(label="A", text="Mitochondria"),
            MCQOption(label="B", text="Ribosome"),
            MCQOption(label="C", text="Golgi apparatus"),
            MCQOption(label="D", text="Lysosome"),
        ],
        "source_references": [
            SourceReference(source="biology.pdf", page=3, chunk_id="C1")
        ],
    }


def _sample_docs() -> list[Document]:
    return [
        Document(
            page_content="Mitochondria generate most of the cell's supply of ATP chemical energy.",
            metadata={"source": "biology.pdf", "page": 3, "file_type": "pdf"},
        ),
        Document(
            page_content="Photosynthesis uses sunlight, water, and carbon dioxide to produce glucose.",
            metadata={"source": "notes.txt", "page": None, "file_type": "txt"},
        ),
    ]


def test_valid_mcq_schema():
    q = Question(**_valid_mcq_kwargs())
    assert q.question_type == QuestionType.MCQ
    assert len(q.options) == 4
    assert q.correct_answer == "A"
    assert q.source_references[0].source == "biology.pdf"
    assert q.source_references[0].page == 3
    print("Valid MCQ schema test passed!")


def test_mcq_option_count_validation():
    fewer = _valid_mcq_kwargs()
    fewer["options"] = fewer["options"][:3]
    _assert_raises(ValidationError, Question, **fewer)

    more = _valid_mcq_kwargs()
    more["options"] = more["options"] + [MCQOption(label="D", text="Extra option")]
    _assert_raises(ValidationError, Question, **more)

    bad_answer = _valid_mcq_kwargs()
    bad_answer["correct_answer"] = "E"
    _assert_raises(ValidationError, Question, **bad_answer)

    dup_option_text = _valid_mcq_kwargs()
    dup_option_text["options"][1] = MCQOption(label="B", text="mitochondria")
    _assert_raises(ValidationError, Question, **dup_option_text)

    print("MCQ option validation test passed!")


def test_true_false_validation():
    valid_tf = Question(
        question_id="Q2",
        question_type=QuestionType.TRUE_FALSE,
        difficulty=Difficulty.EASY,
        question_text="Photosynthesis requires sunlight to produce glucose.",
        marks=1,
        correct_answer="true",
        explanation="The chapter states photosynthesis uses sunlight, water, and CO2.",
        source_references=[SourceReference(source="notes.txt", page=None, chunk_id="C2")],
    )
    assert valid_tf.correct_answer == "True"
    assert valid_tf.source_references[0].page is None

    _assert_raises(
        ValidationError,
        Question,
        question_id="Q2",
        question_type=QuestionType.TRUE_FALSE,
        difficulty=Difficulty.EASY,
        question_text="Statement?",
        marks=1,
        correct_answer="Maybe",
        explanation="Invalid truth value.",
        source_references=[SourceReference(source="notes.txt", page=None, chunk_id="C2")],
    )
    print("True/False validation test passed!")


def test_short_answer_marking_points_validation():
    valid_sa = Question(
        question_id="Q3",
        question_type=QuestionType.SHORT_ANSWER,
        difficulty=Difficulty.MEDIUM,
        question_text="State the inputs and product of photosynthesis.",
        marks=2,
        correct_answer="Photosynthesis uses sunlight, water, and CO2 to produce glucose.",
        expected_answer="It uses sunlight, water, and carbon dioxide to create glucose.",
        explanation="Directly stated in the notes.",
        marking_points=[
            MarkingPoint(point="Mentions sunlight, water, and carbon dioxide", marks=1),
            MarkingPoint(point="Mentions glucose as the product", marks=1),
        ],
        source_references=[SourceReference(source="notes.txt", page=None, chunk_id="C2")],
    )
    assert len(valid_sa.marking_points) == 2

    # Missing marking points
    _assert_raises(
        ValidationError,
        Question,
        question_id="Q3",
        question_type=QuestionType.SHORT_ANSWER,
        difficulty=Difficulty.MEDIUM,
        question_text="Define ATP.",
        marks=2,
        correct_answer="Chemical energy molecule.",
        expected_answer="Chemical energy molecule.",
        explanation="From biology chapter.",
        marking_points=None,
        source_references=[SourceReference(source="biology.pdf", page=3, chunk_id="C1")],
    )

    # Marking points sum mismatch
    _assert_raises(
        ValidationError,
        Question,
        question_id="Q3",
        question_type=QuestionType.SHORT_ANSWER,
        difficulty=Difficulty.MEDIUM,
        question_text="Define ATP.",
        marks=2,
        correct_answer="Chemical energy molecule.",
        expected_answer="Chemical energy molecule.",
        explanation="From biology chapter.",
        marking_points=[MarkingPoint(point="Energy molecule", marks=1)],
        source_references=[SourceReference(source="biology.pdf", page=3, chunk_id="C1")],
    )
    print("Short Answer marking points validation test passed!")


def test_invalid_difficulty_and_question_type():
    _assert_raises(
        ValidationError,
        ExamGenerationRequest,
        topic_query="ATP",
        difficulty="Extreme",
        question_types=[QuestionType.MCQ],
        num_questions=2,
    )
    _assert_raises(
        ValidationError,
        ExamGenerationRequest,
        topic_query="ATP",
        difficulty=Difficulty.HARD,
        question_types=["Long Answer"],
        num_questions=2,
    )
    _assert_raises(
        ValidationError,
        ExamGenerationRequest,
        topic_query="ATP",
        difficulty=Difficulty.EASY,
        question_types=[],
        num_questions=2,
    )
    print("Invalid difficulty and question type test passed!")


def test_missing_api_key_handling():
    clear_gemini_client_cache()
    with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
        _assert_raises(ValueError, get_gemini_api_key)
        _assert_raises(ValueError, get_gemini_client)

    with patch.dict(
        os.environ,
        {"GEMINI_API_KEY": "your_gemini_api_key_here", "GOOGLE_API_KEY": ""},
        clear=False,
    ):
        _assert_raises(ValueError, get_gemini_api_key)

    # Verify API errors redact secrets.
    fake_secret = "SECRET_TEST_KEY_12345"
    failing_client = FakeGeminiClient(
        response=None,
        error=RuntimeError(f"Request failed with key {fake_secret}"),
    )
    with patch.dict(os.environ, {"GEMINI_API_KEY": fake_secret}, clear=False):
        try:
            invoke_structured("Hello", GeneratedExamPayload, client=failing_client)
        except RuntimeError as exc:
            assert fake_secret not in str(exc)
            assert "[REDACTED]" in str(exc)
        else:
            raise AssertionError("Expected RuntimeError for failing Gemini client.")

    print("Missing API key and secret redaction test passed!")


def test_generate_exam_mocked_and_metadata_preservation():
    docs = _sample_docs()
    request = ExamGenerationRequest(
        topic_query="cell energy and photosynthesis",
        difficulty=Difficulty.EASY,
        question_types=[QuestionType.MCQ, QuestionType.TRUE_FALSE, QuestionType.SHORT_ANSWER],
        num_questions=3,
        top_k=2,
    )

    # Intentionally pass a wrong filename/page on C1 and a fabricated page on TXT C2
    # to confirm our grounding step restores authoritative FAISS metadata.
    payload = GeneratedExamPayload(
        questions=[
            Question(
                **{
                    **_valid_mcq_kwargs(),
                    "source_references": [
                        SourceReference(source="wrong.pdf", page=99, chunk_id="C1")
                    ],
                }
            ),
            Question(
                question_id="Q2",
                question_type=QuestionType.TRUE_FALSE,
                difficulty=Difficulty.EASY,
                question_text="Photosynthesis produces glucose using sunlight.",
                marks=1,
                correct_answer="True",
                explanation="Stated directly in the notes.",
                source_references=[
                    SourceReference(source="notes.txt", page=5, chunk_id="C2")
                ],
            ),
            Question(
                question_id="Q3",
                question_type=QuestionType.SHORT_ANSWER,
                difficulty=Difficulty.EASY,
                question_text="What molecule is produced by mitochondria?",
                marks=2,
                correct_answer="ATP.",
                expected_answer="Mitochondria produce ATP, used as chemical energy.",
                explanation="Found in biology.pdf page 3.",
                marking_points=[
                    MarkingPoint(point="Identifies ATP", marks=1),
                    MarkingPoint(point="Notes chemical energy role", marks=1),
                ],
                source_references=[
                    SourceReference(source="biology.pdf", page=3, chunk_id="C1")
                ],
            ),
        ],
        insufficient_context=False,
    )

    fake_client = FakeGeminiClient(response=payload)

    with patch(
        "src.generation.question_generator.retrieve_relevant_chunks",
        return_value=docs,
    ) as mock_retrieve:
        result = generate_exam(vector_store=object(), request=request, client=fake_client)

    mock_retrieve.assert_called_once()
    assert fake_client.last_schema is GeneratedExamPayload
    assert len(result.questions) == 3
    assert result.total_marks == 4.0
    assert result.insufficient_context is False

    # Verify authoritative PDF metadata restored and TXT page never invented.
    assert result.questions[0].source_references[0].source == "biology.pdf"
    assert result.questions[0].source_references[0].page == 3
    assert result.questions[1].source_references[0].source == "notes.txt"
    assert result.questions[1].source_references[0].page is None

    # Verify prompt included chunk IDs and explicitly noted missing TXT page.
    prompt_sent = fake_client.captured_prompts[0]
    assert "[C1] Source: biology.pdf | Page 3" in prompt_sent
    assert "[C2] Source: notes.txt | Page: Not available" in prompt_sent

    print("Mocked exam generation and metadata preservation test passed!")


def test_insufficient_context_handling():
    request = ExamGenerationRequest(
        topic_query="quantum mechanics",
        difficulty=Difficulty.HARD,
        question_types=[QuestionType.MCQ],
        num_questions=5,
        top_k=3,
    )

    # Case 1: Empty retrieval returns insufficient_context without calling Gemini.
    fake_client = FakeGeminiClient(response=None)
    with patch("src.generation.question_generator.retrieve_relevant_chunks", return_value=[]):
        empty_result = generate_exam(vector_store=object(), request=request, client=fake_client)

    assert empty_result.insufficient_context is True
    assert empty_result.questions == []
    assert empty_result.total_marks == 0.0
    assert len(fake_client.captured_prompts) == 0

    # Case 2: Gemini reports insufficient context with fewer grounded questions.
    partial_payload = GeneratedExamPayload(
        questions=[
            Question(
                **{
                    **_valid_mcq_kwargs(),
                    "difficulty": Difficulty.HARD,
                }
            )
        ],
        insufficient_context=True,
        context_message="Only 1 grounded question could be supported by the retrieved chunk.",
    )
    partial_client = FakeGeminiClient(response=partial_payload)
    with patch(
        "src.generation.question_generator.retrieve_relevant_chunks",
        return_value=_sample_docs()[:1],
    ):
        partial_result = generate_exam(
            vector_store=object(), request=request, client=partial_client
        )

    assert partial_result.insufficient_context is True
    assert len(partial_result.questions) == 1
    assert "Only 1 grounded question" in partial_result.message

    # Case 3: Gemini returns fewer questions WITHOUT flagging insufficient_context -> error.
    bad_count_payload = GeneratedExamPayload(
        questions=[Question(**{**_valid_mcq_kwargs(), "difficulty": Difficulty.HARD})],
        insufficient_context=False,
    )
    bad_count_client = FakeGeminiClient(response=bad_count_payload)
    with patch(
        "src.generation.question_generator.retrieve_relevant_chunks",
        return_value=_sample_docs()[:1],
    ):
        _assert_raises(
            ValueError,
            generate_exam,
            vector_store=object(),
            request=request,
            client=bad_count_client,
        )

    print("Insufficient context handling test passed!")


def test_duplicate_question_detection():
    request = ExamGenerationRequest(
        topic_query="ATP",
        difficulty=Difficulty.EASY,
        question_types=[QuestionType.MCQ],
        num_questions=2,
        top_k=2,
    )
    q1 = Question(**_valid_mcq_kwargs())
    q2 = Question(
        **{
            **_valid_mcq_kwargs(),
            "question_id": "Q2",
            "question_text": "which organelle produces most of the cells atp",
        }
    )
    dup_payload = GeneratedExamPayload(questions=[q1, q2], insufficient_context=False)
    fake_client = FakeGeminiClient(response=dup_payload)

    with patch(
        "src.generation.question_generator.retrieve_relevant_chunks",
        return_value=_sample_docs()[:1],
    ):
        _assert_raises(
            ValueError,
            generate_exam,
            vector_store=object(),
            request=request,
            client=fake_client,
        )

    print("Duplicate question detection test passed!")


def test_optional_real_gemini_integration():
    """Runs only when RUN_REAL_GEMINI_TESTS=1 is explicitly set."""
    if os.getenv("RUN_REAL_GEMINI_TESTS") != "1":
        print("Optional real Gemini integration test skipped (set RUN_REAL_GEMINI_TESTS=1 to run).")
        return

    request = ExamGenerationRequest(
        topic_query="cell energy production",
        difficulty=Difficulty.EASY,
        question_types=[QuestionType.MCQ],
        num_questions=1,
        top_k=1,
    )
    with patch(
        "src.generation.question_generator.retrieve_relevant_chunks",
        return_value=_sample_docs()[:1],
    ):
        result = generate_exam(vector_store=object(), request=request)

    assert len(result.questions) == 1
    assert result.questions[0].source_references[0].source == "biology.pdf"
    assert result.questions[0].source_references[0].page == 3
    print("Optional real Gemini integration test passed!")


if __name__ == "__main__":
    test_valid_mcq_schema()
    test_mcq_option_count_validation()
    test_true_false_validation()
    test_short_answer_marking_points_validation()
    test_invalid_difficulty_and_question_type()
    test_missing_api_key_handling()
    test_generate_exam_mocked_and_metadata_preservation()
    test_insufficient_context_handling()
    test_duplicate_question_detection()
    test_optional_real_gemini_integration()
    print("All generation tests passed!")
