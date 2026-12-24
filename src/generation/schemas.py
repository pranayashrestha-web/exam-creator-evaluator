"""Pydantic schemas for exam generation and future Day 2 answer evaluation."""

from enum import Enum
import math
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Difficulty(str, Enum):
    """Supported examination difficulty levels."""

    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"


class QuestionType(str, Enum):
    """Supported question types for v1."""

    MCQ = "MCQ"
    TRUE_FALSE = "True/False"
    SHORT_ANSWER = "Short Answer"


def _normalize_question_text(text: str) -> str:
    """Normalize text for duplicate question comparison."""
    lowered = text.lower().strip()
    without_punct = re.sub(r"[^a-z0-9\s]", "", lowered)
    return re.sub(r"\s+", " ", without_punct).strip()


def find_duplicate_questions(questions: list["Question"]) -> list[tuple[str, str]]:
    """Detect exact normalized duplicate question texts.

    Returns a list of (existing_question_id, duplicate_question_id) pairs.
    """
    seen: dict[str, str] = {}
    duplicates: list[tuple[str, str]] = []

    for question in questions:
        normalized = _normalize_question_text(question.question_text)
        if normalized in seen:
            duplicates.append((seen[normalized], question.question_id))
        else:
            seen[normalized] = question.question_id

    return duplicates


class SourceReference(BaseModel):
    """Citation pointing back to the uploaded chapter chunk."""

    source: str = Field(..., min_length=1, description="Original uploaded filename.")
    page: int | None = Field(
        default=None,
        ge=1,
        description="1-based page number for PDFs, or None when unavailable (e.g., TXT).",
    )
    chunk_id: str | None = Field(
        default=None,
        description="Retrieved chunk identifier such as 'C1'.",
    )

    @field_validator("source")
    @classmethod
    def validate_source_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("source filename cannot be empty.")
        return cleaned

    @field_validator("chunk_id")
    @classmethod
    def validate_chunk_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class MCQOption(BaseModel):
    """Single option for a multiple-choice question."""

    label: Literal["A", "B", "C", "D"]
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("MCQ option text cannot be empty.")
        return cleaned


class MarkingPoint(BaseModel):
    """Grading criterion used for partial-credit evaluation of short answers."""

    point: str = Field(..., min_length=1, description="Key concept or required idea.")
    marks: float = Field(..., gt=0, description="Marks awarded for this concept.")

    @field_validator("point")
    @classmethod
    def validate_point_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Marking point text cannot be empty.")
        return cleaned

    @field_validator("marks")
    @classmethod
    def validate_finite_marks(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Marking point marks must be a finite positive number.")
        return value


class Question(BaseModel):
    """Validated exam question reusable for Day 2 answer evaluation."""

    question_id: str = Field(..., min_length=1, description="Unique identifier, e.g., 'Q1'.")
    question_type: QuestionType
    difficulty: Difficulty
    question_text: str = Field(..., min_length=1)
    marks: float = Field(..., gt=0)
    correct_answer: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=1)
    source_references: list[SourceReference] = Field(..., min_length=1)

    # Type-specific fields
    options: list[MCQOption] | None = Field(
        default=None,
        description="Required for MCQ: exactly four options labeled A, B, C, and D.",
    )
    expected_answer: str | None = Field(
        default=None,
        description="Required for Short Answer: concise 1-2 line expected response.",
    )
    marking_points: list[MarkingPoint] | None = Field(
        default=None,
        description="Required for Short Answer: criteria for full and partial credit.",
    )

    @field_validator("question_id", "question_text", "correct_answer", "explanation")
    @classmethod
    def validate_non_blank_strings(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace only.")
        return cleaned

    @field_validator("marks")
    @classmethod
    def validate_finite_marks(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("marks must be a finite positive number.")
        return value

    @field_validator("expected_answer")
    @classmethod
    def validate_expected_answer(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("expected_answer cannot be blank when provided.")
        return cleaned

    @model_validator(mode="after")
    def validate_type_specific_fields(self) -> "Question":
        if self.question_type == QuestionType.MCQ:
            if not self.options or len(self.options) != 4:
                raise ValueError("MCQ questions must have exactly 4 options.")

            labels = [opt.label for opt in self.options]
            if set(labels) != {"A", "B", "C", "D"} or len(labels) != len(set(labels)):
                raise ValueError("MCQ options must have unique labels A, B, C, and D.")

            option_texts = [opt.text.lower().strip() for opt in self.options]
            if len(option_texts) != len(set(option_texts)):
                raise ValueError("MCQ options must have distinct text values.")

            normalized_answer = self.correct_answer.upper().strip()
            if normalized_answer not in {"A", "B", "C", "D"}:
                raise ValueError(
                    "MCQ correct_answer must be one of the option labels: A, B, C, or D."
                )
            self.correct_answer = normalized_answer

            if self.expected_answer is not None or self.marking_points is not None:
                raise ValueError("MCQ questions must not define expected_answer or marking_points.")

        elif self.question_type == QuestionType.TRUE_FALSE:
            normalized_answer = self.correct_answer.strip().lower()
            if normalized_answer not in {"true", "false"}:
                raise ValueError("True/False correct_answer must be 'True' or 'False'.")
            self.correct_answer = "True" if normalized_answer == "true" else "False"

            if self.options:
                raise ValueError("True/False questions must not include MCQ options.")
            if self.expected_answer is not None or self.marking_points is not None:
                raise ValueError(
                    "True/False questions must not define expected_answer or marking_points."
                )

        elif self.question_type == QuestionType.SHORT_ANSWER:
            if self.options:
                raise ValueError("Short Answer questions must not include MCQ options.")
            if not self.expected_answer:
                raise ValueError("Short Answer questions must include an expected_answer.")
            if not self.marking_points:
                raise ValueError("Short Answer questions must include at least one marking point.")

            points_total = sum(point.marks for point in self.marking_points)
            if not math.isclose(points_total, self.marks, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(
                    f"Short Answer marking_points total ({points_total}) must equal "
                    f"question marks ({self.marks})."
                )

        return self


class ExamGenerationRequest(BaseModel):
    """User configuration for generating a chapter-grounded exam."""

    topic_query: str = Field(
        ...,
        min_length=1,
        description="Query used to retrieve relevant chunks from FAISS.",
    )
    difficulty: Difficulty
    question_types: list[QuestionType] = Field(..., min_length=1)
    num_questions: int = Field(..., ge=1, le=30)
    top_k: int = Field(default=6, ge=1, le=20)

    @field_validator("topic_query")
    @classmethod
    def validate_topic_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("topic_query cannot be empty or whitespace only.")
        return cleaned

    @field_validator("question_types")
    @classmethod
    def validate_unique_question_types(
        cls, value: list[QuestionType]
    ) -> list[QuestionType]:
        deduped: list[QuestionType] = []
        for q_type in value:
            if q_type not in deduped:
                deduped.append(q_type)
        if not deduped:
            raise ValueError("At least one question type must be selected.")
        return deduped


class GeneratedExamPayload(BaseModel):
    """Structured output schema returned directly by Gemini."""

    questions: list[Question] = Field(default_factory=list)
    insufficient_context: bool = Field(
        default=False,
        description="True when supplied chapter chunks cannot support the requested exam.",
    )
    context_message: str | None = Field(
        default=None,
        description="Explanation when insufficient_context is True.",
    )


class ExamResult(BaseModel):
    """Final validated examination output ready for display and Day 2 evaluation."""

    request: ExamGenerationRequest
    questions: list[Question] = Field(default_factory=list)
    total_marks: float = Field(..., ge=0)
    insufficient_context: bool = False
    message: str | None = None
    retrieved_sources: list[SourceReference] = Field(default_factory=list)
    model_name: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_exam_integrity(self) -> "ExamResult":
        question_ids = [q.question_id for q in self.questions]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("Generated questions must have unique question_id values.")

        duplicates = find_duplicate_questions(self.questions)
        if duplicates:
            pairs = ", ".join(f"{a} & {b}" for a, b in duplicates)
            raise ValueError(f"Duplicate questions detected: {pairs}.")

        computed_total = sum(q.marks for q in self.questions)
        if not math.isclose(computed_total, self.total_marks, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"total_marks ({self.total_marks}) does not match sum of question marks "
                f"({computed_total})."
            )

        if self.insufficient_context:
            if len(self.questions) > self.request.num_questions:
                raise ValueError(
                    "Generated question count cannot exceed requested num_questions."
                )
            if not self.message or not self.message.strip():
                raise ValueError(
                    "A descriptive message is required when insufficient_context is True."
                )
        else:
            if len(self.questions) != self.request.num_questions:
                raise ValueError(
                    f"Expected {self.request.num_questions} questions, "
                    f"but received {len(self.questions)}."
                )

        return self
