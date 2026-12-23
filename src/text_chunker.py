import itertools
import logging
import re
import threading
from typing import Any

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
SENTENCE_BOUNDARY_PATTERN = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])"
)
ABBREVIATION_PATTERN = re.compile(
    r"(?:\b(?:e\.g|i\.e|et\s+al|fig|eq|sec|ref|dr|prof|vs|approx|vol|pp)\.)$",
    re.IGNORECASE,
)


class TextChunker:
    """Create overlapping, sentence-aware chunks with section context."""

    def __init__(
        self,
        target_chunk_size: int = 768,
        min_chunk_size: int = 256,
        max_chunk_size: int = 1024,
        overlap_size: int = 128,
    ):
        sizes = {
            "target_chunk_size": target_chunk_size,
            "min_chunk_size": min_chunk_size,
            "max_chunk_size": max_chunk_size,
            "overlap_size": overlap_size,
        }
        for name, value in sizes.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
        if min_chunk_size < 1:
            raise ValueError("min_chunk_size must be greater than zero")
        if not min_chunk_size <= target_chunk_size <= max_chunk_size:
            raise ValueError(
                "chunk sizes must satisfy min_chunk_size <= "
                "target_chunk_size <= max_chunk_size"
            )
        if not 0 <= overlap_size < target_chunk_size:
            raise ValueError(
                "overlap_size must be non-negative and smaller than target_chunk_size"
            )

        self.target_chunk_size = target_chunk_size
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.overlap_size = overlap_size
        self._punkt_warning_logged = False
        self._warning_lock = threading.Lock()

    def chunk_paper(
        self,
        text: str,
        sections: list[dict[str, Any]],
        preserve_sections: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Chunk paper text by section, retaining section labels in each chunk.

        Section dictionaries use the `title`, `start`, and `end` character
        offsets returned by PDFExtractor._identify_sections.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not isinstance(sections, list):
            raise TypeError("sections must be a list")
        if not isinstance(preserve_sections, bool):
            raise TypeError("preserve_sections must be a boolean")
        if not text.strip():
            return []

        chunk_groups: list[tuple[str | None, str]] = []
        valid_sections = (
            self._normalize_sections(sections, len(text)) if preserve_sections else []
        )
        if preserve_sections and valid_sections:
            first_start = valid_sections[0]["start"]
            if text[:first_start].strip():
                chunk_groups.append(("Preamble", text[:first_start]))

            for index, section in enumerate(valid_sections):
                section_end = (
                    valid_sections[index + 1]["start"]
                    if index + 1 < len(valid_sections)
                    else len(text)
                )
                body = text[section["end"] : section_end].strip()
                if body:
                    chunk_groups.append((section["title"], body))
        else:
            chunk_groups.append((None, text.strip()))

        chunks: list[dict[str, Any]] = []
        for section_name, section_text in chunk_groups:
            section_chunks = self._chunk_text(section_text, section_name)
            for chunk in section_chunks:
                chunk["chunk_index"] = len(chunks)
                chunks.append(chunk)
        return chunks

    def _chunk_text(
        self,
        text: str,
        section_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Chunk text into sentence-aligned sliding windows with overlap."""
        sentences = self._sentence_tokenize(text)
        if not sentences:
            return []

        context_prefix = f"[Section: {section_name}]\n" if section_name else ""
        context_tokens = self._count_tokens(context_prefix) if context_prefix else 0
        max_content_size = self.max_chunk_size - context_tokens
        if max_content_size < 1:
            raise ValueError("section_name is too long for max_chunk_size")
        target_content_size = max(1, self.target_chunk_size - context_tokens)
        min_content_size = max(1, self.min_chunk_size - context_tokens)
        min_content_size = min(min_content_size, target_content_size)
        overlap_content_size = min(
            self.overlap_size,
            max(0, target_content_size - 1),
        )

        units: list[tuple[str, int]] = []
        for sentence in sentences:
            token_count = self._count_tokens(sentence)
            if token_count > max_content_size:
                units.extend(self._split_long_sentence(sentence, max_content_size))
            else:
                units.append((sentence, token_count))

        suffix_token_counts = [0] * (len(units) + 1)
        for index in range(len(units) - 1, -1, -1):
            suffix_token_counts[index] = (
                units[index][1] + suffix_token_counts[index + 1]
            )

        chunks: list[dict[str, Any]] = []
        start = 0
        while start < len(units):
            end = start
            token_count = 0
            while end < len(units):
                candidate_size = token_count + units[end][1]
                if candidate_size > max_content_size:
                    break
                if (
                    end > start
                    and candidate_size > target_content_size
                    and token_count >= min_content_size
                ):
                    break
                token_count = candidate_size
                end += 1

            if end == start:
                sentence, sentence_tokens = units[start]
                token_count = sentence_tokens
                end += 1

            remaining_tokens = suffix_token_counts[end]
            if (
                remaining_tokens
                and remaining_tokens < min_content_size
                and token_count + remaining_tokens <= max_content_size
            ):
                end = len(units)
                token_count += remaining_tokens

            sentence_group = units[start:end]
            body = " ".join(sentence for sentence, _ in sentence_group).strip()
            chunk_text = f"{context_prefix}{body}"
            chunk_token_count = self._count_tokens(chunk_text)
            if chunk_token_count > self.max_chunk_size:
                raise ValueError("chunk exceeded max_chunk_size after tokenization")
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "chunk_text": chunk_text,
                    "token_count": chunk_token_count,
                    "sentence_count": len(sentence_group),
                    "section_name": section_name,
                }
            )
            if end == len(units):
                break

            next_start = end
            overlap_tokens = 0
            while next_start > start:
                candidate_tokens = units[next_start - 1][1]
                if overlap_tokens + candidate_tokens > overlap_content_size:
                    break
                overlap_tokens += candidate_tokens
                next_start -= 1
            start = next_start if next_start > start else end

        return chunks

    def _get_overlap_sentences(
        self,
        sentences: list[str],
        target_tokens: int,
    ) -> list[str]:
        """Select whole sentences from the end without exceeding the overlap."""
        if not isinstance(target_tokens, int) or isinstance(target_tokens, bool):
            raise TypeError("target_tokens must be an integer")
        if target_tokens < 0:
            raise ValueError("target_tokens must be non-negative")

        overlap = []
        token_count = 0
        for sentence in reversed(sentences):
            sentence_tokens = self._count_tokens(sentence)
            if token_count + sentence_tokens > target_tokens:
                break
            overlap.append(sentence)
            token_count += sentence_tokens
        return list(reversed(overlap))

    def _normalize_sections(
        self,
        sections: list[dict[str, Any]],
        text_length: int,
    ) -> list[dict[str, Any]]:
        """Validate section offsets and discard unusable or duplicate entries."""
        normalized: list[dict[str, Any]] = []
        for section in sections:
            if not isinstance(section, dict):
                raise TypeError("each section must be a dictionary")
            title = section.get("title")
            start = section.get("start")
            end = section.get("end")
            if not isinstance(title, str) or not title.strip():
                raise ValueError("each section must have a non-empty title")
            if (
                not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(end, int)
                or isinstance(end, bool)
            ):
                raise TypeError("section start and end offsets must be integers")
            if not 0 <= start <= end <= text_length:
                raise ValueError("section offsets must be within the text")
            normalized.append(
                {"title": title.strip(), "start": start, "end": end}
            )

        normalized.sort(key=lambda section: (section["start"], section["end"]))
        for previous, current in itertools.pairwise(normalized):
            if current["start"] < previous["end"]:
                raise ValueError("section offsets must not overlap")
            if current["start"] == previous["start"]:
                raise ValueError("section start offsets must be unique")
        return normalized

    def _sentence_tokenize(self, text: str) -> list[str]:
        """Use NLTK Punkt when installed locally, with a no-download fallback."""
        try:
            from nltk.tokenize import sent_tokenize  # type: ignore[import-untyped]

            sentences: list[str] = sent_tokenize(text)
        except (ImportError, LookupError) as exc:
            with self._warning_lock:
                if not self._punkt_warning_logged:
                    logger.warning(
                        "NLTK Punkt data unavailable; using punctuation-based "
                        "sentence splitting."
                    )
                    logger.debug("NLTK sentence tokenizer data lookup failed: %s", exc)
                    self._punkt_warning_logged = True
            sentences = self._fallback_sentence_tokenize(text)
        return [sentence.strip() for sentence in sentences if sentence.strip()]

    @staticmethod
    def _fallback_sentence_tokenize(text: str) -> list[str]:
        """Split paragraphs at likely sentence boundaries without external data."""
        sentences = []
        for paragraph in re.split(r"\n\s*\n", text.strip()):
            start = 0
            for boundary in SENTENCE_BOUNDARY_PATTERN.finditer(paragraph):
                if ABBREVIATION_PATTERN.search(
                    paragraph[max(0, boundary.start() - 24) : boundary.start()]
                ):
                    continue
                sentence = paragraph[start : boundary.start()].strip()
                if sentence:
                    sentences.append(sentence)
                start = boundary.end()
            final_sentence = paragraph[start:].strip()
            if final_sentence:
                sentences.append(final_sentence)
        return sentences

    @staticmethod
    def _count_tokens(text: str) -> int:
        """Count word tokens, falling back to a local regex if NLTK is absent."""
        try:
            from nltk.tokenize import word_tokenize

            return len(word_tokenize(text, preserve_line=True))
        except (ImportError, LookupError):
            return len(TOKEN_PATTERN.findall(text))

    def _split_long_sentence(
        self,
        sentence: str,
        max_tokens: int | None = None,
    ) -> list[tuple[str, int]]:
        """Split a sentence exceeding the hard limit at token boundaries."""
        spans = self._token_spans(sentence)
        if not spans:
            return [(sentence, self._count_tokens(sentence))]

        limit = max_tokens or self.max_chunk_size
        piece_count = (len(spans) + limit - 1) // limit
        tokens_per_piece = (len(spans) + piece_count - 1) // piece_count
        fragments = []
        for start in range(0, len(spans), tokens_per_piece):
            token_start = spans[start][0]
            token_end = min(start + tokens_per_piece, len(spans))
            fragment = sentence[token_start : spans[token_end - 1][1]].strip()
            fragments.append((fragment, self._count_tokens(fragment)))
        return fragments

    @staticmethod
    def _token_spans(text: str) -> list[tuple[int, int]]:
        """Return word-token spans from NLTK or the local regex fallback."""
        try:
            from nltk.tokenize import TreebankWordTokenizer

            return list(TreebankWordTokenizer().span_tokenize(text))
        except ImportError:
            return [match.span() for match in TOKEN_PATTERN.finditer(text)]