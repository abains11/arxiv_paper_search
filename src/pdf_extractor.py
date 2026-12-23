import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

NOISE_PATTERNS = (
    re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-–—]\s*\d+\s*[-–—]\s*$"),
    re.compile(r"^\s*arxiv:\s*\d{4}\.\d{4,5}(?:v\d+)?\s*$", re.IGNORECASE),
)
MATH_PATTERN = re.compile(
    r"[∀-⋿⟀-⟯⦀-⧿]|\\(?:sum|prod|int|frac|sqrt|alpha|beta|gamma|theta|"
    r"lambda|mu|sigma|omega|infty|partial|nabla)(?=[^A-Za-z]|$)"
)
SECTION_PATTERN = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.)]?\s+)?"
    r"(?:abstract|introduction|background|related work|method(?:ology)?|"
    r"approach|experiments?|results?|discussion|conclusion|limitations?|"
    r"acknowledg(?:e)?ments?|references|bibliography|appendix(?:\s+[A-Z])?)"
    r"\s*:?\s*$",
    re.IGNORECASE,
)


@dataclass
class ExtractedPage:
    """Structured representation of extracted page content."""

    page_num: int
    text: str
    blocks: list[dict[str, Any]]
    has_columns: bool
    has_math: bool
    has_tables: bool
    confidence: float
    ocr_used: bool = False
    warnings: list[str] = field(default_factory=list)


class PDFExtractor:
    """Extract academic PDF text while preserving useful layout structure."""

    def extract_paper_text(self, pdf_path: str | Path) -> dict[str, Any]:
        """Extract text, page layout, sections, metadata, and confidence."""
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file does not exist: {path}")

        import fitz  # type: ignore[import-untyped]

        try:
            with fitz.open(path) as document:
                pages = [
                    self._extract_page(page, page_num)
                    for page_num, page in enumerate(document, start=1)
                ]
                metadata = dict(document.metadata or {})
        except Exception:
            logger.exception("Could not extract text from PDF %s", path)
            raise

        full_text = "\n\n".join(page.text for page in pages if page.text).strip()
        sections = self._identify_sections(full_text)
        warnings = [
            f"Page {page.page_num}: {warning}"
            for page in pages
            for warning in page.warnings
        ]
        if not full_text:
            warnings.append("No machine-readable text was extracted from the PDF.")

        return {
            "text": full_text,
            "pages": [asdict(page) for page in pages],
            "sections": sections,
            "page_count": len(pages),
            "confidence": self._calculate_confidence(pages),
            "metadata": metadata,
            "has_columns": any(page.has_columns for page in pages),
            "has_math": any(page.has_math for page in pages),
            "has_tables": any(page.has_tables for page in pages),
            "warnings": warnings,
        }

    def _extract_page(self, page: Any, page_num: int) -> ExtractedPage:
        """Extract a page, using OCR as a fallback for image-only pages."""
        page_width = float(page.rect.width)
        page_height = float(page.rect.height)
        page_dict = page.get_text("dict", sort=False)
        raw_blocks = page_dict.get("blocks", [])
        text_length = sum(
            len(self._extract_block_text(block))
            for block in raw_blocks
            if block.get("type", 0) == 0
        )
        ocr_used = False
        warnings: list[str] = []

        if text_length < 80 and callable(getattr(page, "get_textpage_ocr", None)):
            try:
                text_page = page.get_textpage_ocr(
                    language="eng",
                    dpi=200,
                    full=True,
                )
                ocr_dict = page.get_text("dict", textpage=text_page, sort=False)
                ocr_blocks = ocr_dict.get("blocks", [])
                ocr_length = sum(
                    len(self._extract_block_text(block))
                    for block in ocr_blocks
                    if block.get("type", 0) == 0
                )
                if ocr_length > text_length:
                    raw_blocks = ocr_blocks
                    ocr_used = True
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"OCR fallback unavailable: {exc}")
                logger.warning(
                    "OCR fallback failed on PDF page %d: %s", page_num, exc
                )

        blocks = []
        for block in raw_blocks:
            if block.get("type", 0) != 0:
                continue
            text = self._clean_extracted_text(self._extract_block_text(block))
            if not text or self._is_noise(text):
                continue

            bbox = tuple(float(value) for value in block.get("bbox", (0, 0, 0, 0)))
            near_page_edge = (
                bbox[1] < page_height * 0.035
                or bbox[3] > page_height * 0.965
            )
            if near_page_edge and len(text) <= 120:
                continue
            blocks.append(
                {
                    "bbox": bbox,
                    "text": text,
                    "type": self._classify_block(text),
                    "block_no": block.get("number", block.get("block_no")),
                }
            )

        table_blocks = self._extract_table_blocks(page)
        table_bboxes = [block["bbox"] for block in table_blocks]
        if table_bboxes:
            blocks = [
                block
                for block in blocks
                if not any(
                    self._overlap_ratio(block["bbox"], table_bbox) >= 0.5
                    for table_bbox in table_bboxes
                )
            ]
            blocks.extend(table_blocks)

        layout = {
            "items": blocks,
            "page_width": page_width,
            "page_height": page_height,
        }
        has_columns = self._detect_columns(layout)
        ordered_blocks = (
            self._extract_multicolumn(layout)
            if has_columns
            else self._extract_singlecolumn(layout)
        )
        text = self._combine_blocks(ordered_blocks)
        has_tables = bool(table_blocks) or self._detect_tables(ordered_blocks)
        has_math = bool(MATH_PATTERN.search(text))
        confidence = self._calculate_page_confidence(
            text,
            has_columns,
            page_num,
        )

        if not text:
            warnings.append("No text was extracted from this page.")
        if ocr_used:
            warnings.append("Text was recovered using OCR; verify symbols and equations.")

        return ExtractedPage(
            page_num=page_num,
            text=text,
            blocks=ordered_blocks,
            has_columns=has_columns,
            has_math=has_math,
            has_tables=has_tables,
            confidence=confidence,
            ocr_used=ocr_used,
            warnings=warnings,
        )

    def _detect_columns(self, blocks: dict[str, Any]) -> bool:
        """Detect multiple text columns from a substantial horizontal gutter."""
        return len(self._group_by_columns(blocks)) > 1

    def _extract_multicolumn(self, blocks: dict[str, Any]) -> list[dict[str, Any]]:
        """Read each column top-to-bottom and retain full-width blocks in place."""
        items = blocks["items"]
        width = blocks["page_width"]
        columns = self._group_by_columns(blocks)
        if len(columns) < 2:
            return self._extract_singlecolumn(blocks)

        spanning = [
            block
            for block in items
            if block["type"] == "table"
            or block["bbox"][2] - block["bbox"][0] >= width * 0.72
        ]
        spanning.sort(key=lambda block: (block["bbox"][1], block["bbox"][0]))
        if not spanning:
            return [block for column in columns for block in column]

        ordered: list[dict[str, Any]] = []
        band_top = 0.0

        def append_column_band(band_bottom: float) -> None:
            for column in columns:
                ordered.extend(
                    block
                    for block in column
                    if band_top <= block["bbox"][1] < band_bottom
                )

        for block in spanning:
            block_top, block_bottom = block["bbox"][1], block["bbox"][3]
            append_column_band(block_top)
            ordered.append(block)
            band_top = max(band_top, block_bottom)
        append_column_band(float(blocks["page_height"]))
        return ordered

    def _extract_singlecolumn(self, blocks: dict[str, Any]) -> list[dict[str, Any]]:
        """Return blocks in top-to-bottom, then left-to-right order."""
        return sorted(
            blocks["items"],
            key=lambda block: (block["bbox"][1], block["bbox"][0]),
        )

    def _extract_block_text(self, block: dict[str, Any]) -> str:
        """Join text spans from a PyMuPDF text block."""
        if isinstance(block.get("text"), str):
            return block["text"]

        lines = []
        for line in block.get("lines", []):
            line_text = "".join(
                span.get("text", "") for span in line.get("spans", [])
            ).strip()
            if line_text:
                lines.append(line_text)
        return "\n".join(lines)

    def _group_by_columns(
        self,
        blocks: dict[str, Any],
    ) -> list[list[dict[str, Any]]]:
        """Split body blocks at the largest plausible inter-column gutter."""
        width = float(blocks.get("page_width", 0))
        items = blocks.get("items", [])
        body = [
            block
            for block in items
            if block["bbox"][2] - block["bbox"][0] < width * 0.72
            and block["type"] != "table"
        ]
        starts = sorted({round(block["bbox"][0], 1) for block in body})
        if width <= 0 or len(starts) < 2:
            return [body] if body else []

        gaps = [
            (starts[index + 1] - starts[index], index)
            for index in range(len(starts) - 1)
        ]
        gap, split_index = max(gaps, default=(0.0, 0))
        if gap < max(24.0, width * 0.12):
            return [body] if body else []

        split_x = (starts[split_index] + starts[split_index + 1]) / 2
        left = [block for block in body if block["bbox"][0] < split_x]
        right = [block for block in body if block["bbox"][0] >= split_x]
        if len(left) < 2 or len(right) < 2:
            return [body] if body else []

        return [
            sorted(left, key=lambda block: (block["bbox"][1], block["bbox"][0])),
            sorted(right, key=lambda block: (block["bbox"][1], block["bbox"][0])),
        ]

    def _combine_blocks(self, blocks: list[dict[str, Any]]) -> str:
        """Combine ordered blocks and mark headings and captions explicitly."""
        paragraphs = []
        for block in blocks:
            text = self._clean_extracted_text(block["text"])
            if not text:
                continue
            block_type = block.get("type", "body")
            if block_type == "table":
                paragraphs.append(f"[Table]\n{text}")
                continue
            if block_type in {"heading", "caption", "equation"}:
                lines = [(block_type, line) for line in text.splitlines() if line.strip()]
            else:
                lines = [
                    (self._classify_block(line), line.strip())
                    for line in text.splitlines()
                    if line.strip()
                ]

            body_lines: list[str] = []

            def flush_body(lines_to_flush: list[str]) -> None:
                if lines_to_flush:
                    paragraphs.append(" ".join(lines_to_flush))
                    lines_to_flush.clear()

            for line_type, line in lines:
                if line_type == "heading":
                    flush_body(body_lines)
                    paragraphs.append(f"## {line}")
                elif line_type == "caption":
                    flush_body(body_lines)
                    paragraphs.append(f"[Caption] {line}")
                elif line_type == "equation":
                    flush_body(body_lines)
                    paragraphs.append(line)
                else:
                    body_lines.append(line)
            flush_body(body_lines)
        return "\n\n".join(paragraphs)

    def _is_noise(self, text: str) -> bool:
        """Identify page-number and standalone running-header noise."""
        normalized = " ".join(text.split())
        if not normalized:
            return True
        return any(pattern.fullmatch(normalized) for pattern in NOISE_PATTERNS)

    def _classify_block(self, text: str) -> str:
        """Classify likely headings, captions, equations, and body text."""
        normalized = " ".join(text.split())
        if re.match(r"^(?:figure|fig\.|table)\s*\d+\b", normalized, re.IGNORECASE):
            return "caption"
        if SECTION_PATTERN.fullmatch(normalized):
            return "heading"
        if (
            len(normalized) <= 100
            and not normalized.endswith((".", "?", "!"))
            and normalized.upper() == normalized
            and re.search(r"[A-Z]", normalized)
        ):
            return "heading"
        if len(normalized) < 180 and MATH_PATTERN.search(normalized):
            return "equation"
        return "body"

    def _detect_tables(self, blocks: list[dict[str, Any]]) -> bool:
        """Detect table extraction markers or likely tabular text."""
        return any(
            block.get("type") == "table"
            or bool(re.match(r"^table\s+\d+\b", block.get("text", ""), re.IGNORECASE))
            or "\t" in block.get("text", "")
            for block in blocks
        )

    def _identify_sections(self, text: str) -> list[dict[str, Any]]:
        """Return heading titles and character offsets in the combined text."""
        sections = []
        offset = 0
        for line in text.splitlines(keepends=True):
            candidate = line.strip()
            title = candidate[3:].strip() if candidate.startswith("## ") else candidate
            is_heading = candidate.startswith("## ") or bool(
                SECTION_PATTERN.fullmatch(title)
            )
            if (
                not is_heading
                and len(title) <= 100
                and title
                and not title.endswith((".", "?", "!"))
            ):
                is_heading = (
                    title.upper() == title
                    and bool(re.search(r"[A-Z]", title))
                    and len(title.split()) <= 12
                )
            if is_heading and title:
                sections.append(
                    {
                        "title": title,
                        "start": offset,
                        "end": offset + len(line.rstrip("\n")),
                    }
                )
            offset += len(line)
        return sections

    def _clean_extracted_text(self, text: str) -> str:
        """Normalize line wrapping while preserving paragraph boundaries."""
        text = text.replace("\u00ad", "")
        text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return "\n".join(line.strip() for line in text.splitlines()).strip()

    def _calculate_page_confidence(
        self,
        text: str,
        has_columns: bool,
        page_num: int,
    ) -> float:
        """Estimate text extraction quality using content and layout cues."""
        score = 0.55
        length = len(text.strip())
        if length >= 100:
            score += 0.15
        if length >= 500:
            score += 0.10
        if length >= 1500:
            score += 0.08
        if has_columns:
            score += 0.05
        if page_num == 1 and length >= 40:
            score += 0.03
        if length:
            replacement_ratio = text.count("\ufffd") / length
            score -= min(0.35, replacement_ratio * 5)
        else:
            score -= 0.45
        return round(max(0.0, min(1.0, score)), 3)

    def _calculate_confidence(self, pages: list[ExtractedPage]) -> float:
        """Calculate a text-length-weighted confidence across the document."""
        if not pages:
            return 0.0
        weights = [max(1, len(page.text)) for page in pages]
        weighted_score = sum(
            page.confidence * weight for page, weight in zip(pages, weights)
        )
        return round(weighted_score / sum(weights), 3)

    def _extract_table_blocks(self, page: Any) -> list[dict[str, Any]]:
        """Use PyMuPDF table detection when available, retaining table rows."""
        find_tables = getattr(page, "find_tables", None)
        if not callable(find_tables):
            return []
        try:
            finder = find_tables()
            tables = finder.tables
        except (RuntimeError, ValueError, AttributeError) as exc:
            logger.debug("Table detection unavailable on page: %s", exc)
            return []

        blocks = []
        for table in tables:
            try:
                rows = table.extract()
            except (RuntimeError, ValueError, AttributeError) as exc:
                logger.debug("Could not extract detected table: %s", exc)
                continue
            row_text = [
                " | ".join(str(cell or "").strip() for cell in row).strip()
                for row in rows
            ]
            table_text = "\n".join(line for line in row_text if line.strip())
            if table_text:
                blocks.append(
                    {
                        "bbox": tuple(float(value) for value in table.bbox),
                        "text": table_text,
                        "type": "table",
                        "block_no": None,
                    }
                )
        return blocks

    @staticmethod
    def _overlap_ratio(
        first: tuple[float, ...],
        second: tuple[float, ...],
    ) -> float:
        """Return the portion of the first rectangle covered by the second."""
        x0 = max(first[0], second[0])
        y0 = max(first[1], second[1])
        x1 = min(first[2], second[2])
        y1 = min(first[3], second[3])
        intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        return intersection / area if area else 0.0
