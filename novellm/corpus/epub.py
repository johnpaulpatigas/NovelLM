"""Local EPUB extraction that preserves chapters, paragraphs, and typography."""

import posixpath
import re
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import unquote

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from ebooklib import ITEM_DOCUMENT, ITEM_NAVIGATION, epub

from novellm.corpus.io import CorpusError, sha256_file, utc_now_iso
from novellm.corpus.models import (
    CLEANING_POLICY,
    CLEANING_POLICY_VERSION,
    INFO,
    PROCESSOR_NAME,
    PROCESSOR_VERSION,
    ROLE_NARRATIVE,
    ROLE_STRUCTURAL,
    ROLE_SUPPLEMENTARY,
    ROLE_UNKNOWN,
    SCHEMA_VERSION,
    WARNING,
    WORD_TOKENIZATION_METHOD,
    make_issue,
)

_HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_TEXT_BLOCK_TAGS = ("p", "blockquote", "li", "td", "th", "dt", "dd", "caption", "pre")
_BLOCK_TAGS = _HEADING_TAGS + _TEXT_BLOCK_TAGS
_SCENE_BREAK_RE = re.compile(
    r"^(?:[\*∗⁂❦✦✧•·※#~]\s*){2,}$|^(?:—\s*){3,}$"
)
_EXCLUDED_TITLE_RE = re.compile(
    r"^\s*(?:cover|title\s*page|copyright|contents|table\s*of\s*contents|"
    r"dedication|acknowledg\w*|about\s+the\s+author|other\s+titles|also\s+by|"
    r"next\s+reads|back\s+cover|imprint|colophon|praise\s+for)\b",
    re.IGNORECASE,
)
_NAV_NAME_RE = re.compile(r"(^|/)(nav|toc|contents)[^/]*\.(xhtml|html|htm)$", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"[ \t\n\f\v]+")
_BR_SENTINEL = "\ue000"


def _read_epub(source: Path) -> Any:
    """Read an EPUB, falling back when it has a navigation document but no NCX."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        try:
            return epub.read_epub(str(source), options={"ignore_ncx": False})
        except Exception as exc:
            if "ncx" not in str(exc).lower():
                raise
            return epub.read_epub(str(source), options={"ignore_ncx": True})


def inspect_epub(path: Path) -> Dict[str, Any]:
    """Inspect EPUB metadata and structure without writing extracted text."""
    source = Path(path).expanduser()
    result: Dict[str, Any] = {
        "filename": source.name,
        "path": str(source),
        "status": "ok",
    }
    if not source.is_file():
        result.update({"status": "error", "error": "File does not exist."})
        return result
    try:
        result["size_bytes"] = source.stat().st_size
        result["sha256"] = sha256_file(source)
        book = _read_epub(source)
        metadata_issues: List[Dict[str, Any]] = []
        spine_documents = _spine_documents(book, metadata_issues)
        result.update(
            {
                "metadata": _extract_metadata(book, metadata_issues),
                "epub_version": str(getattr(book, "version", "unknown")),
                "spine_document_count": len(spine_documents),
                "toc_entry_count": len(_flatten_toc(getattr(book, "toc", []))),
                "issues": metadata_issues,
            }
        )
    except Exception as exc:
        result.update({"status": "error", "error": str(exc)})
    return result


def extract_epub(
    path: Path,
    *,
    rights_declaration: Optional[str] = None,
    processed_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract one EPUB into the versioned processed-book schema.

    The source file is opened read-only and is never modified.  Output is a
    plain dictionary so it can be serialized to transparent JSON.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise CorpusError("EPUB source does not exist: {}.".format(source))
    if source.suffix.lower() != ".epub":
        raise CorpusError("Expected an .epub file, got {}.".format(source.name))

    source_hash_before = sha256_file(source)
    size_bytes = source.stat().st_size
    book_id = "book-" + source_hash_before[:16]
    issues: List[Dict[str, Any]] = []

    try:
        book = _read_epub(source)
    except Exception as exc:  # EbookLib raises several container/XML error types.
        raise CorpusError(
            "Could not read EPUB {}: {}".format(source.name, exc)
        ) from exc

    metadata = _extract_metadata(book, issues)
    spine_documents = _spine_documents(book, issues)
    if not spine_documents:
        raise CorpusError("EPUB {} contains no readable spine documents.".format(source.name))

    name_to_index = {document["name"]: document["index"] for document in spine_documents}
    toc_entries = _mapped_toc_entries(book, name_to_index, issues)
    chapters, covered, skipped = _build_chapters(
        book,
        spine_documents,
        toc_entries,
        issues,
        metadata=metadata,
    )

    if not chapters:
        issues.append(
            make_issue(
                WARNING,
                "toc_fallback",
                "No usable table-of-contents chapters were found; all readable "
                "spine documents were combined into one untitled chapter.",
            )
        )
        chapters, covered = _fallback_chapter(book, spine_documents, issues)
        skipped = []

    for document in spine_documents:
        if document["index"] not in covered:
            skipped.append(
                {
                    "document": document["name"],
                    "reason": "outside chapter spans",
                }
            )

    missing_documents = [
        issue.get("location")
        for issue in issues
        if issue.get("code") == "missing_toc_document" and issue.get("location")
    ]

    classification_counts = {
        ROLE_NARRATIVE: sum(1 for c in chapters if c.get("content_role") == ROLE_NARRATIVE),
        ROLE_STRUCTURAL: sum(1 for c in chapters if c.get("content_role") == ROLE_STRUCTURAL),
        ROLE_SUPPLEMENTARY: sum(1 for c in chapters if c.get("content_role") == ROLE_SUPPLEMENTARY),
        ROLE_UNKNOWN: sum(1 for c in chapters if c.get("content_role") == ROLE_UNKNOWN),
    }
    unknown_sections = [
        {"chapter_id": c.get("chapter_id"), "title": c.get("title"), "source_documents": c.get("source_documents")}
        for c in chapters
        if c.get("content_role") == ROLE_UNKNOWN
    ]

    issue_status = _status_from_issues(issues)
    report = {
        "status": issue_status,
        "processor": {"name": PROCESSOR_NAME, "version": PROCESSOR_VERSION},
        "epub_version": str(getattr(book, "version", "unknown")),
        "spine_document_count": len(spine_documents),
        "toc_entry_count": len(toc_entries),
        "chapter_count": len(chapters),
        "classification_counts": classification_counts,
        "unknown_sections": unknown_sections,
        "covered_document_count": len(covered),
        "skipped_documents": _dedupe_by_document(skipped),
        "missing_documents": sorted(set(str(item) for item in missing_documents if item)),
        "issues": issues,
    }

    source_hash_after = sha256_file(source)
    if source_hash_after != source_hash_before:
        raise CorpusError(
            "Source EPUB changed during extraction and was not trusted: {}.".format(
                source.name
            )
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "book_id": book_id,
        "metadata": metadata,
        "source": {
            "filename": source.name,
            "sha256": source_hash_before,
            "size_bytes": size_bytes,
            "format": "epub",
        },
        "provenance": {
            "rights_declaration": rights_declaration
            or "User-declared original work; local research corpus only.",
            "processing_scope": "local-research-only",
        },
        "chapters": chapters,
        "extraction_report": report,
        "validation": {"status": "unvalidated", "issues": []},
        "statistics": {},
        "processed_at_utc": processed_at_utc or utc_now_iso(),
        "configuration": {
            "cleaning_policy_version": CLEANING_POLICY_VERSION,
            "cleaning_policy": CLEANING_POLICY,
            "word_tokenization_method": WORD_TOKENIZATION_METHOD,
            "include_front_matter": False,
            "paragraph_source": "XHTML p and leaf blockquote elements in spine order",
        },
    }


def _extract_metadata(book: Any, issues: List[Dict[str, Any]]) -> Dict[str, Any]:
    titles = _metadata_values(book, "title")
    authors = _metadata_values(book, "creator")
    languages = _metadata_values(book, "language")
    identifiers = _metadata_values(book, "identifier")
    publishers = _metadata_values(book, "publisher")
    dates = _metadata_values(book, "date")
    descriptions = _metadata_values(book, "description")
    rights = _metadata_values(book, "rights")
    subjects = _metadata_values(book, "subject")

    title = titles[0] if titles else None
    language = languages[0] if languages else None
    if not title:
        issues.append(
            make_issue(WARNING, "missing_title", "EPUB metadata has no DC title.")
        )
    if not authors:
        issues.append(
            make_issue(WARNING, "missing_author", "EPUB metadata has no DC creator.")
        )
    if not language:
        issues.append(
            make_issue(WARNING, "missing_language", "EPUB metadata has no DC language.")
        )

    return {
        "title": title,
        "authors": authors,
        "language": language,
        "identifier": identifiers[0] if identifiers else None,
        "publisher": publishers[0] if publishers else None,
        "date": dates[0] if dates else None,
        "description": descriptions[0] if descriptions else None,
        "rights": rights[0] if rights else None,
        "subjects": subjects,
    }


def _metadata_values(book: Any, name: str) -> List[str]:
    try:
        entries = book.get_metadata("DC", name)
    except Exception:
        return []
    values: List[str] = []
    for entry in entries:
        if isinstance(entry, tuple):
            value = entry[0] if entry else None
        else:
            value = entry
        if value is None:
            continue
        text = str(value).strip()
        if text and text not in values:
            values.append(text)
    return values


def _spine_documents(book: Any, issues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    documents: List[Dict[str, Any]] = []
    for index, entry in enumerate(getattr(book, "spine", [])):
        if isinstance(entry, tuple):
            idref = entry[0]
            linear = entry[1] if len(entry) > 1 else "yes"
        else:
            idref = entry
            linear = "yes"
        item = book.get_item_with_id(idref)
        if item is None:
            issues.append(
                make_issue(
                    WARNING,
                    "missing_spine_item",
                    "Spine references an item that does not exist: {}.".format(idref),
                    location=str(idref),
                )
            )
            continue
        name = _normalize_href(item.get_name())
        item_type = item.get_type()
        if item_type != ITEM_DOCUMENT:
            continue
        documents.append(
            {
                "index": index,
                "item": item,
                "name": name,
                "linear": str(linear),
                "nav": _is_navigation_item(item),
            }
        )
    return documents


def _mapped_toc_entries(
    book: Any, name_to_index: Dict[str, int], issues: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    mapped: List[Dict[str, Any]] = []
    for link in _flatten_toc(getattr(book, "toc", [])):
        href = getattr(link, "href", None)
        if not href:
            continue
        name = _normalize_href(href)
        index = _resolve_spine_index(name, name_to_index)
        title = _clean_heading(getattr(link, "title", None) or "")
        if index is None:
            issues.append(
                make_issue(
                    WARNING,
                    "missing_toc_document",
                    "Table-of-contents entry points to a missing document.",
                    location=name,
                )
            )
            continue
        mapped.append(
            {
                "index": index,
                "title": title or None,
                "href": name,
            }
        )

    mapped.sort(key=lambda entry: entry["index"])
    deduped: List[Dict[str, Any]] = []
    seen_indices = set()
    for entry in mapped:
        if entry["index"] in seen_indices:
            issues.append(
                make_issue(
                    INFO,
                    "duplicate_toc_target",
                    "Multiple table-of-contents entries point to the same document; "
                    "the first title was kept.",
                    location=entry["href"],
                )
            )
            continue
        seen_indices.add(entry["index"])
        deduped.append(entry)
    return deduped


def _flatten_toc(items: Iterable[Any]) -> List[Any]:
    flattened: List[Any] = []
    for entry in items:
        if isinstance(entry, tuple):
            section, children = entry
            if getattr(section, "href", None):
                flattened.append(section)
            flattened.extend(_flatten_toc(children))
        else:
            flattened.append(entry)
    return flattened


def _build_chapters(
    book: Any,
    spine_documents: Sequence[Dict[str, Any]],
    toc_entries: Sequence[Dict[str, Any]],
    issues: List[Dict[str, Any]],
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], set, List[Dict[str, Any]]]:
    if not toc_entries:
        return [], set(), []

    documents_by_index = {document["index"]: document for document in spine_documents}
    boundary_indices = [entry["index"] for entry in toc_entries]
    chapters: List[Dict[str, Any]] = []
    covered = set()
    skipped: List[Dict[str, Any]] = []

    for position, entry in enumerate(toc_entries):
        start_index = entry["index"]
        next_index = (
            boundary_indices[position + 1]
            if position + 1 < len(boundary_indices)
            else len(getattr(book, "spine", []))
        )
        document = documents_by_index.get(start_index)
        if document is None:
            continue
        title = entry["title"]
        if _is_excluded_title(title) or document["nav"]:
            skipped.append(
                {
                    "document": document["name"],
                    "reason": "non-literary navigation or front/back matter",
                }
            )
            continue

        extracted_chapters = _extract_chapter(
            book,
            spine_documents,
            start_index,
            next_index,
            title,
            issues,
            metadata=metadata,
        )
        if not extracted_chapters:
            continue
        spine_end_index = extracted_chapters[0]["spine_end_index"]
        for chapter in extracted_chapters:
            chapter["chapter_id"] = "ch-{:04d}".format(len(chapters) + 1)
            chapters.append(chapter)
        for index in range(start_index, spine_end_index):
            if index in documents_by_index:
                covered.add(index)
    _propagate_supplementary_sequence(chapters, len(spine_documents))
    return chapters, covered, skipped


def _extract_chapter(
    book: Any,
    spine_documents: Sequence[Dict[str, Any]],
    start_index: int,
    end_index: int,
    title: Optional[str],
    issues: List[Dict[str, Any]],
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    document_by_index = {document["index"]: document for document in spine_documents}
    blocks: List[Dict[str, Any]] = []
    source_documents: List[str] = []
    parse_failed = False
    last_index = start_index - 1

    html_signals: Dict[str, Any] = {"has_table": False, "has_list": False, "link_count": 0}
    for index in range(start_index, end_index):
        document = document_by_index.get(index)
        if document is None:
            continue
        if index > start_index and (
            document["nav"] or _is_non_literary_document(document["name"])
        ):
            break
        source_documents.append(document["name"])
        last_index = index
        try:
            document_blocks, doc_signals = _extract_document_blocks(
                document["item"].get_content()
            )
            html_signals["has_table"] = html_signals["has_table"] or doc_signals["has_table"]
            html_signals["has_list"] = html_signals["has_list"] or doc_signals["has_list"]
            html_signals["link_count"] += doc_signals["link_count"]
        except Exception as exc:
            parse_failed = True
            issues.append(
                make_issue(
                    "error",
                    "document_extraction_failed",
                    "Could not extract document text: {}.".format(exc),
                    location=document["name"],
                )
            )
            continue
        blocks.extend(document_blocks)

    if parse_failed and not blocks:
        return []

    if not source_documents:
        return []

    pre_split_tail: List[Tuple[Optional[str], List[Dict[str, Any]]]] = []
    if title and _NARRATIVE_ENDING_TITLE_RE.search(str(title)):
        split_parts = _split_supplementary_tail(
            title,
            blocks,
            metadata=metadata,
            allow_tail_split=True,
        )
        title, blocks = split_parts[0]
        pre_split_tail = split_parts[1:]

    marker_indices = _intradocument_marker_indices(blocks)
    had_intradocument_markers = bool(marker_indices)
    if marker_indices:
        blocks = blocks[marker_indices[0] :]
        marker_indices = _intradocument_marker_indices(blocks)

    segments = _segment_blocks_by_markers(blocks, title)
    chapters: List[Dict[str, Any]] = []
    for segment_index, (segment_title, segment_blocks) in enumerate(segments):
        is_final = segment_index == len(segments) - 1
        for part_title, part_blocks in _split_supplementary_tail(
            segment_title,
            segment_blocks,
            metadata=metadata,
            allow_tail_split=_allows_back_matter_tail_split(
                segment_title, had_intradocument_markers, is_final
            ),
        ):
            chapter = _chapter_from_blocks(
                part_title,
                part_blocks,
                toc_title=title,
                apply_toc_title_lift=not marker_indices and len(segments) == 1,
                source_documents=source_documents,
                spine_start_index=start_index,
                spine_end_index=last_index + 1,
                spine_count=len(spine_documents),
                html_signals=html_signals,
                metadata=metadata,
                issues=issues,
            )
            if chapter is not None:
                chapters.append(chapter)
    for tail_title, tail_blocks in pre_split_tail:
        chapter = _chapter_from_blocks(
            tail_title,
            tail_blocks,
            toc_title=title,
            apply_toc_title_lift=False,
            source_documents=source_documents,
            spine_start_index=start_index,
            spine_end_index=last_index + 1,
            spine_count=len(spine_documents),
            html_signals=html_signals,
            metadata=metadata,
            issues=issues,
        )
        if chapter is not None:
            chapters.append(chapter)
    return chapters


_STRUCTURAL_TITLE_RE = re.compile(
    r"^\s*(?:part|book|volume|act|section)\b|^\s*[IVXLCDM]+\.?\s*$",
    re.IGNORECASE,
)
_SUPPLEMENTARY_TITLE_RE = re.compile(
    r"\b(?:reading\s+group\s+guide|discussion\s+questions?|author\s+q\s*&\s*a|"
    r"q\s*&\s*a|about\s+the\s+author|author\s+biography|biography|"
    r"acknowledg\w*|permissions?|also\s+by|by\s+the\s+same\s+author|"
    r"other\s+titles|titles\s+by|next\s+reads|praise\s+for|preview|excerpt|"
    r"advertisement|interview|bibliography|glossary|appendix|"
    r"list\s+of\s+characters|dramatis\s+personae)\b",
    re.IGNORECASE,
)
_EARLY_TITLE_PAGE_RE = re.compile(r"^\s*title(?:\s+page)?\s*$", re.IGNORECASE)
_CHARACTER_LINE_RE = re.compile(r"^[^.:!?]{2,50}:\s+\S+")
_PREVIEW_RESTART_TITLE_RE = re.compile(
    r"^\s*(?:prologue|chapter\s+(?:1|one)|1|one)\s*$", re.IGNORECASE
)
_NARRATIVE_ENDING_TITLE_RE = re.compile(r"\b(?:epilogue|afterword)\b", re.IGNORECASE)
_INTRADOC_PROLOGUE_EPILOGUE_RE = re.compile(r"^(?:prologue|epilogue|afterword)$", re.IGNORECASE)
_INTRADOC_CHAPTER_LABEL_RE = re.compile(
    r"^chapter\s+(?:\d+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty(?:[- ]?(?:one|two|three|four|five))?)"
    r"(?:\s*[:—–-]\s*.+)?$",
    re.IGNORECASE,
)
_AUTHOR_BIOGRAPHY_CUE_RE = re.compile(
    r"\b(?:author of|graduate of|graduated from|lives in|living in|"
    r"novels? for|books? for)\b",
    re.IGNORECASE,
)
_PUBLICATION_DATE_SUFFIX_RE = re.compile(
    r",\s*(?:\d{1,2}\s+)?(?:\w+\s+)?\d{2,4}\s*$",
    re.IGNORECASE,
)
_PERIODICAL_MASTHEAD_RE = re.compile(
    r"\b(?:society\s+papers|gazette|chronicle|herald|review|journal|bulletin|dispatch|ledger)\b",
    re.IGNORECASE,
)
_POST_STORY_SCENE_BREAK_LOOKBACK = 8
_ROMAN_SECTION_MARKER_RE = re.compile(
    r"^(?:[ivxlcdm]+)$",
    re.IGNORECASE,
)
_DROP_CAP_CLASS_RE = re.compile(
    r"(?:drop-?cap|scap|cap3|underline)",
    re.IGNORECASE,
)
_PUBLISHER_SECTION_HEAD_CLASS = "x05-head-a"
_PUBLISHER_BODY_FIRST_LINE_CLASS = "x01-fm-front-sales-body-fl"


def _is_intradocument_chapter_marker(text: str) -> bool:
    cleaned = _WHITESPACE_RE.sub(" ", str(text)).strip()
    if not cleaned or len(cleaned) > 120 or "\n" in cleaned:
        return False
    if _INTRADOC_PROLOGUE_EPILOGUE_RE.match(cleaned):
        return True
    return bool(_INTRADOC_CHAPTER_LABEL_RE.match(cleaned))


def _block_marker_text(block: Dict[str, Any]) -> Optional[str]:
    block_type = block.get("block_type")
    if block_type == "heading":
        return _clean_heading(block.get("text"))
    if block_type == "paragraph" and block.get("kind") == "paragraph":
        return _clean_heading(block.get("text"))
    return None


def _intradocument_marker_indices(blocks: Sequence[Dict[str, Any]]) -> List[int]:
    indices: List[int] = []
    for index, block in enumerate(blocks):
        marker_text = _block_marker_text(block)
        if marker_text and _is_intradocument_chapter_marker(marker_text):
            indices.append(index)
    return indices


def _segment_blocks_by_markers(
    blocks: Sequence[Dict[str, Any]], toc_title: Optional[str]
) -> List[Tuple[Optional[str], List[Dict[str, Any]]]]:
    marker_indices = _intradocument_marker_indices(blocks)
    if not marker_indices:
        return [(toc_title, list(blocks))]
    if len(marker_indices) == 1:
        marker_text = _block_marker_text(blocks[marker_indices[0]])
        return [(marker_text or toc_title, list(blocks[marker_indices[0] + 1 :]))]
    segments: List[Tuple[Optional[str], List[Dict[str, Any]]]] = []
    for position, start in enumerate(marker_indices):
        end = (
            marker_indices[position + 1]
            if position + 1 < len(marker_indices)
            else len(blocks)
        )
        segments.append((_block_marker_text(blocks[start]), list(blocks[start + 1 : end])))
    return segments


_STANDALONE_SUPPLEMENTARY_LINE_RE = re.compile(
    r"^(?:reading\s+group\s+guide|discussion\s+questions?|author\s+q\s*&\s*a|"
    r"q\s*&\s*a|about\s+the\s+author|author\s+biography|biography|"
    r"acknowledg\w*|permissions?(?:\s+acknowledgments?)?|also\s+by\b.*|"
    r"by\s+the\s+same\s+author|other\s+titles|titles\s+by|next\s+reads|"
    r"praise\s+for|preview\s+of\b.*|excerpt\s+from\b.*|advertisement|interview|"
    r"bibliography|glossary|appendix|list\s+of\s+characters|dramatis\s+personae|"
    r"contents|copyright(?:\s+page)?|table\s+of\s+contents|begin\s+reading|"
    r"front\s+cover\s+image)\s*$",
    re.IGNORECASE,
)
_EPIGRAPH_TITLE_RE = re.compile(r"^\s*epigraph\s*$", re.IGNORECASE)
_NAVIGATION_HUB_TITLE_RE = re.compile(r"^\s*welcome\s*$", re.IGNORECASE)


def _allows_back_matter_tail_split(
    segment_title: Optional[str],
    had_intradocument_markers: bool,
    is_final_segment: bool,
) -> bool:
    if not is_final_segment:
        return False
    return had_intradocument_markers


def _is_standalone_supplementary_marker(text: str) -> bool:
    cleaned = _WHITESPACE_RE.sub(" ", str(text)).strip()
    if not cleaned or len(cleaned) > 160 or "\n" in cleaned:
        return False
    if _EXCLUDED_TITLE_RE.search(cleaned):
        return True
    return bool(_STANDALONE_SUPPLEMENTARY_LINE_RE.match(cleaned))


def _author_folded_forms(author: str) -> set:
    author = author.strip()
    if not author:
        return set()
    forms = {_fold_text(author)}
    if "," in author:
        last, first = [part.strip() for part in author.split(",", 1)]
        if last and first:
            forms.add(_fold_text("{} {}".format(first, last)))
    else:
        parts = author.split()
        if len(parts) >= 2:
            forms.add(_fold_text("{} {}".format(parts[-1], " ".join(parts[:-1]))))
    return {form for form in forms if form}


def _paragraph_starts_with_author_name(
    text: str, metadata: Optional[Dict[str, Any]], *, require_all_caps: bool = False
) -> bool:
    if not metadata:
        return False
    stripped = str(text).lstrip()
    folded_prefix = _fold_text(stripped[:160])
    for author in metadata.get("authors") or []:
        if not isinstance(author, str) or not author.strip():
            continue
        author = author.strip()
        if require_all_caps and stripped.startswith(author.upper()):
            return True
        for form in _author_folded_forms(author):
            if folded_prefix.startswith(form):
                return True
        parts = author.split()
        if parts and "," not in author:
            last = _fold_text(parts[-1])
            if last and re.match(r"{}\b".format(re.escape(last)), folded_prefix):
                return True
    return False


def _matches_author_bibliographic_heading(
    combined_titles: str, metadata: Optional[Dict[str, Any]]
) -> bool:
    if not combined_titles or not metadata:
        return False
    folded_titles = _fold_text(combined_titles)
    for author in metadata.get("authors") or []:
        if not isinstance(author, str) or not author.strip():
            continue
        for form in _author_folded_forms(author.strip()):
            if folded_titles == form:
                return True
    return False


def _prose_is_author_name_only(
    prose_paragraphs: Sequence[Dict[str, Any]], metadata: Optional[Dict[str, Any]]
) -> bool:
    if not metadata or len(prose_paragraphs) != 1:
        return False
    folded_text = _fold_text(str(prose_paragraphs[0].get("text", "")))
    if not folded_text or len(folded_text.split()) > 8:
        return False
    for author in metadata.get("authors") or []:
        if not isinstance(author, str) or not author.strip():
            continue
        if folded_text in _author_folded_forms(author.strip()):
            return True
    return False


def _paragraph_opens_author_biography(text: str, metadata: Optional[Dict[str, Any]]) -> bool:
    if not metadata:
        return False
    if not _paragraph_starts_with_author_name(text, metadata):
        return False
    if _AUTHOR_BIOGRAPHY_CUE_RE.search(text):
        return True
    return _paragraph_starts_with_author_name(text, metadata, require_all_caps=True)


def _scene_break_precedes(
    blocks: Sequence[Dict[str, Any]], index: int, *, lookback: int = _POST_STORY_SCENE_BREAK_LOOKBACK
) -> bool:
    start = max(0, index - lookback)
    for position in range(start, index):
        block = blocks[position]
        if block.get("block_type") == "structural_scene_break":
            return True
        if block.get("block_type") == "paragraph" and block.get("kind") == "scene_break":
            return True
    return False


def _is_post_story_section_heading(text: str) -> bool:
    """Standalone periodical-style title, not an in-story dateline with a publication date."""
    cleaned = _WHITESPACE_RE.sub(" ", str(text)).strip()
    if not cleaned or len(cleaned) > 100 or "\n" in cleaned:
        return False
    if _PUBLICATION_DATE_SUFFIX_RE.search(cleaned):
        return False
    if not _PERIODICAL_MASTHEAD_RE.search(cleaned):
        return False
    word_count = len(cleaned.split())
    if word_count > 10:
        return False
    if cleaned.endswith(".") and word_count > 6:
        return False
    return True


def _supplementary_marker_block_index(
    blocks: Sequence[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]],
    *,
    allow_author_biography_tail: bool = True,
) -> Optional[int]:
    for index, block in enumerate(blocks):
        marker_text = _block_marker_text(block)
        if marker_text and _is_standalone_supplementary_marker(marker_text):
            return index
        if (
            block.get("block_type") == "paragraph"
            and block.get("kind") == "paragraph"
            and _is_post_story_section_heading(str(block.get("text", "")))
            and _scene_break_precedes(blocks, index)
        ):
            return index
        if (
            allow_author_biography_tail
            and index > 0
            and block.get("block_type") == "paragraph"
            and block.get("kind") == "paragraph"
            and _paragraph_opens_author_biography(str(block.get("text", "")), metadata)
        ):
            return index
    return None


def _split_supplementary_tail(
    title: Optional[str],
    blocks: Sequence[Dict[str, Any]],
    *,
    metadata: Optional[Dict[str, Any]],
    allow_tail_split: bool,
    allow_author_biography_tail: bool = True,
) -> List[Tuple[Optional[str], List[Dict[str, Any]]]]:
    if not allow_tail_split or not blocks:
        return [(title, list(blocks))]
    split_at = _supplementary_marker_block_index(
        blocks,
        metadata,
        allow_author_biography_tail=allow_author_biography_tail,
    )
    if split_at is None:
        return [(title, list(blocks))]
    main_blocks = list(blocks[:split_at])
    tail_blocks = list(blocks[split_at:])
    tail_title: Optional[str] = None
    tail_content: List[Dict[str, Any]] = tail_blocks
    if tail_blocks:
        marker_text = _block_marker_text(tail_blocks[0])
        if marker_text and (
            _is_standalone_supplementary_marker(marker_text)
            or _is_post_story_section_heading(marker_text)
        ):
            tail_title = marker_text
            tail_content = list(tail_blocks[1:])
        elif tail_blocks[0].get("block_type") == "paragraph":
            biography_text = str(tail_blocks[0].get("text", ""))
            if _paragraph_opens_author_biography(biography_text, metadata):
                tail_title = metadata.get("authors", [None])[0] if metadata else None
                tail_content = list(tail_blocks)
    remainder = _split_supplementary_tail(
        tail_title,
        tail_content,
        metadata=metadata,
        allow_tail_split=True,
        allow_author_biography_tail=False,
    )
    if main_blocks or title:
        return [(title, main_blocks)] + remainder
    return remainder or [(title, main_blocks)]


def _blocks_to_paragraphs(
    blocks: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str], List[Dict[str, Any]]]:
    paragraphs: List[Dict[str, Any]] = []
    headings: List[str] = []
    scene_breaks: List[Dict[str, Any]] = []
    for block in blocks:
        block_type = block.get("block_type")
        if block_type == "heading":
            text = _clean_heading(block.get("text"))
            if text:
                headings.append(text)
            continue
        if block_type == "structural_scene_break":
            scene_breaks.append(
                {
                    "after_paragraph_index": len(paragraphs),
                    "source": str(block.get("source", "empty structural scene-break element")),
                }
            )
            continue
        if block_type != "paragraph":
            continue
        text = str(block.get("text", ""))
        if not text:
            continue
        paragraphs.append(
            {
                "paragraph_id": "p-{:04d}".format(len(paragraphs) + 1),
                "text": text,
                "raw_text": str(block.get("raw_text", text)),
                "kind": block.get("kind", "paragraph"),
            }
        )
    scene_breaks = _clamp_scene_breaks(scene_breaks, len(paragraphs))
    return paragraphs, headings, scene_breaks


def _chapter_from_blocks(
    title: Optional[str],
    blocks: Sequence[Dict[str, Any]],
    *,
    toc_title: Optional[str],
    apply_toc_title_lift: bool,
    source_documents: Sequence[str],
    spine_start_index: int,
    spine_end_index: int,
    spine_count: int,
    html_signals: Dict[str, Any],
    metadata: Optional[Dict[str, Any]],
    issues: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    paragraphs, headings, scene_breaks = _blocks_to_paragraphs(blocks)

    if apply_toc_title_lift:
        title_key = _fold_text(toc_title or "")
        removed_leading = 0
        while paragraphs:
            first_text = paragraphs[0]["text"]
            folded = _fold_text(first_text)
            if (
                paragraphs[0]["kind"] == "paragraph"
                and len(first_text) <= 80
                and title_key
                and folded
                and (folded == title_key or folded in title_key)
            ):
                headings.append(first_text)
                paragraphs.pop(0)
                removed_leading += 1
                continue
            break
        if removed_leading:
            for marker in scene_breaks:
                index = marker.get("after_paragraph_index", 0)
                if isinstance(index, int) and not isinstance(index, bool):
                    marker["after_paragraph_index"] = max(0, index - removed_leading)
            for paragraph_number, paragraph in enumerate(paragraphs, start=1):
                paragraph["paragraph_id"] = "p-{:04d}".format(paragraph_number)
            scene_breaks = _clamp_scene_breaks(scene_breaks, len(paragraphs))

    headings = _dedupe_strings(headings)
    if title and _is_intradocument_chapter_marker(title):
        headings = _dedupe_strings([title, *headings])
    if not title and headings:
        title = headings[0]
    if not title:
        issues.append(
            make_issue(
                WARNING,
                "missing_chapter_title",
                "Chapter has no table-of-contents or heading title.",
                location=source_documents[0],
            )
        )

    content_role, classification_reason = _classify_chapter(
        title=title,
        headings=headings,
        paragraphs=paragraphs,
        html_signals=html_signals,
        spine_start_index=spine_start_index,
        spine_count=spine_count,
        metadata=metadata,
    )

    return {
        "title": title,
        "content_role": content_role,
        "classification_reason": classification_reason,
        "headings": headings,
        "source_documents": list(source_documents),
        "spine_start_index": spine_start_index,
        "spine_end_index": spine_end_index,
        "scene_breaks": scene_breaks,
        "paragraphs": paragraphs,
    }


def _matches_author_self_profile(
    combined_titles: str, metadata: Optional[Dict[str, Any]]
) -> bool:
    if not combined_titles or not metadata:
        return False
    for author in metadata.get("authors") or []:
        if not isinstance(author, str) or not author.strip():
            continue
        escaped = re.escape(author.strip())
        if re.search(rf"\b{escaped}\s+on\s+{escaped}\b", combined_titles, re.IGNORECASE):
            return True
    return False


def _classify_chapter(
    *,
    title: Optional[str],
    headings: Sequence[str],
    paragraphs: Sequence[Dict[str, Any]],
    html_signals: Dict[str, Any],
    spine_start_index: int,
    spine_count: int,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Classify a chapter/section using title, headings, HTML structure, and position."""
    prose_paragraphs = [p for p in paragraphs if p.get("kind", "paragraph") == "paragraph"]
    word_count = sum(len(str(p.get("text", "")).split()) for p in prose_paragraphs)
    combined_titles = " ".join(
        [t for t in [title, *headings] if isinstance(t, str) and t.strip()]
    )
    is_early_spine = spine_count > 0 and (
        spine_start_index <= 3 or (spine_start_index / max(1, spine_count)) <= 0.15
    )
    is_late_spine = spine_count > 0 and (spine_start_index / max(1, spine_count)) >= 0.65

    if title and _is_post_story_section_heading(title):
        return ROLE_SUPPLEMENTARY, "post_story_periodical"
    if title and _EPIGRAPH_TITLE_RE.match(str(title)):
        return ROLE_SUPPLEMENTARY, "epigraph_section"
    if title and _NAVIGATION_HUB_TITLE_RE.match(str(title)):
        return ROLE_SUPPLEMENTARY, "navigation_hub"

    # 1. Explicit supplementary titles/headings (checked before structural so
    #    link-only pages like "Reading Group Guide" are supplementary, not structural).
    if combined_titles and _SUPPLEMENTARY_TITLE_RE.search(combined_titles):
        return ROLE_SUPPLEMENTARY, "supplementary_title"
    if _matches_author_self_profile(combined_titles, metadata):
        return ROLE_SUPPLEMENTARY, "author_biography_title"
    if _matches_author_bibliographic_heading(combined_titles, metadata) and (
        not prose_paragraphs or _prose_is_author_name_only(prose_paragraphs, metadata)
    ):
        return ROLE_SUPPLEMENTARY, "author_biography_title"
    if is_early_spine and title and _EARLY_TITLE_PAGE_RE.search(title):
        return ROLE_SUPPLEMENTARY, "early_title_page"

    # 2. Structural: no prose paragraphs, only headings/title (e.g. PART I, PART II).
    if not prose_paragraphs:
        if title and (
            _is_standalone_supplementary_marker(str(title))
            or _is_post_story_section_heading(str(title))
        ):
            return ROLE_SUPPLEMENTARY, "supplementary_heading_only"
        if combined_titles or _STRUCTURAL_TITLE_RE.search(combined_titles):
            return ROLE_STRUCTURAL, "structural_heading_only"
        return ROLE_UNKNOWN, "empty_without_heading"

    # 3. HTML & content-pattern supplementary signals.
    question_count = sum(str(p.get("text", "")).count("?") for p in prose_paragraphs)
    if html_signals.get("has_table") and (question_count >= 2 or is_late_spine):
        return ROLE_SUPPLEMENTARY, "table_qa_or_back_matter"
    if html_signals.get("has_list") and question_count >= 3 and is_late_spine:
        return ROLE_SUPPLEMENTARY, "discussion_question_list"
    if html_signals.get("link_count", 0) >= 1 and word_count <= 40 and is_late_spine:
        return ROLE_SUPPLEMENTARY, "late_link_page"
    if len(prose_paragraphs) >= 5:
        colon_lines = sum(
            1 for p in prose_paragraphs if _CHARACTER_LINE_RE.match(str(p.get("text", "")))
        )
        if colon_lines / len(prose_paragraphs) >= 0.6:
            return ROLE_SUPPLEMENTARY, "character_list_pattern"

    # 4. Ambiguous / very short non-narrative fragments.
    if word_count < 10 and not combined_titles:
        return ROLE_UNKNOWN, "ambiguous_short_fragment"

    # 5. Narrative prose.
    return ROLE_NARRATIVE, "narrative_prose"


def _propagate_supplementary_sequence(
    chapters: List[Dict[str, Any]], spine_count: int
) -> None:
    """Propagate supplementary role to back-matter sequel previews after explicit back matter."""
    seen_late_supplementary = False
    for chapter in chapters:
        role = chapter.get("content_role")
        start_idx = chapter.get("spine_start_index", 0)
        is_late = spine_count > 0 and (start_idx / max(1, spine_count)) >= 0.55
        if role == ROLE_SUPPLEMENTARY and is_late:
            seen_late_supplementary = True
            continue
        if not seen_late_supplementary or role != ROLE_NARRATIVE:
            continue
        title = str(chapter.get("title") or "")
        if _NARRATIVE_ENDING_TITLE_RE.search(title):
            continue
        if _PREVIEW_RESTART_TITLE_RE.search(title):
            chapter["content_role"] = ROLE_SUPPLEMENTARY
            chapter["classification_reason"] = "supplementary_sequence_preview"


def _element_class_names(element: Any) -> set:
    classes = element.get("class") or []
    return {str(name).lower() for name in classes}


def _is_roman_section_marker_element(element: Any) -> bool:
    if element.name not in _TEXT_BLOCK_TAGS:
        return False
    if _PUBLISHER_SECTION_HEAD_CLASS not in _element_class_names(element):
        return False
    text, _ = _element_text(element)
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    return bool(cleaned and _ROMAN_SECTION_MARKER_RE.match(cleaned))


def _is_drop_cap_carrier_element(element: Any, next_element: Any) -> bool:
    if element.name not in _TEXT_BLOCK_TAGS or next_element is None:
        return False
    if next_element.name not in _TEXT_BLOCK_TAGS:
        return False
    if _is_roman_section_marker_element(element):
        return False
    if element.find(_TEXT_BLOCK_TAGS):
        return False
    text, _ = _element_text(element)
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    if len(cleaned) != 1 or not cleaned.isalpha():
        return False
    styled = False
    for span in element.find_all("span"):
        class_text = " ".join(span.get("class") or [])
        if _DROP_CAP_CLASS_RE.search(class_text):
            styled = True
            break
    if not styled:
        return False
    next_text, _ = _element_text(next_element)
    if not next_text or not next_text[0].islower():
        return False
    return True


def _extract_document_blocks(content: bytes) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(content, "lxml")
    body = soup.body or soup
    for unwanted in body.find_all(["script", "style", "nav", "figure", "figcaption", "header", "footer"]):
        unwanted.decompose()
    for pagebreak in body.find_all(attrs={"role": "doc-pagebreak"}):
        pagebreak.decompose()
    for pagebreak in body.find_all(attrs={"epub:type": "pagebreak"}):
        pagebreak.decompose()

    html_signals = {
        "has_table": bool(body.find("table")),
        "has_list": bool(body.find(["ul", "ol"])),
        "link_count": len(body.find_all("a")),
    }

    blocks: List[Dict[str, Any]] = []
    candidates: List[Any] = []
    for element in body.find_all(_BLOCK_TAGS + ("div",)):
        if element.name in ("script", "style", "nav", "header", "footer"):
            continue
        if element.name == "div":
            if _is_scene_break_div(element):
                candidates.append(element)
            continue
        if element.name in _TEXT_BLOCK_TAGS and element.find(_TEXT_BLOCK_TAGS):
            continue
        if element.find_parent(["script", "style", "nav", "header", "footer"]):
            continue
        candidates.append(element)

    index = 0
    while index < len(candidates):
        element = candidates[index]
        if element.name == "div":
            blocks.append(
                {
                    "block_type": "structural_scene_break",
                    "source": "empty structural scene-break element",
                }
            )
            index += 1
            continue

        next_element = candidates[index + 1] if index + 1 < len(candidates) else None
        if _is_drop_cap_carrier_element(element, next_element):
            cap_text, cap_raw = _element_text(element)
            body_text, body_raw = _element_text(next_element)
            merged_text = cap_text + body_text
            merged_raw = cap_raw + body_raw
            blocks.append(
                {
                    "block_type": "paragraph",
                    "text": merged_text,
                    "raw_text": merged_raw,
                    "kind": "paragraph",
                }
            )
            index += 2
            continue

        text, raw_text = _element_text(element)
        if not text:
            index += 1
            continue
        if element.name in _HEADING_TAGS or _is_roman_section_marker_element(element):
            blocks.append({"block_type": "heading", "text": text})
            index += 1
            continue
        kind = "scene_break" if _is_scene_break_text(text) else "paragraph"
        blocks.append(
            {
                "block_type": "paragraph",
                "text": text,
                "raw_text": raw_text,
                "kind": kind,
            }
        )
        index += 1
    return blocks, html_signals


def _extract_document(
    content: bytes, paragraph_offset: int
) -> Tuple[List[Dict[str, Any]], List[str], List[Dict[str, Any]], Dict[str, Any]]:
    blocks, html_signals = _extract_document_blocks(content)
    paragraphs: List[Dict[str, Any]] = []
    headings: List[str] = []
    scene_breaks: List[Dict[str, Any]] = []
    for block in blocks:
        block_type = block.get("block_type")
        if block_type == "heading":
            text = _clean_heading(block.get("text"))
            if text:
                headings.append(text)
        elif block_type == "structural_scene_break":
            scene_breaks.append(
                {
                    "after_paragraph_index": paragraph_offset + len(paragraphs),
                    "source": str(block.get("source", "empty structural scene-break element")),
                }
            )
        elif block_type == "paragraph":
            paragraphs.append(
                {
                    "paragraph_id": "p-{:04d}".format(paragraph_offset + len(paragraphs) + 1),
                    "text": block["text"],
                    "raw_text": block["raw_text"],
                    "kind": block.get("kind", "paragraph"),
                }
            )
    return paragraphs, headings, scene_breaks, html_signals


def _element_text(element: Any) -> Tuple[str, str]:
    for br in element.find_all("br"):
        br.replace_with(_BR_SENTINEL)
    raw = element.get_text("", strip=False)
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw_text = raw.replace(_BR_SENTINEL, "\n").strip()
    parts = []
    for part in raw.split(_BR_SENTINEL):
        cleaned = _WHITESPACE_RE.sub(" ", part).strip()
        if cleaned:
            parts.append(cleaned)
    return "\n".join(parts), raw_text


def _clean_heading(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    cleaned = _WHITESPACE_RE.sub(" ", str(text)).strip()
    return cleaned or None


def _normalize_href(href: str) -> str:
    path = unquote(str(href)).split("#", 1)[0].split("?", 1)[0]
    path = path.replace("\\", "/").lstrip("/")
    while path.startswith("./"):
        path = path[2:]
    return posixpath.normpath(path)


def _resolve_spine_index(name: str, name_to_index: Dict[str, int]) -> Optional[int]:
    if name in name_to_index:
        return name_to_index[name]
    candidates = [
        index
        for document_name, index in name_to_index.items()
        if document_name.endswith("/" + name) or name.endswith("/" + document_name)
    ]
    return candidates[0] if len(candidates) == 1 else None


def _is_navigation_item(item: Any) -> bool:
    if getattr(item, "get_type", lambda: None)() == ITEM_NAVIGATION:
        return True
    properties = getattr(item, "properties", None) or []
    if "nav" in properties:
        return True
    return bool(_NAV_NAME_RE.search(_normalize_href(item.get_name())))


def _is_excluded_title(title: Optional[str]) -> bool:
    return bool(title and _EXCLUDED_TITLE_RE.search(title))


def _is_non_literary_document(name: str) -> bool:
    """Recognize structural documents by filename when no TOC entry exists."""
    stem = posixpath.splitext(posixpath.basename(str(name)))[0].casefold()
    tokens = [token for token in re.split(r"[^a-z0-9]+", stem) if token]
    joined = "".join(tokens)
    if joined in {
        "cover",
        "title",
        "titlepage",
        "copyright",
        "contents",
        "tableofcontents",
        "toc",
        "nav",
        "navigation",
        "dedication",
        "acknowledgments",
        "abouttheauthor",
        "aboutauthor",
        "othertitles",
        "alsoby",
        "nextreads",
        "backcover",
        "imprint",
        "colophon",
    }:
        return True
    return any(token.startswith("acknowledg") for token in tokens)


def _is_scene_break_text(text: str) -> bool:
    compact = text.strip()
    return bool(_SCENE_BREAK_RE.match(compact))


def _is_scene_break_div(element: Any) -> bool:
    classes = element.get("class") or []
    class_names = {str(name).lower() for name in classes}
    markers = {"section_break", "scene_break", "scene-break", "section-break", "sb"}
    if not class_names.intersection(markers):
        return False
    return not element.get_text("", strip=True).strip()


def _clamp_scene_breaks(
    scene_breaks: List[Dict[str, Any]], paragraph_count: int
) -> List[Dict[str, Any]]:
    clamped = []
    for marker in scene_breaks:
        index = marker.get("after_paragraph_index", 0)
        if not isinstance(index, int) or isinstance(index, bool):
            continue
        marker["after_paragraph_index"] = max(0, min(index, paragraph_count))
        clamped.append(marker)
    return _dedupe_dicts(clamped)


def _fallback_chapter(
    book: Any, spine_documents: Sequence[Dict[str, Any]], issues: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], set]:
    paragraphs: List[Dict[str, Any]] = []
    headings: List[str] = []
    scene_breaks: List[Dict[str, Any]] = []
    sources: List[str] = []
    covered = set()
    for document in spine_documents:
        if document["nav"]:
            continue
        covered.add(document["index"])
        sources.append(document["name"])
        try:
            new_paragraphs, new_headings, new_breaks = _extract_document(
                document["item"].get_content(), len(paragraphs)
            )
        except Exception as exc:
            issues.append(
                make_issue(
                    "error",
                    "document_extraction_failed",
                    "Could not extract fallback document text: {}.".format(exc),
                    location=document["name"],
                )
            )
            continue
        paragraphs.extend(new_paragraphs)
        headings.extend(new_headings)
        scene_breaks.extend(new_breaks)
    for number, paragraph in enumerate(paragraphs, start=1):
        paragraph["paragraph_id"] = "p-{:04d}".format(number)
    title = headings[0] if headings else None
    chapter = {
        "chapter_id": "ch-0001",
        "title": title,
        "headings": _dedupe_strings(headings),
        "source_documents": sources,
        "spine_start_index": spine_documents[0]["index"] if spine_documents else 0,
        "spine_end_index": (
            spine_documents[-1]["index"] + 1 if spine_documents else 0
        ),
        "scene_breaks": _clamp_scene_breaks(scene_breaks, len(paragraphs)),
        "paragraphs": paragraphs,
    }
    return [chapter], covered


def _fold_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().casefold()


def _dedupe_strings(values: Iterable[str]) -> List[str]:
    result: List[str] = []
    seen = set()
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _dedupe_by_document(values: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    seen = set()
    for value in values:
        document = str(value.get("document"))
        if document in seen:
            continue
        seen.add(document)
        result.append(value)
    return result


def _dedupe_dicts(values: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    seen = set()
    for value in values:
        key = tuple(sorted((str(key), str(item)) for key, item in value.items()))
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


def _status_from_issues(issues: Sequence[Dict[str, Any]]) -> str:
    if any(issue.get("severity") == "error" for issue in issues):
        return "error"
    if any(issue.get("severity") == "warning" for issue in issues):
        return "warning"
    return "ok"
