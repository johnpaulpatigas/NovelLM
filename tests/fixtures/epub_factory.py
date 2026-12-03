"""Builders for original synthetic EPUB fixtures used by corpus tests.

All prose here is invented for NovelLM and is not taken from any published
book.  The builders deliberately exercise both EPUB 2 (NCX plus heading-only
chapter documents) and EPUB 3 (navigation document) packaging.
"""

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from ebooklib import epub

PROLOGUE_TITLE = "Prologue"
CHAPTER_TITLES = (
    ("Chapter One", "The Quiet Door"),
    ("Chapter Two", "Rain on the Archive"),
)
EPILOGUE_TITLE = "Epilogue"

_CHAPTER_BODY = {
    "Chapter One": (
        "Elowen found the door ajar and the lamp still burning.",
        "She set her satchel on the table, listened to the rain, and waited.",
        "The archive had no clock, so she counted the drops instead.",
    ),
    "Chapter Two": (
        "By morning the storm had carried the roof tiles into the lane.",
        "Mister Vaskerly arrived with a ladder and a borrowed hammer.",
        "They worked until the light failed, saying little.",
    ),
}


def build_epub2(path: Path) -> Path:
    """Write a small EPUB 2 book whose chapter headings live in own files."""
    book = epub.EpubBook()
    book.set_identifier("urn:uuid:novellm-fixture-epub2")
    book.set_title("The Lantern Archive")
    book.set_language("en")
    book.add_author("A. Fixture")
    book.add_metadata("DC", "publisher", "NovelLM Test Press")
    book.add_metadata("DC", "date", "2020-01-01")
    book.version = "2.0"

    items: List[epub.EpubHtml] = []
    items.append(_document(book, "cover.xhtml", "Cover", "<h1>Cover</h1>"))
    items.append(
        _document(
            book,
            "title.xhtml",
            "Title Page",
            "<h1>The Lantern Archive</h1><p>A. Fixture</p>",
        )
    )
    items.append(
        _document(
            book,
            "copyright.xhtml",
            "Copyright",
            "<h1>Copyright</h1><p>Original synthetic fixture text.</p>",
        )
    )
    items.append(
        _document(
            book,
            "prologue.xhtml",
            PROLOGUE_TITLE,
            "<h1>Prologue</h1><p>The lamp had burned all night.</p>",
        )
    )

    chapter_links: List[Tuple[epub.Link, str]] = []
    for index, (heading, subtitle) in enumerate(CHAPTER_TITLES, start=1):
        heading_name = "chapter{}_title.xhtml".format(index)
        content_name = "chapter{}_body.xhtml".format(index)
        heading_item = _document(
            book,
            heading_name,
            heading,
            "<h2>{}</h2>".format(heading),
        )
        paragraphs = "".join(
            "<p>{}</p>".format(paragraph)
            for paragraph in _CHAPTER_BODY[heading]
        )
        content_item = _document(
            book,
            content_name,
            subtitle,
            "<h2>{}</h2>{}<p>One line<br/>and another.</p>"
            "<div class=\"scene_break\"></div><p>Later that week, "
            "the bell rang twice.</p>".format(subtitle, paragraphs),
        )
        items.extend([heading_item, content_item])
        chapter_links.append((epub.Link(heading_name, heading, "chapter{}".format(index)), subtitle))

    items.append(
        _document(
            book,
            "epilogue.xhtml",
            EPILOGUE_TITLE,
            "<h1>Epilogue</h1><p>The archive kept its promise, and the door "
            "stayed open.</p>",
        )
    )
    items.append(
        _document(
            book,
            "acknowledgments.xhtml",
            "Acknowledgments",
            "<h1>Acknowledgments</h1><p>Thanks to the readers of the archive.</p>",
        )
    )
    items.append(
        _document(
            book,
            "backcover.xhtml",
            "Back Cover",
            "<h1>Back Cover</h1><p>A fictional back cover.</p>",
        )
    )

    for item in items:
        book.add_item(item)

    book.toc = tuple(
        [epub.Link("prologue.xhtml", PROLOGUE_TITLE, "prologue")]
        + [link for link, _ in chapter_links]
        + [epub.Link("epilogue.xhtml", EPILOGUE_TITLE, "epilogue")]
    )
    book.add_item(epub.EpubNcx())
    book.spine = [item.id for item in items[:4]] + [
        item.id for item in items[4:-3]
    ] + [items[-3].id, items[-2].id, items[-1].id]
    epub.write_epub(str(path), book)
    _rewrite_package_version(path, "2.0")
    return path


def build_epub3(path: Path) -> Path:
    """Write a small EPUB 3 book with a navigation document and front matter."""
    book = epub.EpubBook()
    book.set_identifier("urn:uuid:novellm-fixture-epub3")
    book.set_title("Bells in the Low Field")
    book.set_language("en-US")
    book.add_author("B. Fixture")
    book.add_metadata("DC", "publisher", "NovelLM Test Press")
    book.add_metadata("DC", "date", "2021-02-02")

    cover = _document(book, "cover.xhtml", "Cover", "<h1>Cover</h1>")
    title = _document(book, "title.xhtml", "Title Page", "<h1>Bells in the Low Field</h1>")
    copyright_page = _document(
        book, "copyright.xhtml", "Copyright", "<h1>Copyright</h1><p>Synthetic fixture.</p>"
    )
    epigraph = _document(
        book,
        "epigraph.xhtml",
        "Epigraph",
        "<div class=\"epigraph\"><p>Invented for NovelLM.</p></div>",
    )
    truth = _document(
        book,
        "truth.xhtml",
        "The Truth",
        "<h1>The Truth</h1><p>Every invented town keeps one invented secret.</p>",
    )
    chapter_one = _document(
        book,
        "chapter1.xhtml",
        "Chapter 1: The Field",
        "<h1>Chapter 1: The Field</h1>"
        "<p>The low field held water like a shallow bowl.</p>"
        "<p>Elowen crossed it before the bells began.</p>",
    )
    chapter_two = _document(
        book,
        "chapter2.xhtml",
        "Chapter 2: The Bell",
        "<h1>Chapter 2: The Bell</h1>"
        "<p>The bell had no clapper, yet it rang.</p>"
        "<p>She wrote the hour in the margin and closed the book.</p>",
    )
    epilogue = _document(
        book,
        "epilogue.xhtml",
        EPILOGUE_TITLE,
        "<h1>Epilogue</h1><p>Years later, the field was dry.</p>",
    )
    dedication = _document(
        book, "dedication.xhtml", "Dedication", "<p>For the invented.</p>"
    )
    acknowledgments = _document(
        book,
        "acknowledgments.xhtml",
        "Acknowledgments",
        "<h1>Acknowledgments</h1><p>Thanks to no one in particular.</p>",
    )
    about = _document(
        book, "about.xhtml", "About the Author", "<h1>About the Author</h1><p>B. Fixture.</p>"
    )

    items = [
        cover,
        title,
        copyright_page,
        epigraph,
        truth,
        chapter_one,
        chapter_two,
        epilogue,
        dedication,
        acknowledgments,
        about,
    ]
    for item in items:
        book.add_item(item)
    nav = epub.EpubNav()
    book.add_item(nav)

    book.toc = (
        epub.Link("epigraph.xhtml", "Epigraph", "epigraph"),
        epub.Link("truth.xhtml", "The Truth", "truth"),
        epub.Link("chapter1.xhtml", "Chapter 1: The Field", "chapter1"),
        epub.Link("chapter2.xhtml", "Chapter 2: The Bell", "chapter2"),
        epub.Link("epilogue.xhtml", EPILOGUE_TITLE, "epilogue"),
        epub.Link("dedication.xhtml", "Dedication", "dedication"),
        epub.Link("acknowledgments.xhtml", "Acknowledgments", "acknowledgments"),
        epub.Link("about.xhtml", "About the Author", "about"),
    )
    book.spine = [item.id for item in items[:3]] + [nav.id] + [
        item.id for item in items[3:]
    ]
    epub.write_epub(str(path), book)
    return path


def _rewrite_package_version(path: Path, version: str) -> None:
    """Downgrade EbookLib's always-EPUB-3 package declaration for EPUB 2 tests."""
    import re
    import shutil
    import tempfile
    import zipfile

    with zipfile.ZipFile(path, "r") as archive:
        entries = [(info, archive.read(info.filename)) for info in archive.infolist()]
    descriptor, temporary_name = tempfile.mkstemp(suffix=".epub", dir=str(path.parent))
    import os

    os.close(descriptor)
    try:
        with zipfile.ZipFile(temporary_name, "w", zipfile.ZIP_DEFLATED) as archive:
            for info, content in entries:
                if info.filename == "mimetype":
                    archive.writestr(info, content, compress_type=zipfile.ZIP_STORED)
                elif info.filename.endswith(".opf"):
                    content = re.sub(
                        rb'version="3\.0"',
                        'version="{}"'.format(version).encode("ascii"),
                        content,
                        count=1,
                    )
                    archive.writestr(info, content)
                else:
                    archive.writestr(info, content)
        shutil.move(temporary_name, path)
    finally:
        if Path(temporary_name).exists():
            Path(temporary_name).unlink()


def _document(book: epub.EpubBook, name: str, title: str, body: str) -> epub.EpubHtml:
    item = epub.EpubHtml(title=title, file_name=name, lang="en")
    item.content = (
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>"
        "<!DOCTYPE html>"
        "<html xmlns=\"http://www.w3.org/1999/xhtml\">"
        "<head><title>{}</title></head><body>{}</body></html>".format(title, body)
    )
    return item
