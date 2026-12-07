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


def build_epub2_single_document_chapters(path: Path) -> Path:
    """EPUB 2 book whose TOC spans one title page plus a multi-chapter body file."""
    book = epub.EpubBook()
    book.set_identifier("urn:uuid:novellm-fixture-intradoc")
    book.set_title("The Harbor Charter")
    book.set_language("en")
    book.add_author("C. Fixture")
    book.version = "2.0"

    titlepage = _document(
        book,
        "titlepage.xhtml",
        "Title Page",
        "<p>Publisher blurb for the invented harbor tale.</p>",
    )
    body = _document(
        book,
        "main.xhtml",
        "Start",
        "<p>Copyright synthetic fixture only.</p>"
        "<p>Dedication to invented readers everywhere.</p>"
        "<p>Prologue</p>"
        "<p>The tide turned before dawn and left the piers shining.</p>"
        "<p>Chapter 1</p>"
        "<p>Mara counted lanterns until the harbor master arrived.</p>"
        "<div class=\"scene_break\"></div>"
        "<p>She wrote the hour beside the first crate.</p>"
        "<h3>Chapter 2</h3>"
        "<p>By noon the charter fleet had returned with salted rope.</p>"
        "<p>Epilogue</p>"
        "<p>Years later the harbor bells still rang at dusk.</p>"
        "<p>About the Author</p>"
        "<p>C. Fixture writes invented nautical fiction and lives in Colorado.</p>"
        "<p>Also By C. Fixture</p>"
        "<p>Earlier invented novel one.</p>"
        "<p>Earlier invented novel two.</p>",
    )
    for item in (titlepage, body):
        book.add_item(item)
    book.toc = (epub.Link("titlepage.xhtml", "Start", "start"),)
    book.add_item(epub.EpubNcx())
    book.spine = [titlepage.id, body.id]
    epub.write_epub(str(path), book)
    _rewrite_package_version(path, "2.0")
    return path


def build_epub2_epigraph_chapter(path: Path) -> Path:
    book = epub.EpubBook()
    book.set_identifier("urn:uuid:novellm-fixture-epigraph")
    book.set_title("Epigraph Fixture")
    book.set_language("en")
    book.add_author("E. Fixture")
    book.version = "2.0"
    chapter = _document(
        book,
        "epigraph.xhtml",
        "Epigraph",
        '<p class="epigraph"><i>The invented tide turned quietly.</i></p>'
        '<p><i>—E. Fixture</i></p>',
    )
    book.add_item(chapter)
    book.toc = (epub.Link("epigraph.xhtml", "Epigraph", "epigraph"),)
    book.add_item(epub.EpubNcx())
    book.spine = [chapter.id]
    epub.write_epub(str(path), book)
    _rewrite_package_version(path, "2.0")
    return path


def build_epub2_welcome_hub_page(path: Path) -> Path:
    book = epub.EpubBook()
    book.set_identifier("urn:uuid:novellm-fixture-welcome-hub")
    book.set_title("Welcome Hub Fixture")
    book.set_language("en")
    book.add_author("W. Fixture")
    book.version = "2.0"
    hub = _document(
        book,
        "welcome.xhtml",
        "Welcome",
        '<p><a href="body.xhtml"><span>Begin Reading</span></a></p>'
        '<p><a href="toc.xhtml"><span>Table of Contents</span></a></p>'
        '<p><a href="copy.xhtml"><span>Copyright Page</span></a></p>',
    )
    book.add_item(hub)
    book.toc = (epub.Link("welcome.xhtml", "Welcome", "welcome"),)
    book.add_item(epub.EpubNcx())
    book.spine = [hub.id]
    epub.write_epub(str(path), book)
    _rewrite_package_version(path, "2.0")
    return path


def build_epub2_epilogue_publisher_nav(path: Path) -> Path:
    book = epub.EpubBook()
    book.set_identifier("urn:uuid:novellm-fixture-epilogue-nav")
    book.set_title("Epilogue Nav Fixture")
    book.set_language("en")
    book.add_author("N. Fixture")
    book.version = "2.0"
    epilogue = _document(
        book,
        "epilogue.xhtml",
        "Epilogue",
        "<h1>Epilogue</h1>"
        "<p>The harbor lamps burned through the storm.</p>"
        "<p>Mara closed the ledger and walked home alone.</p>"
        "<p><b>Contents</b></p>"
        '<p><a href="cover.xhtml"><span>Front Cover Image</span></a></p>'
        '<p><a href="also.xhtml"><span>Also by N. Fixture</span></a></p>'
        '<p><a href="copy.xhtml"><span>Copyright</span></a></p>',
    )
    book.add_item(epilogue)
    book.toc = (epub.Link("epilogue.xhtml", "Epilogue", "epilogue"),)
    book.add_item(epub.EpubNcx())
    book.spine = [epilogue.id]
    epub.write_epub(str(path), book)
    _rewrite_package_version(path, "2.0")
    return path


def build_epub2_drop_cap_and_roman_markers(path: Path) -> Path:
    """EPUB 2 document with publisher roman markers, drop caps, italic, and prose."""
    book = epub.EpubBook()
    book.set_identifier("urn:uuid:novellm-fixture-drop-cap")
    book.set_title("Drop Cap Fixture")
    book.set_language("en")
    book.add_author("D. Fixture")
    book.version = "2.0"

    chapter = _document(
        book,
        "chapter.xhtml",
        "Chapter",
        '<p class="x05-head-a"><span class="underline">i</span></p>'
        '<p class="x01-fm-front-sales-body-fl">On the invented quay the lamps burned low.</p>'
        '<p class="dropcap"><span class="underline">T</span></p>'
        '<p class="x01-fm-front-sales-body-fl">he tide rose before dawn.</p>'
        '<p><i>A standalone italic aside about the harbor bells.</i></p>'
        '<p>Elowen counted the crates and waited.</p>',
    )
    book.add_item(chapter)
    book.toc = (epub.Link("chapter.xhtml", "Chapter", "chapter"),)
    book.add_item(epub.EpubNcx())
    book.spine = [chapter.id]
    epub.write_epub(str(path), book)
    _rewrite_package_version(path, "2.0")
    return path


def build_epub2_epilogue_letter_author_signature(path: Path) -> Path:
    """EPUB 2 back matter split into a bibliographic author-name signature chapter."""
    book = epub.EpubBook()
    book.set_identifier("urn:uuid:novellm-fixture-author-signature")
    book.set_title("Harbor Epilogue Signature Fixture")
    book.set_language("en")
    book.add_author("Rivers, Morgan")
    book.version = "2.0"

    epilogue = _document(
        book,
        "epilogue.xhtml",
        "Epilogue",
        "<h1>Epilogue</h1><p>The harbor lamps burned until dawn.</p>",
    )
    letter = _document(
        book,
        "letter.xhtml",
        "Epilogue",
        "<p>Dear Reader,</p>"
        "<p>Thank you for reading this invented harbor tale.</p>"
        "<p>Warmly,</p>"
        "<p>Morgan Rivers</p>",
    )
    for item in (epilogue, letter):
        book.add_item(item)
    book.toc = (epub.Link("epilogue.xhtml", "Epilogue", "epilogue"),)
    book.add_item(epub.EpubNcx())
    book.spine = [epilogue.id, letter.id]
    epub.write_epub(str(path), book)
    _rewrite_package_version(path, "2.0")
    return path


def build_epub2_epilogue_post_story_section(path: Path) -> Path:
    """EPUB 2 book exercising in-story datelines vs post-story masthead splits."""
    book = epub.EpubBook()
    book.set_identifier("urn:uuid:novellm-fixture-post-story")
    book.set_title("Lantern Cove Dispatch")
    book.set_language("en")
    book.add_author("Alex Fixture")
    book.version = "2.0"

    titlepage = _document(book, "titlepage.xhtml", "Title Page", "<p>Fixture title page.</p>")
    body = _document(
        book,
        "main.xhtml",
        "Start",
        "<p>Epilogue</p>"
        "<p>The harbor office was quiet after midnight.</p>"
        "<p>The Lantern Cove Dispatch, 15 April 1820</p>"
        "<p>Mara laughed when the column named her cat the mayor.</p>"
        "<p>She folded the paper and tucked it into her coat.</p>"
        "<p>* * *</p>"
        "<p>At dawn she set her quill to paper and wrote.</p>"
        "<p>The Lantern Cove Dispatch</p>"
        "<p>22 April 1820</p>"
        "<p>Gentle Reader, the cove remained calm through the storm.</p>"
        "<p>ALEX FIXTURE learned to read on deck before learning to walk.</p>"
        "<p>The author of twelve invented novels for Test Press lives in Colorado.</p>",
    )
    for item in (titlepage, body):
        book.add_item(item)
    book.toc = (epub.Link("titlepage.xhtml", "Start", "start"),)
    book.add_item(epub.EpubNcx())
    book.spine = [titlepage.id, body.id]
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
