# Sample corpus

`sample.txt` is a short synthetic English text written for NovelLM M1. It was composed for this project and is not copied from a book or used under a book's copyright. It contains several paragraphs so whitespace and paragraph boundaries are represented during character-level experiments.

The corpus loader decodes UTF-8 and changes CRLF or CR line endings to LF. It otherwise preserves the text exactly, including blank lines and spaces.
