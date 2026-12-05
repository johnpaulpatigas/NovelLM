"""Shared constants and small helpers for literary corpus processing."""

from typing import Any, Dict, List, Optional

SCHEMA_VERSION = 1
PROCESSOR_NAME = "novellm-corpus"
PROCESSOR_VERSION = "1.0.0"
CLEANING_POLICY_VERSION = 1

ERROR = "error"
WARNING = "warning"
INFO = "info"
SEVERITIES = (ERROR, WARNING, INFO)

ROLE_NARRATIVE = "narrative"
ROLE_STRUCTURAL = "structural"
ROLE_SUPPLEMENTARY = "supplementary"
ROLE_UNKNOWN = "unknown"
CONTENT_ROLES = (ROLE_NARRATIVE, ROLE_STRUCTURAL, ROLE_SUPPLEMENTARY, ROLE_UNKNOWN)

WORD_TOKENIZATION_METHOD = (
    "Unicode letters with internal apostrophes or hyphens; statistics lowercase "
    "word forms; digits and standalone punctuation are not words"
)

CLEANING_POLICY = (
    "Decode HTML entities, remove markup while retaining its text, exclude "
    "navigation/cover/rights metadata documents, normalize CRLF/CR to LF, "
    "collapse ASCII whitespace inside blocks, preserve non-breaking spaces and "
    "explicit <br> line breaks, drop empty structural blocks, and keep both raw "
    "and normalized paragraph text. No spelling, grammar, case, punctuation, "
    "or dialogue rewriting is performed."
)


def make_issue(
    severity: str,
    code: str,
    message: str,
    location: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one explicit extraction or validation issue."""
    if severity not in SEVERITIES:
        raise ValueError("Unknown issue severity {!r}.".format(severity))
    issue: Dict[str, Any] = {
        "severity": severity,
        "code": code,
        "message": message,
    }
    if location is not None:
        issue["location"] = location
    return issue


def issue_status(issues: List[Dict[str, Any]]) -> str:
    """Return the aggregate status for a list of issues."""
    severities = {issue.get("severity") for issue in issues}
    if ERROR in severities:
        return ERROR
    if WARNING in severities:
        return WARNING
    return "ok"


def count_severity(issues: List[Dict[str, Any]], severity: str) -> int:
    """Count issues of one severity."""
    return sum(1 for issue in issues if issue.get("severity") == severity)
