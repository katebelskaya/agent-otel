"""Text rendering of span trees, for the console and the demo."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import StatusCode

from . import semconv as sc


def _label(span: ReadableSpan) -> str:
    attrs: Any = span.attributes or {}
    parts = [span.name]
    if span.kind.name != "INTERNAL":
        parts.append(f"[{span.kind.name.lower()}]")
    if sc.GEN_AI_USAGE_INPUT_TOKENS in attrs:
        usage = f"in={attrs[sc.GEN_AI_USAGE_INPUT_TOKENS]} out={attrs.get(sc.GEN_AI_USAGE_OUTPUT_TOKENS, 0)}"
        if attrs.get(sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS):
            usage += f" cached={attrs[sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS]}"
        parts.append(usage)
    if sc.COST_TOTAL_USD in attrs:
        parts.append(f"${attrs[sc.COST_TOTAL_USD]:.6f}")
    if sc.GEN_AI_TRANSFER_TARGET_NAME in attrs:
        parts.append(f"-> {attrs[sc.GEN_AI_TRANSFER_TARGET_NAME]} ({attrs.get(sc.GEN_AI_TRANSFER_MODE)})")
    if span.status.status_code == StatusCode.ERROR:
        parts.append(f"ERROR {attrs.get(sc.ERROR_TYPE, '')}".rstrip())
    return "  ".join(parts)


def render_tree(spans: Iterable[ReadableSpan]) -> str:
    """One indented tree per trace, children in start order."""
    spans = sorted(spans, key=lambda s: (s.start_time or 0, s.name))
    ids = {span.context.span_id for span in spans if span.context}
    children: dict[int, list[ReadableSpan]] = defaultdict(list)
    roots: list[ReadableSpan] = []
    for span in spans:
        parent = span.parent.span_id if span.parent and span.parent.is_valid else None
        if parent is not None and parent in ids:
            children[parent].append(span)
        else:
            roots.append(span)

    lines: list[str] = []

    def walk(span: ReadableSpan, prefix: str, last: bool, top: bool) -> None:
        connector = "" if top else ("└─ " if last else "├─ ")
        lines.append(f"{prefix}{connector}{_label(span)}")
        kids = children.get(span.context.span_id, [])
        extension = "" if top else ("   " if last else "│  ")
        for index, child in enumerate(kids):
            walk(child, prefix + extension, index == len(kids) - 1, False)

    for root in roots:
        walk(root, "", True, True)
    return "\n".join(lines)
