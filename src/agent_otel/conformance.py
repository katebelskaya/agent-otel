"""Checks finished spans against the pinned GenAI conventions (SPEC.md, section 8)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import SpanKind, StatusCode

from . import semconv as sc
from ._registry import REGISTRY_ATTRIBUTES, REGISTRY_ENUMS

_USAGE_KEYS = (
    sc.GEN_AI_USAGE_INPUT_TOKENS,
    sc.GEN_AI_USAGE_OUTPUT_TOKENS,
    sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    sc.GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS,
    sc.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
)


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    span_name: str
    span_id: str
    message: str

    def __str__(self) -> str:
        return f"[{self.rule} {self.severity}] {self.span_name}: {self.message}"


class _Checker:
    def __init__(self, capture_content: bool):
        self.capture_content = capture_content
        self.findings: list[Finding] = []

    def add(self, span: ReadableSpan, rule: str, message: str, severity: str = "error") -> None:
        span_id = f"{span.context.span_id:016x}" if span.context else ""
        self.findings.append(Finding(rule, severity, span.name, span_id, message))

    def check(self, span: ReadableSpan) -> None:
        attrs: Mapping[str, Any] = span.attributes or {}
        self.check_names(span, attrs)
        self.check_usage(span, attrs)
        if span.status.status_code == StatusCode.ERROR and sc.ERROR_TYPE not in attrs:
            self.add(span, "C6", "error status without error.type")
        operation = attrs.get(sc.GEN_AI_OPERATION_NAME)
        if operation is None:
            return
        if operation not in sc.OPERATIONS:
            self.add(span, "C1", f"gen_ai.operation.name {operation!r} is not in the pinned list")
            return
        if operation in sc.INFERENCE_OPERATIONS:
            self.check_inference(span, attrs, str(operation))
        elif operation in sc.INVOCATION_OPERATIONS:
            self.check_invocation(span, attrs, str(operation))
        elif operation == sc.Operation.EXECUTE_TOOL:
            self.check_tool(span, attrs)

    def check_names(self, span: ReadableSpan, attrs: Mapping[str, Any]) -> None:
        for key in attrs:
            if key.startswith("gen_ai.") and key not in REGISTRY_ATTRIBUTES:
                self.add(span, "C7", f"{key} is not in the pinned registry")
        if not self.capture_content:
            for key in sorted(sc.CONTENT_ATTRIBUTES & set(attrs)):
                self.add(span, "C8", f"{key} recorded while content capture is off")
        provider = attrs.get(sc.GEN_AI_PROVIDER_NAME)
        if provider is not None and provider not in REGISTRY_ENUMS[sc.GEN_AI_PROVIDER_NAME]:
            self.add(span, "C9", f"gen_ai.provider.name {provider!r} is a custom value", "warning")

    def check_usage(self, span: ReadableSpan, attrs: Mapping[str, Any]) -> None:
        values: dict[str, int] = {}
        for key in _USAGE_KEYS:
            if key not in attrs:
                continue
            value = attrs[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                self.add(span, "C5", f"{key}={value!r} is not a non-negative integer")
                continue
            values[key] = value
        cache = values.get(sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, 0) + values.get(
            sc.GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS, 0
        )
        if sc.GEN_AI_USAGE_INPUT_TOKENS in values and values[sc.GEN_AI_USAGE_INPUT_TOKENS] < cache:
            self.add(span, "C5", "input tokens are fewer than cache reads plus cache writes")
        reasoning = values.get(sc.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS, 0)
        if sc.GEN_AI_USAGE_OUTPUT_TOKENS in values and values[sc.GEN_AI_USAGE_OUTPUT_TOKENS] < reasoning:
            self.add(span, "C5", "output tokens are fewer than reasoning tokens")

    def check_inference(self, span: ReadableSpan, attrs: Mapping[str, Any], operation: str) -> None:
        model = attrs.get(sc.GEN_AI_REQUEST_MODEL)
        if not attrs.get(sc.GEN_AI_PROVIDER_NAME):
            self.add(span, "C2", "model call without gen_ai.provider.name")
        if not model:
            self.add(span, "C2", "model call without gen_ai.request.model")
        if span.kind not in (SpanKind.CLIENT, SpanKind.INTERNAL):
            self.add(span, "C2", f"model call with kind {span.kind.name}")
        expected = f"{operation} {model}" if model else operation
        if span.name != expected:
            self.add(span, "C2", f"name should be {expected!r}")

    def check_invocation(self, span: ReadableSpan, attrs: Mapping[str, Any], operation: str) -> None:
        name = attrs.get(sc.GEN_AI_AGENT_NAME)
        if not name:
            self.add(span, "C3", "invocation without gen_ai.agent.name")
        expected = f"{operation} {name}" if name else operation
        if span.name != expected:
            self.add(span, "C3", f"name should be {expected!r}")
        if span.kind == SpanKind.CLIENT:
            if operation != sc.Operation.INVOKE_AGENT:
                self.add(span, "C3", f"{operation} spans are INTERNAL")
            if not attrs.get(sc.GEN_AI_PROVIDER_NAME):
                self.add(span, "C3", "remote invoke_agent without gen_ai.provider.name")
        elif span.kind != SpanKind.INTERNAL:
            self.add(span, "C3", f"invocation with kind {span.kind.name}")

    def check_tool(self, span: ReadableSpan, attrs: Mapping[str, Any]) -> None:
        tool = attrs.get(sc.GEN_AI_TOOL_NAME)
        if not tool:
            self.add(span, "C4", "tool span without gen_ai.tool.name")
        elif span.name != f"execute_tool {tool}":
            self.add(span, "C4", f"name should be 'execute_tool {tool}'")
        if span.kind != SpanKind.INTERNAL:
            self.add(span, "C4", f"tool span with kind {span.kind.name}")
        mode = attrs.get(sc.GEN_AI_TRANSFER_MODE)
        target = attrs.get(sc.GEN_AI_TRANSFER_TARGET_NAME)
        if mode is not None and mode not in REGISTRY_ENUMS[sc.GEN_AI_TRANSFER_MODE]:
            self.add(span, "C4", f"gen_ai.transfer.mode {mode!r} is not in the enum")
        if (mode is None) != (target is None):
            self.add(span, "C4", "a transfer needs both gen_ai.transfer.mode and gen_ai.transfer.target.name")


def check_spans(spans: Iterable[ReadableSpan], *, capture_content: bool = False) -> list[Finding]:
    """Return every finding for the spans; an empty list means they conform."""
    checker = _Checker(capture_content)
    for span in spans:
        checker.check(span)
    return checker.findings


def summarize(findings: Iterable[Finding]) -> str:
    findings = list(findings)
    if not findings:
        return "0 findings"
    errors = sum(1 for f in findings if f.severity == "error")
    return f"{errors} errors, {len(findings) - errors} warnings"
