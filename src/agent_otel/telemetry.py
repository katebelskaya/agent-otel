"""The core API: spans that follow the pinned GenAI conventions, with usage, cost and metrics.

Integrations call the `start_*` and `end_*` methods from SDK callbacks. Application code can use the
context managers `invocation()`, `inference()` and `tool()` around a custom agent loop.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Lock
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.metrics import MeterProvider
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, TracerProvider

from . import content
from . import semconv as sc
from ._version import __version__
from .pricing import Cost, PricingTable
from .usage import Usage

CURRENT: Any = object()
"""Sentinel for `parent=`: use the current OpenTelemetry context (the default)."""

ParentLike = Span | Context | None


@dataclass
class _Record:
    kind: str
    start_ns: int
    operation: str
    request_model: str | None = None
    provider: str | None = None
    metric_attrs: dict[str, Any] = field(default_factory=dict)


class _Metrics:
    def __init__(self, meter_provider: MeterProvider):
        meter = meter_provider.get_meter("agent_otel", __version__, schema_url=sc.SCHEMA_URL)
        self.inference_duration = meter.create_histogram(
            sc.METRIC_INFERENCE_DURATION,
            unit="s",
            description="Duration of GenAI model calls.",
            explicit_bucket_boundaries_advisory=list(sc.DURATION_BUCKETS),
        )
        self.agent_duration = meter.create_histogram(
            sc.METRIC_INVOKE_AGENT_DURATION,
            unit="s",
            description="Duration of in-process agent, workflow and runner invocations.",
            explicit_bucket_boundaries_advisory=list(sc.AGENT_DURATION_BUCKETS),
        )
        self.client_agent_duration = meter.create_histogram(
            sc.METRIC_CLIENT_INVOKE_AGENT_DURATION,
            unit="s",
            description="Duration of out-of-process agent invocations.",
            explicit_bucket_boundaries_advisory=list(sc.AGENT_DURATION_BUCKETS),
        )
        self.tool_duration = meter.create_histogram(
            sc.METRIC_EXECUTE_TOOL_DURATION,
            unit="s",
            description="Duration of tool executions.",
            explicit_bucket_boundaries_advisory=list(sc.DURATION_BUCKETS),
        )
        self.tokens = {
            "input_tokens": meter.create_counter(sc.METRIC_USAGE_INPUT_TOKENS, unit="{token}"),
            "output_tokens": meter.create_counter(sc.METRIC_USAGE_OUTPUT_TOKENS, unit="{token}"),
            "cache_read_input_tokens": meter.create_counter(
                sc.METRIC_USAGE_CACHE_READ_INPUT_TOKENS, unit="{token}"
            ),
            "cache_write_input_tokens": meter.create_counter(
                sc.METRIC_USAGE_CACHE_WRITE_INPUT_TOKENS, unit="{token}"
            ),
            "reasoning_output_tokens": meter.create_counter(
                sc.METRIC_USAGE_REASONING_OUTPUT_TOKENS, unit="{token}"
            ),
        }
        self.cost = meter.create_counter(
            sc.METRIC_COST, unit="{USD}", description="Model cost in US dollars."
        )


def _set_error(span: Span, error: BaseException | str | None) -> str | None:
    if error is None:
        return None
    if isinstance(error, BaseException):
        error_type = type(error).__qualname__
        span.record_exception(error)
        message = str(error) or error_type
    else:
        error_type = str(error)
        message = error_type
    span.set_attribute(sc.ERROR_TYPE, error_type)
    span.set_status(Status(StatusCode.ERROR, message))
    return error_type


def _request_attributes(params: Mapping[str, Any] | None) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    for key, value in (params or {}).items():
        name = sc.REQUEST_PARAMS.get(key)
        if name is None or value is None:
            continue
        if isinstance(value, list | tuple):
            value = [str(item) for item in value]
        attrs[name] = value
    return attrs


class GenAITelemetry:
    """Creates GenAI spans, prices model calls and records metrics.

    Args:
        tracer_provider: where spans go; the global provider when omitted.
        meter_provider: optional; when given, the GenAI metrics and the cost counter are recorded.
        pricing: the pricing table; the default table (plus AGENT_OTEL_PRICING_FILE) when omitted.
        capture_content: True/False or a capture mode; when omitted, the environment variable
            OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT decides.
        max_content_chars: cut text parts of captured messages to this length.
        cost_attribute_aliases: extra attribute names that also receive the total cost of a model call.
    """

    def __init__(
        self,
        *,
        tracer_provider: TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
        pricing: PricingTable | None = None,
        capture_content: content.CaptureMode | str | bool | None = None,
        max_content_chars: int | None = None,
        cost_attribute_aliases: Sequence[str] = (),
    ):
        provider = tracer_provider or trace.get_tracer_provider()
        self.tracer = provider.get_tracer("agent_otel", __version__, schema_url=sc.SCHEMA_URL)
        self.pricing = pricing if pricing is not None else PricingTable.from_env()
        self.capture_mode = content.resolve_capture_mode(capture_content)
        self.max_content_chars = max_content_chars
        self.cost_attribute_aliases = tuple(cost_attribute_aliases)
        self._metrics = _Metrics(meter_provider) if meter_provider is not None else None
        self._records: dict[int, _Record] = {}
        self._lock = Lock()

    # ---------------------------------------------------------------- helpers

    @property
    def captures_content(self) -> bool:
        return content.on_spans(self.capture_mode)

    def _content(self, value: Any) -> Any:
        return content.to_any_value(content.truncate(content.to_any_value(value), self.max_content_chars))

    @staticmethod
    def _context(parent: Any) -> Context | None:
        if parent is CURRENT:
            return None
        if parent is None:
            return Context()
        if isinstance(parent, Context):
            return parent
        return trace.set_span_in_context(parent)

    def _start(
        self,
        name: str,
        kind: SpanKind,
        attrs: dict[str, Any],
        parent: Any,
        start_time: int | None,
        record: _Record,
    ) -> Span:
        record.start_ns = start_time if start_time is not None else time.time_ns()
        span = self.tracer.start_span(
            name, context=self._context(parent), kind=kind, attributes=attrs, start_time=record.start_ns
        )
        with self._lock:
            self._records[id(span)] = record
        return span

    def _finish(self, span: Span, end_time: int | None) -> tuple[_Record | None, float]:
        end_ns = end_time if end_time is not None else time.time_ns()
        with self._lock:
            record = self._records.pop(id(span), None)
        span.end(end_time=end_ns)
        duration = max(end_ns - record.start_ns, 0) / 1e9 if record else 0.0
        return record, duration

    # ------------------------------------------------------------ invocations

    def start_invocation(
        self,
        operation: str = sc.Operation.INVOKE_AGENT,
        name: str | None = None,
        *,
        kind: SpanKind = SpanKind.INTERNAL,
        provider: str | None = None,
        request_model: str | None = None,
        agent_id: str | None = None,
        description: str | None = None,
        version: str | None = None,
        conversation_id: str | None = None,
        request_params: Mapping[str, Any] | None = None,
        parent: Any = CURRENT,
        start_time: int | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> Span:
        """Start an `invoke_agent`, `invoke_workflow` or `invoke_runner` span."""
        op = str(operation)
        attrs: dict[str, Any] = {sc.GEN_AI_OPERATION_NAME: op}
        optional = {
            sc.GEN_AI_AGENT_NAME: name,
            sc.GEN_AI_PROVIDER_NAME: provider,
            sc.GEN_AI_REQUEST_MODEL: request_model,
            sc.GEN_AI_AGENT_ID: agent_id,
            sc.GEN_AI_AGENT_DESCRIPTION: description,
            sc.GEN_AI_AGENT_VERSION: version,
            sc.GEN_AI_CONVERSATION_ID: conversation_id,
        }
        attrs.update({key: value for key, value in optional.items() if value})
        attrs.update(_request_attributes(request_params))
        attrs.update(attributes or {})
        metric_attrs = {sc.GEN_AI_OPERATION_NAME: op}
        if name:
            metric_attrs[sc.GEN_AI_AGENT_NAME] = name
        if provider:
            metric_attrs[sc.GEN_AI_PROVIDER_NAME] = provider
        record = _Record("client_invocation" if kind == SpanKind.CLIENT else "invocation", 0, op)
        record.metric_attrs = metric_attrs
        return self._start(f"{op} {name}" if name else op, kind, attrs, parent, start_time, record)

    def end_invocation(
        self,
        span: Span,
        *,
        error: BaseException | str | None = None,
        output_messages: Sequence[Mapping[str, Any]] | None = None,
        finish_reasons: Sequence[str] | None = None,
        attributes: Mapping[str, Any] | None = None,
        end_time: int | None = None,
    ) -> None:
        if finish_reasons:
            span.set_attribute(sc.GEN_AI_RESPONSE_FINISH_REASONS, [str(r) for r in finish_reasons])
        if output_messages and self.captures_content:
            span.set_attribute(sc.GEN_AI_OUTPUT_MESSAGES, self._content(output_messages))
        if attributes:
            span.set_attributes(dict(attributes))
        error_type = _set_error(span, error)
        record, duration = self._finish(span, end_time)
        if self._metrics and record:
            attrs = dict(record.metric_attrs)
            if error_type:
                attrs[sc.ERROR_TYPE] = error_type
            histogram = (
                self._metrics.client_agent_duration
                if record.kind == "client_invocation"
                else self._metrics.agent_duration
            )
            histogram.record(duration, attrs)

    # -------------------------------------------------------------- inference

    def start_inference(
        self,
        model: str | None,
        provider: str,
        *,
        operation: str = sc.Operation.CHAT,
        request_params: Mapping[str, Any] | None = None,
        input_messages: Sequence[Mapping[str, Any]] | None = None,
        system_instructions: Sequence[Mapping[str, Any]] | None = None,
        conversation_id: str | None = None,
        server_address: str | None = None,
        server_port: int | None = None,
        kind: SpanKind = SpanKind.CLIENT,
        parent: Any = CURRENT,
        start_time: int | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> Span:
        """Start a model-call span named `{operation} {model}`."""
        op = str(operation)
        attrs: dict[str, Any] = {sc.GEN_AI_OPERATION_NAME: op, sc.GEN_AI_PROVIDER_NAME: provider}
        if model:
            attrs[sc.GEN_AI_REQUEST_MODEL] = model
        if conversation_id:
            attrs[sc.GEN_AI_CONVERSATION_ID] = conversation_id
        if server_address:
            attrs[sc.SERVER_ADDRESS] = server_address
            if server_port:
                attrs[sc.SERVER_PORT] = server_port
        attrs.update(_request_attributes(request_params))
        if self.captures_content:
            if input_messages:
                attrs[sc.GEN_AI_INPUT_MESSAGES] = self._content(input_messages)
            if system_instructions:
                attrs[sc.GEN_AI_SYSTEM_INSTRUCTIONS] = self._content(system_instructions)
        attrs.update(attributes or {})
        metric_attrs = {sc.GEN_AI_OPERATION_NAME: op, sc.GEN_AI_PROVIDER_NAME: provider}
        if model:
            metric_attrs[sc.GEN_AI_REQUEST_MODEL] = model
        record = _Record(
            "inference", 0, op, request_model=model, provider=provider, metric_attrs=metric_attrs
        )
        return self._start(f"{op} {model}" if model else op, kind, attrs, parent, start_time, record)

    def set_request_model(self, span: Span, model: str) -> None:
        """Name the model once it is known, for SDKs that report it after the call starts."""
        op: str = sc.Operation.CHAT.value
        with self._lock:
            record = self._records.get(id(span))
            if record is not None:
                record.request_model = model
                record.metric_attrs[sc.GEN_AI_REQUEST_MODEL] = model
                op = record.operation
        span.set_attribute(sc.GEN_AI_REQUEST_MODEL, model)
        span.update_name(f"{op} {model}")

    def end_inference(
        self,
        span: Span,
        *,
        usage: Usage | None = None,
        response_model: str | None = None,
        response_id: str | None = None,
        finish_reasons: Sequence[str] | None = None,
        output_messages: Sequence[Mapping[str, Any]] | None = None,
        error: BaseException | str | None = None,
        attributes: Mapping[str, Any] | None = None,
        end_time: int | None = None,
    ) -> Cost | None:
        """End a model-call span: response attributes, usage, cost and metrics. Returns the cost."""
        with self._lock:
            record = self._records.get(id(span))
        if response_model:
            span.set_attribute(sc.GEN_AI_RESPONSE_MODEL, response_model)
        if response_id:
            span.set_attribute(sc.GEN_AI_RESPONSE_ID, response_id)
        if finish_reasons:
            span.set_attribute(sc.GEN_AI_RESPONSE_FINISH_REASONS, [str(r) for r in finish_reasons])
        if output_messages and self.captures_content:
            span.set_attribute(sc.GEN_AI_OUTPUT_MESSAGES, self._content(output_messages))
        if attributes:
            span.set_attributes(dict(attributes))

        cost: Cost | None = None
        if usage is None:
            span.set_attribute(sc.PRICING_STATUS, "no_usage")
        else:
            span.set_attributes(usage.to_attributes())
            day = datetime.fromtimestamp(record.start_ns / 1e9, UTC) if record else None
            request_model = record.request_model if record else None
            cost = self.pricing.cost(response_model, usage, at=day) if response_model else None
            if cost is None:
                cost = self.pricing.cost(request_model, usage, at=day)
            if cost is None:
                span.set_attribute(sc.PRICING_STATUS, "unknown_model")
            else:
                total = round(float(cost.total_usd), 10)
                span.set_attributes(
                    {
                        sc.PRICING_STATUS: "priced",
                        sc.PRICING_KEY: cost.pricing_key,
                        sc.COST_TOTAL_USD: total,
                        sc.COST_INPUT_USD: round(float(cost.input_usd), 10),
                        sc.COST_OUTPUT_USD: round(float(cost.output_usd), 10),
                        sc.COST_CACHE_READ_USD: round(float(cost.cache_read_usd), 10),
                        sc.COST_CACHE_WRITE_USD: round(float(cost.cache_write_usd), 10),
                    }
                )
                for alias in self.cost_attribute_aliases:
                    span.set_attribute(alias, total)

        error_type = _set_error(span, error)
        record, duration = self._finish(span, end_time)
        if self._metrics and record:
            attrs = dict(record.metric_attrs)
            if error_type:
                attrs[sc.ERROR_TYPE] = error_type
            self._metrics.inference_duration.record(duration, attrs)
            if usage is not None:
                token_attrs = {k: v for k, v in attrs.items() if k != sc.ERROR_TYPE}
                for name, counter in self._metrics.tokens.items():
                    value = getattr(usage, name)
                    if value:
                        counter.add(value, token_attrs)
            if cost is not None:
                self._metrics.cost.add(
                    float(cost.total_usd), {k: v for k, v in attrs.items() if k != sc.ERROR_TYPE}
                )
        return cost

    # ------------------------------------------------------------------ tools

    def start_tool(
        self,
        name: str,
        *,
        call_id: str | None = None,
        tool_type: str | None = "function",
        description: str | None = None,
        agent_name: str | None = None,
        arguments: Any = None,
        conversation_id: str | None = None,
        transfer_mode: str | None = None,
        transfer_target: str | None = None,
        parent: Any = CURRENT,
        start_time: int | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> Span:
        """Start an `execute_tool` span; pass a transfer mode and target for agent transfers."""
        attrs: dict[str, Any] = {
            sc.GEN_AI_OPERATION_NAME: sc.Operation.EXECUTE_TOOL.value,
            sc.GEN_AI_TOOL_NAME: name,
        }
        optional = {
            sc.GEN_AI_TOOL_TYPE: tool_type,
            sc.GEN_AI_TOOL_CALL_ID: call_id,
            sc.GEN_AI_TOOL_DESCRIPTION: description,
            sc.GEN_AI_AGENT_NAME: agent_name,
            sc.GEN_AI_CONVERSATION_ID: conversation_id,
            sc.GEN_AI_TRANSFER_MODE: str(transfer_mode) if transfer_mode else None,
            sc.GEN_AI_TRANSFER_TARGET_NAME: transfer_target,
        }
        attrs.update({key: value for key, value in optional.items() if value})
        if arguments is not None and self.captures_content:
            attrs[sc.GEN_AI_TOOL_CALL_ARGUMENTS] = self._content(arguments)
        attrs.update(attributes or {})
        metric_attrs = {sc.GEN_AI_OPERATION_NAME: sc.Operation.EXECUTE_TOOL.value, sc.GEN_AI_TOOL_NAME: name}
        if tool_type:
            metric_attrs[sc.GEN_AI_TOOL_TYPE] = tool_type
        record = _Record("tool", 0, sc.Operation.EXECUTE_TOOL.value, metric_attrs=metric_attrs)
        return self._start(f"execute_tool {name}", SpanKind.INTERNAL, attrs, parent, start_time, record)

    @staticmethod
    def mark_transfer(span: Span, mode: str, target: str | None) -> None:
        """Apply the transfer refinement to a tool span that turned out to hand work to another agent."""
        span.set_attribute(sc.GEN_AI_TRANSFER_MODE, str(mode))
        if target:
            span.set_attribute(sc.GEN_AI_TRANSFER_TARGET_NAME, target)

    def end_tool(
        self,
        span: Span,
        *,
        result: Any = None,
        error: BaseException | str | None = None,
        attributes: Mapping[str, Any] | None = None,
        end_time: int | None = None,
    ) -> None:
        if result is not None and error is None and self.captures_content:
            span.set_attribute(sc.GEN_AI_TOOL_CALL_RESULT, self._content(result))
        if attributes:
            span.set_attributes(dict(attributes))
        error_type = _set_error(span, error)
        record, duration = self._finish(span, end_time)
        if self._metrics and record:
            attrs = dict(record.metric_attrs)
            if error_type:
                attrs[sc.ERROR_TYPE] = error_type
            self._metrics.tool_duration.record(duration, attrs)

    # ------------------------------------------------------------ other spans

    def start_span(
        self,
        name: str,
        *,
        kind: SpanKind = SpanKind.INTERNAL,
        parent: Any = CURRENT,
        start_time: int | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> Span:
        """A span outside the GenAI operations (for example a guardrail), parented like the others."""
        return self._start(name, kind, dict(attributes or {}), parent, start_time, _Record("span", 0, ""))

    def end_span(
        self,
        span: Span,
        *,
        error: BaseException | str | None = None,
        attributes: Mapping[str, Any] | None = None,
        end_time: int | None = None,
    ) -> None:
        if attributes:
            span.set_attributes(dict(attributes))
        _set_error(span, error)
        self._finish(span, end_time)

    # --------------------------------------------------------- context managers

    @contextmanager
    def invocation(
        self, operation: str = sc.Operation.INVOKE_AGENT, name: str | None = None, **kwargs: Any
    ) -> Iterator[InvocationHandle]:
        span = self.start_invocation(operation, name, **kwargs)
        handle = InvocationHandle(span)
        token = otel_context.attach(trace.set_span_in_context(span))
        error: BaseException | None = None
        try:
            yield handle
        except BaseException as exc:
            error = exc
            raise
        finally:
            otel_context.detach(token)
            self.end_invocation(span, error=error, **handle.end_kwargs)

    @contextmanager
    def inference(self, model: str | None, provider: str, **kwargs: Any) -> Iterator[InferenceHandle]:
        span = self.start_inference(model, provider, **kwargs)
        handle = InferenceHandle(span)
        token = otel_context.attach(trace.set_span_in_context(span))
        error: BaseException | None = None
        try:
            yield handle
        except BaseException as exc:
            error = exc
            raise
        finally:
            otel_context.detach(token)
            self.end_inference(span, error=error, **handle.end_kwargs)

    @contextmanager
    def tool(self, name: str, **kwargs: Any) -> Iterator[ToolHandle]:
        span = self.start_tool(name, **kwargs)
        handle = ToolHandle(span)
        token = otel_context.attach(trace.set_span_in_context(span))
        error: BaseException | None = None
        try:
            yield handle
        except BaseException as exc:
            error = exc
            raise
        finally:
            otel_context.detach(token)
            self.end_tool(span, error=error, **handle.end_kwargs)


class InvocationHandle:
    def __init__(self, span: Span):
        self.span = span
        self.end_kwargs: dict[str, Any] = {}

    def set_output(
        self,
        output_messages: Sequence[Mapping[str, Any]] | None = None,
        finish_reasons: Sequence[str] | None = None,
    ) -> None:
        self.end_kwargs.update(output_messages=output_messages, finish_reasons=finish_reasons)


class InferenceHandle:
    def __init__(self, span: Span):
        self.span = span
        self.end_kwargs: dict[str, Any] = {}

    def record(
        self,
        *,
        usage: Usage | None = None,
        response_model: str | None = None,
        response_id: str | None = None,
        finish_reasons: Sequence[str] | None = None,
        output_messages: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self.end_kwargs.update(
            usage=usage,
            response_model=response_model,
            response_id=response_id,
            finish_reasons=finish_reasons,
            output_messages=output_messages,
        )


class ToolHandle:
    def __init__(self, span: Span):
        self.span = span
        self.end_kwargs: dict[str, Any] = {}

    def set_result(self, result: Any) -> None:
        self.end_kwargs["result"] = result

    def mark_transfer(self, mode: str, target: str | None) -> None:
        GenAITelemetry.mark_transfer(self.span, mode, target)
