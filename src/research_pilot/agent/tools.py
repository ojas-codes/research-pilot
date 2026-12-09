"""Agent tools: JSON schemas for the model and validated Python implementations."""

from __future__ import annotations

import ast
import html
import json
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

from jsonschema import Draft202012Validator

from ..retrieval import KnowledgeBase

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "search_knowledge_base",
        "description": (
            "Search the knowledge base and return the most relevant passages, each with a chunk_id "
            "and its source (document > section). Optionally restrict the search to one document."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "description": "What to search for."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "description": "Default 5."},
                "document": {"type": "string", "description": "Optional doc_id from list_documents."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_chunk",
        "description": "Read a passage by chunk_id, optionally with the passages before and after it.",
        "input_schema": {
            "type": "object",
            "properties": {
                "chunk_id": {"type": "string"},
                "include_neighbors": {"type": "boolean", "description": "Default false."},
            },
            "required": ["chunk_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_documents",
        "description": "List every document in the knowledge base with its doc_id and title.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression: + - * / // % ** and parentheses.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string", "minLength": 1}},
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
]


def tool_schemas(streaming: bool = True) -> list[dict[str, Any]]:
    """Schemas as sent to the API. With streaming, inputs stream eagerly and we validate client-side."""
    return [{**s, "eager_input_streaming": True} if streaming else dict(s) for s in TOOL_SCHEMAS]


class ToolError(Exception):
    """Invalid tool input or a failed lookup. Reported to the model as ``is_error``."""


@dataclass
class ToolOutput:
    content: str
    chunk_ids: list[str] = field(default_factory=list)  # chunks the model saw in this output


_BIN_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}
_MAX_EXPR_LEN = 256
_MAX_AST_NODES = 64
_MAX_ABS_VALUE = 1e18


_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")


def safe_eval(expression: str) -> float:
    """Evaluate arithmetic by walking the AST. Names, attributes and arbitrary calls are rejected."""
    if len(expression) > _MAX_EXPR_LEN:
        raise ToolError(f"Expression too long (max {_MAX_EXPR_LEN} characters)")

    def _check_finite(val: float) -> float:
        if isinstance(val, float) and not math.isfinite(val):
            raise ToolError("Result is not finite")
        if abs(val) > _MAX_ABS_VALUE:
            raise ToolError("Result exceeds safe magnitude limit")
        return val

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return _check_finite(cast(float, node.value))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 64:
                    raise ToolError("Exponent too large")
                if abs(left) > 1 and abs(right) * math.log10(abs(left)) > 18:
                    raise ToolError("Result exceeds safe magnitude limit")
            return _check_finite(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _check_finite(_UNARY_OPS[type(node.op)](ev(node.operand)))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _SAFE_FUNCS
            and not node.keywords
            and node.args
        ):
            args = [ev(a) for a in node.args]
            fn = _SAFE_FUNCS[node.func.id]
            if node.func.id == "round":
                if len(args) > 2:
                    raise ToolError("round() takes 1 or 2 arguments")
                if len(args) == 2:
                    return _check_finite(float(round(args[0], int(args[1]))))
                return _check_finite(float(round(args[0])))
            if node.func.id == "abs" and len(args) != 1:
                raise ToolError("abs() takes exactly 1 argument")
            return _check_finite(float(fn(*args)))
        raise ToolError(f"Unsupported element in expression: {type(node).__name__}")

    try:
        normalized = _THOUSANDS_COMMA_RE.sub("", expression)
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as e:
        raise ToolError(f"Invalid expression: {e.msg}") from e
    if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
        raise ToolError("Expression too complex")
    try:
        return ev(tree)
    except ZeroDivisionError as e:
        raise ToolError("Division by zero") from e
    except OverflowError as e:
        raise ToolError("Numeric overflow") from e


def _format_number(x: float) -> str:
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    return f"{x:,}" if isinstance(x, int) else f"{x:,.6g}"


class ToolBox:
    def __init__(self, kb: KnowledgeBase, default_top_k: int = 5):
        self.kb = kb
        self.default_top_k = default_top_k
        self._validators = {s["name"]: Draft202012Validator(s["input_schema"]) for s in TOOL_SCHEMAS}
        self._handlers: dict[str, Callable[[dict[str, Any]], ToolOutput]] = {
            "search_knowledge_base": self._search,
            "read_chunk": self._read_chunk,
            "list_documents": self._list_documents,
            "calculator": self._calculator,
        }

    def validate(self, name: str, tool_input: Any) -> None:
        validator = self._validators.get(name)
        if validator is None:
            raise ToolError(f"Unknown tool: {name}")
        errors = sorted(validator.iter_errors(tool_input), key=lambda e: list(e.path))
        if errors:
            raise ToolError("Invalid input: " + "; ".join(e.message for e in errors[:3]))

    def run(self, name: str, tool_input: Any) -> ToolOutput:
        self.validate(name, tool_input)
        return self._handlers[name](tool_input)

    @staticmethod
    def _render(chunk_id: str, source: str, text: str, score: float | None = None) -> str:
        safe_id = html.escape(chunk_id, quote=True)
        safe_src = html.escape(source, quote=True)
        score_attr = f' score="{score:.3f}"' if score is not None else ""
        return f'<passage chunk_id="{safe_id}" source="{safe_src}"{score_attr}>\n{text}\n</passage>'

    def _search(self, inp: dict[str, Any]) -> ToolOutput:
        doc = inp.get("document")
        if doc and doc not in self.kb.document_stats():
            raise ToolError(f"Unknown document {doc!r}. Call list_documents for valid doc_ids.")
        hits = self.kb.search(inp["query"], k=inp.get("top_k", self.default_top_k), doc_filter=doc)
        if not hits:
            return ToolOutput("No matching passages. Try different or broader terms.")
        body = "\n".join(self._render(h.chunk.chunk_id, h.chunk.citation_label, h.chunk.text, h.score) for h in hits)
        return ToolOutput(body, [h.chunk.chunk_id for h in hits])

    def _read_chunk(self, inp: dict[str, Any]) -> ToolOutput:
        cid = inp["chunk_id"]
        if self.kb.get_chunk(cid) is None:
            raise ToolError(f"Unknown chunk_id {cid!r}")
        chunks = self.kb.neighbors(cid, 1) if inp.get("include_neighbors") else [self.kb.get_chunk(cid)]
        body = "\n".join(self._render(c.chunk_id, c.citation_label, c.text) for c in chunks if c)
        return ToolOutput(body, [c.chunk_id for c in chunks if c])

    def _list_documents(self, _inp: dict[str, Any]) -> ToolOutput:
        docs = [{"doc_id": d.doc_id, "title": d.title} for d in self.kb.documents]
        return ToolOutput(json.dumps(docs, indent=1))

    def _calculator(self, inp: dict[str, Any]) -> ToolOutput:
        return ToolOutput(_format_number(safe_eval(inp["expression"])))
