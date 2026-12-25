from collections import deque
from dataclasses import dataclass
from typing import Literal

import torch
from tree_sitter import Language, Node, Parser, Tree
import tree_sitter_c
import tree_sitter_c_sharp
import tree_sitter_cpp
import tree_sitter_go
import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_php
import tree_sitter_python

SupportedLanguage = Literal[
    "Python", "Java", "C++", "C#", "C", "PHP", "JavaScript", "Go"
]

LANGUAGE_MAP: dict[SupportedLanguage, Language] = {
    "Python": Language(tree_sitter_python.language()),
    "Java": Language(tree_sitter_java.language()),
    "C++": Language(tree_sitter_cpp.language()),
    "C#": Language(tree_sitter_c_sharp.language()),
    "C": Language(tree_sitter_c.language()),
    "PHP": Language(tree_sitter_php.language_php()),
    "JavaScript": Language(tree_sitter_javascript.language()),
    "Go": Language(tree_sitter_go.language()),
}

_LANGUAGE_ALIASES: dict[str, SupportedLanguage] = {
    "python": "Python",
    "py": "Python",
    "java": "Java",
    "c++": "C++",
    "cpp": "C++",
    "cxx": "C++",
    "c#": "C#",
    "csharp": "C#",
    "c_sharp": "C#",
    "cs": "C#",
    "c": "C",
    "php": "PHP",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "go": "Go",
    "golang": "Go",
}

_PARSERS: dict[SupportedLanguage, Parser] = {}


def normalize_language(language: str | None) -> SupportedLanguage | None:
    """Normalize language name to a supported tree-sitter grammar key."""
    if not language:
        return None
    if language in LANGUAGE_MAP:
        return language  # type: ignore[return-value]
    return _LANGUAGE_ALIASES.get(language.strip().lower())


def _get_parser(language: SupportedLanguage) -> Parser:
    parser = _PARSERS.get(language)
    if parser is None:
        parser = Parser(LANGUAGE_MAP[language])
        _PARSERS[language] = parser
    return parser


def _parse_code(code: str, language: SupportedLanguage) -> Tree:
    parser = _get_parser(language)
    return parser.parse(code.encode("utf-8", errors="replace"))


@dataclass
class GraphData:
    """Minimal graph container compatible with GraphV1EmbLarge."""

    x: torch.Tensor
    edge_index: torch.Tensor

    def to(self, device: torch.device) -> "GraphData":
        return GraphData(x=self.x.to(device), edge_index=self.edge_index.to(device))


def create_graph(
    code: str,
    language: str,
    max_node_type_id: int = 65536,
    max_ast_nodes: int = 8192,
) -> GraphData | None:
    """Parse source code into a bidirectional PyTorch Geometric AST graph."""
    norm_lang = normalize_language(language)
    if norm_lang is None or not code or not code.strip():
        return None

    tree = _parse_code(code, norm_lang)
    root = tree.root_node
    if root is None:
        return None

    edges: list[tuple[int, int]] = []
    depths: list[float] = []
    num_children: list[float] = []
    type_ids: list[float] = []
    is_named: list[float] = []
    lengths: list[float] = []

    queue: deque[tuple[Node, int | None, int]] = deque([(root, None, 0)])

    while queue and len(depths) < max_ast_nodes:
        node, parent_gid, depth = queue.popleft()
        gid = len(depths)

        kind_id = node.kind_id
        if kind_id < 0 or kind_id >= max_node_type_id:
            kind_id = 0

        depths.append(float(depth))
        num_children.append(float(len(node.children)))
        type_ids.append(float(kind_id))
        is_named.append(1.0 if node.is_named else 0.0)
        lengths.append(float(max(0, node.end_byte - node.start_byte)))

        if parent_gid is not None:
            edges.append((parent_gid, gid))
            edges.append((gid, parent_gid))

        if len(depths) + len(queue) < max_ast_nodes:
            for child in node.children:
                queue.append((child, gid, depth + 1))

    if not depths:
        return None

    x = torch.tensor(
        [type_ids, depths, num_children, is_named, lengths],
        dtype=torch.float32,
    ).t().contiguous()

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    return GraphData(x=x, edge_index=edge_index)
