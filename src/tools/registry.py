"""Shared context so every tool can take just two strings: (column of Table 1, column of Table 2).

The profile node fills this once; tools look up file paths and column profiles here instead of
making the LLM pass paths around (fewer tokens, fewer ways to get an argument wrong).
"""
from dataclasses import dataclass, field


@dataclass
class TableContext:
    path1: str = ""
    path2: str = ""
    profile1: dict = field(default_factory=dict)
    profile2: dict = field(default_factory=dict)

    def path(self, table: int) -> str:
        return self.path1 if table == 1 else self.path2

    def profile(self, table: int) -> dict:
        return self.profile1 if table == 1 else self.profile2

    def column(self, table: int, name: str) -> dict:
        cols = self.profile(table).get("columns", {})
        if name not in cols:
            raise ValueError(f"Table {table} has no column {name!r}. Available: {list(cols)}")
        return cols[name]


ctx = TableContext()


def setContext(path1: str, path2: str, profile1: dict, profile2: dict) -> None:
    ctx.path1, ctx.path2 = path1, path2
    ctx.profile1, ctx.profile2 = profile1, profile2
