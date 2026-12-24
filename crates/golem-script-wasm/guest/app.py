"""Runs one program: its last expression is its value, and what it prints is kept."""

import ast
import collections
import datetime
import decimal
import itertools
import json
import math
import re
import statistics
import sys

import wit_world
from wit_world.imports import host

import sdk

MAX_STDOUT = 64 * 1024


class _Stdout:
    """Keeps at most MAX_STDOUT characters of what the program prints."""

    def __init__(self):
        self.parts = []
        self.size = 0
        self.truncated = False

    def write(self, s):
        room = MAX_STDOUT - self.size
        if len(s) > room:
            s = s[: max(room, 0)]
            self.truncated = True
        self.parts.append(s)
        self.size += len(s)
        return len(s)

    def flush(self):
        pass

    def text(self):
        out = "".join(self.parts)
        return out + "\n[output truncated]" if self.truncated else out


def _compile(src):
    tree = ast.parse(src, "<program>")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body[-1]
        tree.body[-1] = ast.Assign(targets=[ast.Name("_result", ast.Store())], value=last.value)
        ast.fix_missing_locations(tree)
    return compile(tree, "<program>", "exec")


def _plain(v):
    """A JSON value for anything a program might return."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, sdk.Frame):
        return [_plain(r) for r in v.rows()]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_plain(x) for x in v]
    if isinstance(v, (datetime.date, datetime.datetime, datetime.time)):
        return v.isoformat()
    if isinstance(v, decimal.Decimal):
        return float(v)
    return str(v)


def _globals():
    g = {
        "__name__": "__main__",
        "collections": collections,
        "datetime": datetime,
        "decimal": decimal,
        "itertools": itertools,
        "json": json,
        "math": math,
        "re": re,
        "statistics": statistics,
        "sql": sdk.sql,
        "table": sdk.table,
        "Frame": sdk.Frame,
        "FrameError": sdk.FrameError,
    }
    for name in host.capabilities():
        g.setdefault(name, sdk.capability(name))
    return g


class WitWorld(wit_world.WitWorld):
    def run(self, src: str) -> str:
        out = _Stdout()
        sys.stdout = out
        sys.stderr = out
        try:
            g = _globals()
            exec(_compile(src), g)
            value = _plain(g.get("_result"))
            return json.dumps({"ok": True, "value": value, "stdout": out.text()})
        except BaseException as e:
            error = f"{type(e).__name__}: {e}"[:4000]
            return json.dumps({"ok": False, "error": error, "stdout": out.text()})
