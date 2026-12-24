"""What a program can reach: capabilities, tables, and SQL over them.

Every function here is a host call; the session judges each one. Records
stay on the host as frames, and only the rows a program asks for come in.
"""

import json
import re
import sys

from wit_world.imports import host


class FrameError(Exception):
    """A frame request the host refused or could not run."""


class Column(list):
    """One column of a frame, as a list of values."""


def _dumps(value):
    return json.dumps(value, default=str)


def _fetch(request):
    reply = json.loads(host.fetch(_dumps(request)))
    if "error" in reply:
        raise FrameError(reply["error"])
    return reply


class Frame:
    """Rows held by the host.

    Query frames with ``sql()``; reading one (``len``, iteration, indexing)
    brings its rows into the program, up to the fetch limit.
    """

    def __init__(self, reply):
        self._h = reply["h"]
        self._names = list(reply.get("names", []))
        self._height = reply.get("height")
        self._cols = reply.get("cols")

    def _get(self):
        if self._cols is None:
            reply = _fetch({"h": self._h})
            self._names = reply["names"]
            self._height = reply["height"]
            self._cols = reply["cols"]
        return self._cols

    @property
    def columns(self):
        """Column names, in order."""
        return list(self._names)

    @property
    def height(self):
        """Number of rows."""
        if self._height is None:
            self._get()
        return self._height

    def __len__(self):
        return self.height

    def rows(self):
        """Every row, as a list of dicts."""
        cols = self._get()
        return [{n: cols[n][i] for n in self._names} for i in range(self._height)]

    to_dicts = rows

    def __iter__(self):
        return iter(self.rows())

    def __getitem__(self, key):
        if isinstance(key, str):
            cols = self._get()
            if key not in cols:
                raise KeyError(key)
            return Column(cols[key])
        return self.rows()[key]

    def head(self, n=5):
        """The first ``n`` rows, as a list of dicts."""
        return self.rows()[:n]

    def __repr__(self):
        return f"Frame({self.height} rows: {', '.join(self._names)})"


def _bind(value, name):
    if isinstance(value, Frame):
        return {"h": value._h}
    if isinstance(value, (list, tuple)) and all(isinstance(r, dict) for r in value):
        return {"rows": list(value)}
    raise TypeError(f"sql(): {name} must be a Frame or a list of dicts")


def _tabular(v):
    if isinstance(v, Frame):
        return True
    return isinstance(v, (list, tuple)) and bool(v) and all(isinstance(r, dict) for r in v)


def _visible(query, frames):
    """Frames and lists of dicts named in ``query`` from the caller's scope,
    like a replacement scan."""
    caller = sys._getframe(2)
    scope = dict(caller.f_globals)
    scope.update(caller.f_locals)
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query))
    found = {n: v for n, v in scope.items() if n in words and _tabular(v)}
    found.update(frames)
    return found


def sql(query, **frames):
    """Run a Polars SQL query over frames and return the result as a Frame.

    Frames named in the query are bound automatically; pass others as
    keyword arguments (a Frame, or a list of dicts).
    """
    bind = {n: _bind(v, n) for n, v in _visible(query, frames).items()}
    return Frame(_fetch({"sql": query, "bind": bind}))


def _call(name, *args, **kwargs):
    if args:
        raise TypeError(f"{name}() takes keyword arguments only")
    return json.loads(host.call(name, _dumps(kwargs)))


def table(name, **kwargs):
    """Call a capability and keep the records it returns as a Frame."""
    reply = json.loads(host.table(name, _dumps(kwargs)))
    if "error" in reply:
        raise FrameError(reply["error"])
    return Frame(reply)


def capability(name):
    """The function a program calls for capability ``name``; its result is a
    dict with ``ok`` and the capability's fields."""

    def invoke(*args, **kwargs):
        return _call(name, *args, **kwargs)

    invoke.__name__ = name
    invoke.__qualname__ = name
    return invoke
