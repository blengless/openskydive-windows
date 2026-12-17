"""Frame model replies as balanced objects without rescanning earlier chunks."""


class JsonObjectStream:
    """Track one incomplete object across text chunks. JSON validation comes later."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._depth = 0
        self._in_string = False
        self._escaped = False

    @property
    def pending_length(self) -> int:
        """Number of unconsumed characters, starting at the last unmatched opening brace."""
        return sum(map(len, self._parts))

    def feed(self, chunk: str) -> list[str]:
        objects: list[str] = []
        start = 0
        for i, ch in enumerate(chunk):
            if not self._depth:
                # Outside objects, ignore prose and Markdown, including stray quotes.
                if ch == "{":
                    self._depth = 1
                    start = i
            elif self._in_string:
                if self._escaped:
                    self._escaped = False
                elif ch == "\\":
                    self._escaped = True
                elif ch == '"':
                    self._in_string = False
            elif ch == '"':
                self._in_string = True
            elif ch == "{":
                self._depth += 1
            elif ch == "}":
                self._depth -= 1
                if not self._depth:
                    self._parts.append(chunk[start : i + 1])
                    objects.append("".join(self._parts))
                    self._parts.clear()
        if self._depth and chunk:
            self._parts.append(chunk[start:])
        return objects
