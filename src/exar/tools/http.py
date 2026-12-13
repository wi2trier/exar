"""Tools that call the operations of an HTTP API, one tool per operation of its OpenAPI document.

`OpenApi` is a keyword-only dataclass like the tools of `exar.tools.files`, whose `tools` returns one `exar.typing.ToolSpec` per allowed operation.
The name of a tool is the `operationId` and its input schema the one of the operation, its path and query parameters, the header and cookie parameters named in `headers` and `cookies`, and its JSON body.
A `GET` or `HEAD` has the effect `"read"` and every other method `"write"`, so policies ask before a call changes anything.
Requests go through the client of the host (`HostClient`), where it enforces its origin, authentication, and egress.
The document is data, so `$ref`s to its own components are inlined while it is validated, and what it does not describe is ignored.
It needs `httpx2` of the `http` extra only when the tools are built or called.
"""

from collections import Counter
from dataclasses import dataclass

from pydantic import JsonValue

from .._lazy import EXTRAS
from ..schema import Family, serializable
from ..text import first_line
from ..typing import ToolSpec
from ._describe import checked_spec
from ._host import HostClient
from ._openapi import (
    OpenApiDocument,
    OpenApiOperation,
    OpenApiParameter,
    operation_schema,
)

__all__ = ["TOOLS", "OpenApi", "OpenApiDocument", "OpenApiOperation"]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class OpenApi:
    """The allowed operations of an HTTP API described by an OpenAPI 3 document.

    Args:
        client: The client that sends, bound by the host, which owns its origin, authentication, and egress.
        base_url: What the paths of the document are appended to.
        document: The OpenAPI document.
        operations: The `operationId`s of the operations to offer, which must exist in the document.
        headers: The names of the header parameters to offer, compared without case, none by default so the model sets no header.
        cookies: The names of the cookie parameters to offer, none by default so the model sets no cookie.
        prefix: What to put before the names of the tools, such as the API they serve.
        max_response_bytes: Bytes of a response that are read, the rest is reported as cut.
        timeout_seconds: Bound of a request as a whole.
    """

    client: HostClient
    base_url: str
    document: OpenApiDocument
    operations: tuple[str, ...]
    headers: tuple[str, ...] = ()
    cookies: tuple[str, ...] = ()
    prefix: str = ""
    max_response_bytes: int = 1_000_000
    timeout_seconds: float = 20.0

    def instructions(self) -> str:
        """What to tell the model about the tools, naming each with the first line of its description.

        Raises:
            ValueError: If an allowed operation is not in the document.
        """
        operations = "\n".join(
            f"- {tool.name}: {first_line(tool.description)}" for tool in self.tools()
        )

        return f"The API offers the operations\n{operations}\n"

    def tools(self) -> list[ToolSpec]:
        """One tool per allowed operation.

        Raises:
            exar.errors.MissingExtra: If the `http` extra is missing.
            ValueError: If an allowed operation is not in the document.
        """
        known = self.document.operations()

        if unknown := sorted(set(self.operations) - known.keys()):
            raise ValueError(f"The document has no operations {', '.join(unknown)}")

        return [self._tool(name, *known[name]) for name in self.operations]

    def _offers(self, parameter: OpenApiParameter) -> bool:
        match parameter.location:
            case "header":
                return parameter.name.lower() in {name.lower() for name in self.headers}
            case "cookie":
                return parameter.name in self.cookies
            case "path" | "query":
                return True

    def _tool(
        self, name: str, method: str, path: str, operation: OpenApiOperation
    ) -> ToolSpec:
        with EXTRAS.hint("OpenApi", "http"):
            from ._http import build, decode
            from .transport import request

        # An operation's own parameter replaces one of its path with the same name and location.
        declared = {
            (parameter.name, parameter.location): parameter
            for parameter in [
                *self.document.paths[path].parameters,
                *operation.parameters,
            ]
            if self._offers(parameter)
        }
        parameters = tuple(declared.values())
        names = [parameter.name for parameter in parameters] + (
            ["body"] if operation.request_body else []
        )

        if clashing := sorted(
            name for name, count in Counter(names).items() if count > 1
        ):
            raise ValueError(
                f"The operation {name} names several arguments {', '.join(clashing)}"
            )

        text = "\n\n".join(filter(None, (operation.summary, operation.description)))

        async def call(**arguments: JsonValue) -> JsonValue:
            built = build(path, parameters, arguments)
            client = self.client()
            response = await request(
                client,
                method,
                self.base_url.rstrip("/") + built.path,
                timeout_seconds=self.timeout_seconds,
                max_bytes=self.max_response_bytes,
                params=built.query,
                headers={
                    name: value
                    for name, value in built.headers.items()
                    if name not in client.headers
                },
                json=arguments.get("body"),
            )

            return decode(method, response)

        return checked_spec(
            name=f"{self.prefix}{name}",
            description=f"{method} {path}\n\n{text}".strip(),
            schema=operation_schema(parameters, operation.request_body),
            effect="read" if method in ("GET", "HEAD") else "write",
            call=call,
        )


TOOLS = Family("tool", (OpenApi,))
