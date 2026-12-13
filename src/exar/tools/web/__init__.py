"""Tools that search the web and fetch its pages, configured as serializable classes.

Like the tools of `exar.tools.files`, each is a keyword-only dataclass whose `run` is the tool,
and `tool` turns it into the plain function that agent frameworks register, with an effect of `"read"`.
What depends on the host is not serialized but bound by name: the HTTP client (`HostClient`),
which is where a host enforces its URL policy, proxies, and redirect limit,
and what a run has seen of the web (`session.HostSession`).
Results are `exar.typing.ToolResult`s, the text for the model and the typed data for programs and clients.
The tools need the `web` extra only once they are built or called.

- `WebSearch`: Searches the web through a metasearch service (`backends.Searxng`, `backends.Openserp`).
- `WebFetch`: Fetches pages as readable text numbered by line, which the model reads on from an offset.

A fetch opens only a URL in the `session.KnownUrls` of the session, which holds what the user wrote, what searches found,
and the links of fetched pages to their own host,
so an instruction planted on a page cannot make the model spell or pick a URL that carries data to another host.
HTML is reduced to its main content by `trafilatura` and rendered as markdown, or by the `html` extractor of the host.
"""

from ...schema import Family
from .._host import Client, HostClient
from . import backends, fetch, models, search, session
from .fetch import WebFetch
from .search import WebSearch

__all__ = [
    "TOOLS",
    "Client",
    "HostClient",
    "WebFetch",
    "WebSearch",
    "backends",
    "fetch",
    "models",
    "search",
    "session",
]

TOOLS = Family("tool", (WebFetch, WebSearch))
