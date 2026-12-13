from exar.ingest.chunkers import TokenChunker, annotate
from exar.ingest.coref import CorefMerge
from exar.ingest.host import Offloaded, fingerprint
from exar.typing import Chunk, Question, SyncChunker

TEXT = "Paris is a city.\n\nIt is old.\n\nIt is large.\n\nRome is old.\n\nIt is huge."


class _Paragraphs(SyncChunker):
    """Chunks of the paragraphs of a text, each starting with a heading that is not in its span."""

    def __call__(self, text: str, /) -> list[Chunk]:
        chunks: list[Chunk] = []
        start = 0

        for paragraph in text.split("\n\n"):
            start = text.index(paragraph, start)
            chunks.append(
                Chunk(
                    text=f"# A\n\n{paragraph}",
                    start=start,
                    end=start + len(paragraph),
                    tokens=len(paragraph.split()),
                    prefix="# A\n\n",
                )
            )
            start += len(paragraph)

        return annotate(text, chunks)


async def _pronoun(question: Question) -> float:
    return float("<current>\n# A\n\nIt " in question.text)


def test_coref_fingerprints_its_chunker_and_question() -> None:
    def fingerprinted(size: int, threshold: float = 0.5) -> str:
        return fingerprint(
            CorefMerge(
                chunker=Offloaded(TokenChunker(size=size)),
                judge=_pronoun,
                size=8,
                threshold=threshold,
            )
        )

    assert fingerprinted(4) == fingerprinted(4)
    assert fingerprinted(4) != fingerprinted(2)
    assert fingerprinted(4) != fingerprinted(4, 0.9)


async def test_coref_joins_dependent_runs_up_to_the_size_keeping_the_prefix() -> None:
    merged = await CorefMerge(chunker=Offloaded(_Paragraphs()), judge=_pronoun, size=8)(
        TEXT
    )

    assert [chunk.text for chunk in merged] == [
        "# A\n\nParis is a city.\n\nIt is old.",
        "# A\n\nIt is large.",
        "# A\n\nRome is old.\n\nIt is huge.",
    ]
    assert [(chunk.start_line, chunk.end_line, chunk.tokens) for chunk in merged] == [
        (1, 3, 7),
        (5, 5, 3),
        (7, 9, 6),
    ]
