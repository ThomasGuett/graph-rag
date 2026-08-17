from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class WikiPagePayload:
    path: str
    title: str
    markdown: str


@dataclass(frozen=True, slots=True)
class WikiPageRecord:
    external_id: str
    path: str
    title: str
    markdown: str
