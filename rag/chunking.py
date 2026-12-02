"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks


def chunk_by_headings(doc: Doc) -> list[Chunk]:
    chunks = []
    title = ""
    section = ""
    lines = []

    for line in doc.text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()

        elif line.startswith("## "):
            if any(line.strip() for line in lines):
                path = f"{title} › {section}" if section else title
                text = path + "\n" + "\n".join(lines)
                meta = dict(doc.meta)
                meta["section"] = section

                chunks.append(
                    Chunk(f"{doc.id}#{len(chunks)}", doc.id, text, meta)
                )

            lines = []
            section = line[3:].strip()

        else:
            lines.append(line)

    if any(line.strip() for line in lines):
        path = f"{title} › {section}" if section else title
        text = path + "\n" + "\n".join(lines)
        meta = dict(doc.meta)
        meta["section"] = section

        chunks.append(
            Chunk(f"{doc.id}#{len(chunks)}", doc.id, text, meta)
        )

    return chunks
        