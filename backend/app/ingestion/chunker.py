import re
from typing import List, Dict, Any
from app.config import settings

class TextChunker:
    """
    Splits long documents into meaningful, overlapping chunks for indexing.
    Respects sentence and paragraph boundaries when possible.
    """

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    def split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentence units."""
        # Regex to split on ., !, ? followed by whitespace or newline
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def chunk_text(self, doc_id: str, title: str, text: str) -> List[Dict[str, Any]]:
        """
        Produce overlapping chunks from document text.
        Returns a list of dicts with chunk metadata and content.
        """
        if not text.strip():
            return []

        # Split text into paragraphs first
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        
        # Build sentences list with tracking
        sentences = []
        for p in paragraphs:
            p_sentences = self.split_into_sentences(p)
            if p_sentences:
                sentences.extend(p_sentences)
            else:
                sentences.append(p)

        chunks: List[Dict[str, Any]] = []
        current_chunk_words: List[str] = []
        current_word_count = 0
        chunk_idx = 0
        
        # In case the document is very short, return as a single chunk
        if len(text.split()) <= self.chunk_size:
            char_start = 0
            char_end = len(text)
            return [{
                "chunk_id": f"{doc_id}_c0",
                "doc_id": doc_id,
                "chunk_index": 0,
                "title": title,
                "content": text.strip(),
                "char_start": char_start,
                "char_end": char_end,
                "token_count": len(text.split()),
            }]

        for sentence in sentences:
            sentence_words = sentence.split()
            sent_word_count = len(sentence_words)

            if current_word_count + sent_word_count > self.chunk_size and current_chunk_words:
                # Flush current chunk
                chunk_str = " ".join(current_chunk_words)
                char_start = text.find(current_chunk_words[0]) if current_chunk_words else 0
                char_end = char_start + len(chunk_str)

                chunks.append({
                    "chunk_id": f"{doc_id}_c{chunk_idx}",
                    "doc_id": doc_id,
                    "chunk_index": chunk_idx,
                    "title": title,
                    "content": chunk_str,
                    "char_start": max(0, char_start),
                    "char_end": max(0, char_end),
                    "token_count": len(current_chunk_words),
                })
                chunk_idx += 1

                # Retain overlap words
                overlap_words = current_chunk_words[-self.chunk_overlap:] if self.chunk_overlap < len(current_chunk_words) else current_chunk_words
                current_chunk_words = list(overlap_words)
                current_word_count = len(current_chunk_words)

            current_chunk_words.extend(sentence_words)
            current_word_count += sent_word_count

        # Flush any remaining words
        if current_chunk_words:
            chunk_str = " ".join(current_chunk_words)
            char_start = text.find(current_chunk_words[0]) if current_chunk_words else 0
            char_end = char_start + len(chunk_str)

            chunks.append({
                "chunk_id": f"{doc_id}_c{chunk_idx}",
                "doc_id": doc_id,
                "chunk_index": chunk_idx,
                "title": title,
                "content": chunk_str,
                "char_start": max(0, char_start),
                "char_end": max(0, char_end),
                "token_count": len(current_chunk_words),
            })

        return chunks
