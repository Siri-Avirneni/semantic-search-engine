import re
from typing import Dict, Iterable, List, Set


class QueryExpander:
    """
    Lightweight offline query expansion for lexical related words.

    Dense retrieval already handles many semantic matches. This helper improves
    sparse matching and answer sentence ranking for category words such as
    "pet" where the document may only mention examples like "dog" or "cat".
    """

    RELATED_TERMS: Dict[str, List[str]] = {
        "animal": ["pet", "dog", "cat", "puppy", "kitten", "bird", "rabbit"],
        "animals": ["pet", "dog", "cat", "puppy", "kitten", "bird", "rabbit"],
        "pet": ["animal", "dog", "cat", "puppy", "kitten", "bird", "rabbit"],
        "pets": ["animal", "dog", "cat", "puppy", "kitten", "bird", "rabbit"],
        "dog": ["pet", "animal", "puppy", "canine"],
        "dogs": ["pet", "animal", "puppy", "canine"],
        "cat": ["pet", "animal", "kitten", "feline"],
        "cats": ["pet", "animal", "kitten", "feline"],
        "vehicle": ["car", "bus", "truck", "bike", "motorcycle"],
        "vehicles": ["car", "bus", "truck", "bike", "motorcycle"],
        "food": ["meal", "dish", "fruit", "vegetable", "snack"],
        "disease": ["illness", "infection", "condition", "symptom"],
        "medicine": ["drug", "tablet", "dose", "treatment"],
        "education": ["school", "college", "student", "teacher", "learning"],
        "technology": ["software", "hardware", "computer", "network", "system"],
    }

    STOP_WORDS: Set[str] = {
        "the", "is", "at", "which", "on", "and", "a", "an", "in", "to",
        "for", "of", "what", "how", "why", "when", "where", "do", "does",
        "about", "give", "show", "list", "tell", "me",
    }

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        return re.findall(r"\b[a-z0-9]+(?:[-_][a-z0-9]+)*\b", text.lower())

    @classmethod
    def expand_terms(cls, text: str, max_related_per_term: int = 6) -> List[str]:
        tokens = cls.tokenize(text)
        expanded: List[str] = []
        seen = set(tokens)

        for token in tokens:
            if token in cls.STOP_WORDS:
                continue
            for related in cls.RELATED_TERMS.get(token, [])[:max_related_per_term]:
                if related not in seen:
                    seen.add(related)
                    expanded.append(related)

        return expanded

    @classmethod
    def expand_query(cls, query: str) -> str:
        expanded_terms = cls.expand_terms(query)
        if not expanded_terms:
            return query
        return f"{query} {' '.join(expanded_terms)}"

    @classmethod
    def significant_terms(cls, text: str) -> Set[str]:
        base_terms = {t for t in cls.tokenize(text) if t not in cls.STOP_WORDS}
        return base_terms | set(cls.expand_terms(text))

    @classmethod
    def add_related_terms(cls, term: str, related_terms: Iterable[str]) -> None:
        clean_term = term.strip().lower()
        clean_related = [t.strip().lower() for t in related_terms if t.strip()]
        if clean_term and clean_related:
            cls.RELATED_TERMS[clean_term] = clean_related
