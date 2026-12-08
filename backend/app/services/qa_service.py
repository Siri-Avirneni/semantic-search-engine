import re
import time
from typing import Dict, Any, List, Optional, Tuple
import torch
import numpy as np
from sqlalchemy.orm import Session
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

from app.config import settings
from app.database.models import Document, DocumentChunk
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.fusion import ScoreFusion
from app.retrieval.reranker import CrossEncoderReranker
from app.feedback.feedback_manager import FeedbackManager

class QAService:
    """
    Dedicated Question-Answering and Intelligence engine for a single uploaded document/PDF.
    Combines:
      1. Strict doc_id hybrid retrieval (BM25 + FAISS + Cross-Encoder)
      2. Neural extractive QA span reader (distilbert-base-cased-distilled-squad)
      3. Section-aware intelligence (Projects, Skills, Education, Experience, Recommendations)
      4. Auto-discovery of document sections, categories, and suggested questions
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        reranker: CrossEncoderReranker,
        feedback_manager: Optional[FeedbackManager] = None,
        model_name: str = None
    ):
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.reranker = reranker
        self.feedback_manager = feedback_manager
        self.fusion = ScoreFusion()
        self.model_name = model_name or settings.QA_MODEL_NAME

        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            print(f"[QAService] Initializing neural QA model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForQuestionAnswering.from_pretrained(self.model_name)
            self.model.eval()
            print("[QAService] Neural QA model loaded successfully.")
        except Exception as e:
            print(f"[QAService] Warning: Could not initialize neural QA model: {e}")

    def _extract_neural_span(self, question: str, context: str) -> Tuple[str, float]:
        if not self.model or not self.tokenizer or not context.strip():
            return "", 0.0

        try:
            inputs = self.tokenizer(
                question,
                context,
                max_length=512,
                truncation="only_second",
                return_tensors="pt"
            )

            with torch.no_grad():
                outputs = self.model(**inputs)

            start_logits = outputs.start_logits[0]
            end_logits = outputs.end_logits[0]

            input_ids = inputs["input_ids"][0].tolist()
            sep_token_id = self.tokenizer.sep_token_id
            first_sep_idx = input_ids.index(sep_token_id) if sep_token_id in input_ids else 0

            for i in range(first_sep_idx + 1):
                start_logits[i] = -float("inf")
                end_logits[i] = -float("inf")

            start_probs = torch.softmax(start_logits, dim=-1)
            end_probs = torch.softmax(end_logits, dim=-1)

            best_start = torch.argmax(start_probs).item()
            max_end = min(len(input_ids) - 1, best_start + 45)
            if best_start > max_end:
                return "", 0.0

            best_end = (best_start + torch.argmax(end_probs[best_start:max_end + 1])).item()

            score = (start_probs[best_start].item() * end_probs[best_end].item()) ** 0.5

            token_ids = input_ids[best_start:best_end + 1]
            answer_tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
            answer_text = self.tokenizer.convert_tokens_to_string(answer_tokens).strip()
            answer_text = answer_text.replace("[CLS]", "").replace("[SEP]", "").strip()

            return answer_text, float(score)
        except Exception as e:
            print(f"[QAService] Span extraction error: {e}")
            return "", 0.0

    def _clean_content(self, text: str, doc_title: str) -> str:
        """Clean artifacts, dot leaders, and title prefixes."""
        cleaned = re.sub(r"(\s*\.\s*){3,}", " ", text)
        cleaned = re.sub(r"[\uFFFD]", "•", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        title_pattern = re.escape(doc_title)
        cleaned = re.sub(rf"^{title_pattern}[\s.:-]*", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    def _extract_projects(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract specific projects from a resume or technical document across all formatting styles.
        """
        p_match = re.search(r"\b(?:Projects|Key Projects|Academic Projects)\b", text, re.IGNORECASE)
        if not p_match:
            return []

        start = p_match.start()
        next_match = re.search(
            r"\b(?:Technical Skills|Skills|Education|Certifications|Experience|Work Experience|Languages|Extracurricular)\b",
            text[p_match.end():],
            re.IGNORECASE
        )
        end = p_match.end() + next_match.start() if next_match else len(text)
        proj_text = text[p_match.end():end].strip()

        # Normalize bullets and clean formatting
        proj_text = re.sub(r"[\u25cf\u2022\uFFFD]", "•", proj_text)
        proj_text = re.sub(r"(\s*\.\s*){3,}", " ", proj_text)
        proj_text = re.sub(r"\s+", " ", proj_text).strip()

        # Format A: Explicit 'Tech Stack:' labeled projects
        ts_matches = list(re.finditer(r"Tech Stack:\s*(.+?)(?=\s*[•]|Developed|\n|$)", proj_text, re.IGNORECASE))
        if ts_matches:
            results = []
            seen_ts = set()
            for i, m in enumerate(ts_matches):
                ts = m.group(1).strip()
                ts_clean = re.sub(r"\s+", " ", ts).strip()
                if ts_clean.lower() in seen_ts:
                    continue
                seen_ts.add(ts_clean.lower())

                if i == 0:
                    title_part = proj_text[:m.start()]
                    title_part = re.sub(r"^(?:Projects|Key Projects|Academic Projects)\s*", "", title_part, flags=re.IGNORECASE).strip()
                    title = re.split(r"•|(?<=[.!?])\s+", title_part)[-1].strip()
                else:
                    prev_end = ts_matches[i-1].end()
                    between = proj_text[prev_end:m.start()].strip()
                    title = re.split(r"•|(?<=[.!?])\s+", between)[-1].strip()

                title = re.sub(r"^[•.\s]+", "", title)
                if title.lower().startswith("developed") or len(title) > 80 or len(title) < 5:
                    title = f"Project with {ts_clean}"

                desc_start = m.end()
                desc_end = ts_matches[i+1].start() if i+1 < len(ts_matches) else len(proj_text)
                desc_raw = proj_text[desc_start:desc_end].strip()
                if i+1 < len(ts_matches):
                    parts = re.split(r"(?<=[.!?])\s+", desc_raw)
                    if len(parts) > 1:
                        desc_raw = " ".join(parts[:-1])

                bullets = [b.strip().rstrip(".") + "." for b in re.split(r"•|(?<=[.!?])\s+", desc_raw) if len(b.strip()) > 15]
                seen_b = set()
                dedup_bullets = []
                for b in bullets:
                    b_clean = re.sub(r"^[•.\s]+", "", b).strip()
                    if b_clean.lower() not in seen_b and not b_clean.lower().startswith("tech stack"):
                        seen_b.add(b_clean.lower())
                        dedup_bullets.append(b_clean)

                results.append({
                    "title": title,
                    "tech_stack": ts_clean,
                    "highlights": dedup_bullets[:3]
                })

            if results:
                return results

        # Format B: Bullet-based projects (Title + Tech followed by bullets •)
        parts = [p.strip() for p in proj_text.split("•") if p.strip()]
        if len(parts) > 1:
            raw_groups = []
            current_title = parts[0]
            current_bullets = []

            for p in parts[1:]:
                # Detect if this bullet chunk ends with a sentence and transitions into a new project title
                split_match = re.search(r"([.!?])\s+([A-Z][^.!?]+)$", p)
                if split_match:
                    bullet_text = p[:split_match.start() + 1].strip()
                    next_title = split_match.group(2).strip()
                    current_bullets.append(bullet_text)
                    raw_groups.append({"title": current_title, "bullets": current_bullets})
                    current_title = next_title
                    current_bullets = []
                else:
                    current_bullets.append(p.rstrip(".") + ".")

            if current_title:
                raw_groups.append({"title": current_title, "bullets": current_bullets})

            final_projects = []
            seen_t = set()
            for rg in raw_groups:
                raw_t = rg["title"].strip()
                # Extract trailing tech stack if present
                m = re.search(
                    r"^(.+?)\s+((?:Django|Flask|React|Node(?:\.js)?|Python|OpenAI|FastAPI|PyTorch|Angular|Vue|Java|Spring|C\+\+|SQL|MongoDB|PostgreSQL)[A-Za-z0-9\s,._+-]*)$",
                    raw_t,
                    re.IGNORECASE
                )
                if m:
                    clean_title = m.group(1).strip()
                    stack = m.group(2).strip()
                else:
                    clean_title = raw_t
                    stack = ""

                clean_title = re.sub(r"^[•.\s]+", "", clean_title).strip()
                if len(clean_title) < 4:
                    continue

                title_key = clean_title[:30].lower()
                if title_key in seen_t:
                    continue
                seen_t.add(title_key)

                final_projects.append({
                    "title": clean_title,
                    "tech_stack": stack,
                    "highlights": rg["bullets"][:3]
                })

            if final_projects:
                return final_projects

        # Fallback: Split by numbered projects e.g. "1. ... 2. ..."
        num_matches = re.split(r"(?=\b\d+\.\s+[A-Z])", proj_text)
        if len(num_matches) > 1:
            return [{"title": nm.strip(), "tech_stack": "", "highlights": []} for nm in num_matches if len(nm.strip()) > 15]

        return []


    def _extract_skills(self, text: str) -> List[Tuple[str, str]]:
        """Extract categorized technical skills."""
        s_match = re.search(r"\b(?:Technical Skills|Skills|Competencies)\b", text, re.IGNORECASE)
        if not s_match:
            return []

        start = s_match.start()
        next_match = re.search(r"\b(?:Education|Experience|Projects|Certifications)\b", text[s_match.end():], re.IGNORECASE)
        end = s_match.end() + next_match.start() if next_match else len(text)
        s_text = text[start:end].strip()
        s_text = re.sub(r"^(?:Technical Skills|Skills|Competencies)\s*", "", s_text, flags=re.IGNORECASE)
        s_text = re.sub(r"\s+", " ", s_text).strip()

        known = ["Languages", "Frontend", "Backend", "Databases", "Cloud & DevOps", "CI/CD Tools", "Tools", "Frameworks", "Libraries"]
        pattern = r"\b(" + "|".join(known) + r"):"
        splits = list(re.finditer(pattern, s_text, re.IGNORECASE))
        items = []
        for i, m in enumerate(splits):
            header = m.group(1).strip()
            c_start = m.end()
            c_end = splits[i+1].start() if i+1 < len(splits) else len(s_text)
            content = s_text[c_start:c_end].strip().rstrip(",")
            if content:
                items.append((header, content))
        return items

    def _extract_education(self, text: str) -> Optional[str]:
        """Extract education details."""
        m = re.search(r"\bEducation\b\s*(.+?)(?=\bCertifications|\bExperience|\bTechnical Skills|\bProjects|$)", text, re.IGNORECASE)
        if not m:
            return None
        raw = m.group(1).strip()
        raw = re.sub(r"[\uFFFD]", "-", raw)
        return re.sub(r"\s+", " ", raw).strip()

    def _extract_experience(self, text: str) -> List[str]:
        """Extract experience items."""
        m = re.search(r"(?:^|\n|\.\s+)\s*Experience\s+(.+?)(?=\bProjects|\bTechnical Skills|\bEducation|\bCertifications|$)", text, re.IGNORECASE)
        if not m:
            return []
        raw = m.group(1).strip()
        raw = re.sub(r"[\uFFFD]", "•", raw)
        raw = re.sub(r"\s+", " ", raw).strip()
        parts = [p.strip() for p in re.split(r"•|(?<=[.!?])\s+", raw) if len(p.strip()) > 15]
        return parts[:5]

    def _extract_certifications(self, text: str) -> List[str]:
        """Extract list of certifications."""
        m = re.search(r"\bCertifications\b\s*(.+?)(?=\bEducation|\bExperience|\bTechnical Skills|\bProjects|$)", text, re.IGNORECASE)
        if not m:
            return []
        raw = m.group(1).strip()
        items = [c.strip() for c in re.split(r"[\uFFFD•\n]", raw) if len(c.strip()) > 3]
        return items[:6]

    def _extract_recommendations(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        recommendations = []
        seen_actions = set()

        for c in chunks:
            content = c.get("content", "")
            segments = re.split(r"(?=\b\d+\.\s+[A-Z])", content)
            for seg in segments:
                seg = seg.strip()
                if not seg:
                    continue
                action_idx = seg.lower().find("action:")
                if action_idx == -1:
                    action_idx = seg.lower().find("recommendation:")
                if action_idx == -1:
                    action_idx = seg.lower().find("solution:")

                if action_idx != -1:
                    colon_pos = seg.find(":", action_idx)
                    action_text = seg[colon_pos + 1:].strip()
                    action_text = re.sub(r"\s+\d+\.\s+[A-Z].*$", "", action_text).strip()
                    action_text = action_text.rstrip(".") + "."

                    if action_text.lower() in seen_actions or len(action_text) < 10:
                        continue
                    seen_actions.add(action_text.lower())

                    prefix = seg[:action_idx].strip()
                    prefix = re.sub(r"^\d+\.\s*", "", prefix)
                    m = re.match(r"^([^:\n]+)", prefix)
                    topic = m.group(1).strip() if m else "Remediation Protocol"
                    if len(topic) > 75:
                        topic = topic[:75].strip()

                    recommendations.append({
                        "topic": topic,
                        "action": action_text
                    })

        return recommendations

    def _extract_structured_categories(self, chunks: List[Dict[str, Any]]) -> List[str]:
        categories = []
        seen = set()
        for c in chunks:
            content = c.get("content", "")
            matches = re.findall(r"(?:\d+\.\s+)([A-Za-z0-9 &/-]+(?:Code\s+[A-Z0-9-]+)?)", content)
            for m in matches:
                clean_m = m.strip()
                if clean_m.lower() not in seen and len(clean_m) > 4:
                    seen.add(clean_m.lower())
                    categories.append(clean_m)
        return categories

    def _split_into_sentences(self, text: str, doc_title: str = "") -> List[str]:
        cleaned = self._clean_content(text, doc_title)
        # Split on sentence boundaries, bullets, or major resume headings
        raw_parts = re.split(r"(?<=[.!?])\s+|[•\n]|(?=\b(?:Technical Skills|Education|Experience|Certifications|Projects|Professional Summary)\b)", cleaned)
        valid = []
        for s in raw_parts:
            s_clean = s.strip()
            if len(s_clean) > 20 and not (doc_title and s_clean.lower() == doc_title.lower()):
                # Truncate run-on sections if longer than 280 chars
                if len(s_clean) > 280:
                    sub_parts = re.split(r"[,;]\s+", s_clean)
                    valid.extend([sp.strip() for sp in sub_parts if len(sp.strip()) > 20])
                else:
                    valid.append(s_clean)
        return valid

    @staticmethod
    def _meaningful_terms(text: str) -> set[str]:
        """Return content-bearing terms used to verify document relevance."""
        stop_words = {
            "a", "an", "and", "are", "as", "at", "be", "by", "did", "do",
            "does", "for", "from", "give", "how", "i", "in", "is", "it",
            "list", "me", "of", "on", "or", "show", "tell", "that", "the",
            "their", "this", "to", "was", "were", "what", "when", "where",
            "which", "who", "why", "with",
        }
        return {
            token
            for token in re.findall(r"\b[a-z0-9]+(?:[-_][a-z0-9]+)*\b", text.lower())
            if token not in stop_words and len(token) > 1
        }

    @classmethod
    def _document_relevance(
        cls,
        question: str,
        full_text: str,
        candidates: List[Dict[str, Any]],
    ) -> Dict[str, float | int | bool]:
        """Verify that retrieved chunks contain evidence for the question."""
        question_terms = cls._meaningful_terms(question)
        document_terms = cls._meaningful_terms(full_text)
        overlap_count = len(question_terms & document_terms)
        lexical_coverage = overlap_count / len(question_terms) if question_terms else 0.0

        best_dense_raw = max(
            (float(c.get("dense_raw_score", -1.0)) for c in candidates),
            default=-1.0,
        )
        best_cross_encoder = max(
            (float(c.get("cross_encoder_score", 0.0)) for c in candidates),
            default=0.0,
        )

        semantic_strength = float(np.clip((best_dense_raw - 0.10) / 0.30, 0.0, 1.0))
        cross_encoder_strength = float(np.clip(best_cross_encoder / 0.20, 0.0, 1.0))
        evidence_strength = max(lexical_coverage, semantic_strength, cross_encoder_strength)

        has_lexical_evidence = overlap_count >= 1 and lexical_coverage >= 0.34
        has_semantic_evidence = best_dense_raw >= 0.16 or best_cross_encoder >= 0.02

        return {
            "is_relevant": bool(candidates) and (has_lexical_evidence or has_semantic_evidence),
            "evidence_strength": evidence_strength,
            "lexical_coverage": lexical_coverage,
            "overlap_count": overlap_count,
            "best_dense_raw": best_dense_raw,
            "best_cross_encoder": best_cross_encoder,
        }

    def _synthesize_key_points(self, query: str, chunks: List[Dict[str, Any]], doc_title: str) -> List[str]:
        seen_sentences = set()
        candidates = []

        for c in chunks:
            sentences = self._split_into_sentences(c.get("content", ""), doc_title)
            for s in sentences:
                s_lower = s.lower()
                if s_lower in seen_sentences:
                    continue
                seen_sentences.add(s_lower)
                candidates.append(s)

        if not candidates:
            return []

        if self.dense_retriever.model is not None:
            vectors = self.dense_retriever.embed_texts([query] + candidates)
            scores = vectors[1:] @ vectors[0]
            order = np.argsort(-scores, kind="stable")
            return [candidates[int(i)] for i in order[:4]]

        return candidates[:4]

    def answer_question(
        self,
        db: Session,
        doc_id: str,
        question: str,
        category: Optional[str] = None,
        top_k: int = 5,
        alpha: float = 0.4,
        enable_rerank: bool = True,
        enable_feedback: bool = True
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()
        question = question.strip()

        doc = db.query(Document).filter(Document.doc_id == doc_id).first()
        if not doc:
            raise ValueError(f"Document with ID '{doc_id}' not found.")

        # Fetch all chunks for full-document context
        all_chunks = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.doc_id == doc_id)
            .order_by(DocumentChunk.chunk_index.asc())
            .all()
        )
        full_text = " ".join([c.content for c in all_chunks])

        search_query = f"{category}: {question}" if category and category.lower() not in question.lower() else question

        # 1. BM25 Search strictly for this doc_id
        bm25_candidates = self.bm25_retriever.search(search_query, top_k=15, doc_id=doc_id)

        # 2. Dense FAISS Search strictly for this doc_id
        dense_candidates = self.dense_retriever.search(search_query, top_k=15, doc_id=doc_id)

        # 3. Weighted Linear Fusion
        fused_candidates = self.fusion.weighted_linear_fusion(
            bm25_results=bm25_candidates,
            dense_results=dense_candidates,
            alpha=alpha,
            top_k=15
        )

        # 4. Cross-Encoder Re-ranking
        if enable_rerank and self.reranker and fused_candidates:
            ranked_candidates = self.reranker.rerank(
                query=search_query,
                candidates=fused_candidates,
                top_k=15
            )
        else:
            ranked_candidates = fused_candidates

        # 5. Re-rank evidence using feedback from the same or a semantically
        # similar earlier question. Exact repeated questions have similarity 1.0.
        if enable_feedback and self.feedback_manager and ranked_candidates:
            ranked_candidates = self.feedback_manager.apply_feedback_boost(
                db=db,
                current_query=question,
                results=ranked_candidates,
            )

        ranked_candidates = ranked_candidates[:top_k]

        if not ranked_candidates:
            ranked_candidates = [
                {
                    "chunk_id": fc.chunk_id,
                    "chunk_index": fc.chunk_index,
                    "doc_id": fc.doc_id,
                    "title": fc.title,
                    "content": fc.content,
                    "char_start": fc.char_start,
                    "char_end": fc.char_end,
                    "reranked_score": 0.0,
                    "dense_raw_score": -1.0,
                    "cross_encoder_score": 0.0,
                    "retrieval_source": "document_fallback"
                }
                for fc in all_chunks[:top_k]
            ]

        # ----------------------------------------------------
        # Intent Classification & Targeted Section Dispatch
        # ----------------------------------------------------
        q_lower = question.lower()

        is_projects_query = any(w in q_lower for w in ["project", "projects", "what projects", "list projects", "portfolio", "built"])
        is_skills_query = any(w in q_lower for w in ["skill", "skills", "tech stack", "technologies", "languages", "tools", "frameworks"])
        is_education_query = any(w in q_lower for w in ["education", "college", "degree", "university", "cgpa", "gpa", "bachelor", "master"])
        is_experience_query = any(w in q_lower for w in ["experience", "employment", "work history", "job", "internship", "company", "flydronics"])
        is_certifications_query = any(w in q_lower for w in ["certification", "certifications", "certificate", "certificates", "courses"])
        is_recommendation_query = any(w in q_lower for w in ["recommendation", "recommend", "conclusion", "action", "solution", "fix", "step", "resolve", "remediation"])
        is_category_query = any(w in q_lower for w in ["category", "categories", "types", "sections", "error code", "catalog"])
        is_summary_query = any(w in q_lower for w in ["summary", "overview", "what is this", "explain", "describe", "main objective"])

        relevance = self._document_relevance(question, full_text, ranked_candidates)
        evidence_strength = float(relevance["evidence_strength"])

        # Nearest-neighbour retrieval always returns something. Refuse to answer
        # unless the selected document provides lexical or semantic evidence.
        # Overview requests are allowed because they explicitly target the file.
        if not relevance["is_relevant"] and not is_summary_query:
            execution_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return {
                "doc_id": doc.doc_id,
                "document_title": doc.title,
                "filename": doc.filename,
                "question": question,
                "category": category,
                "direct_answer": "I couldn't find information in this document that answers that question.",
                "confidence": round(min(0.20, 0.05 + (0.15 * evidence_strength)), 3),
                "key_points": [],
                "sources": [],
                "feedback_applied": False,
                "pipeline_stages": {
                    "bm25": bool(bm25_candidates),
                    "dense": bool(dense_candidates),
                    "weighted_score_fusion": True,
                    "cross_encoder": enable_rerank,
                    "feedback_adaptation": enable_feedback,
                },
                "execution_time_ms": execution_time_ms,
            }

        key_points = []
        direct_answer = ""
        confidence = 0.0

        # 1. Projects Query
        if is_projects_query:
            projs = self._extract_projects(full_text)
            if projs:
                bullets = []
                kp = []
                for idx, p in enumerate(projs, start=1):
                    p_title = p["title"]
                    p_stack = p["tech_stack"]
                    p_high = "\n".join([f"     - {h}" for h in p["highlights"]])
                    stack_line = f"   • **Tech Stack**: {p_stack}\n" if p_stack else ""
                    high_line = f"   • **Key Highlights**:\n{p_high}" if p_high else ""
                    bullets.append(f"{idx}. **{p_title}**\n{stack_line}{high_line}")
                    kp.append(f"{p_title} ({p_stack})" if p_stack else p_title)

                direct_answer = "The document details the following projects:\n\n" + "\n\n".join(bullets)
                key_points = kp
                confidence = 0.70 + (0.25 * evidence_strength)

        # 2. Skills Query
        elif is_skills_query:
            skills = self._extract_skills(full_text)
            if skills:
                lines = [f"• **{h}**: {c}" for h, c in skills]
                direct_answer = "The document specifies the following Technical Skills:\n\n" + "\n".join(lines)
                key_points = [f"{h}: {c}" for h, c in skills]
                confidence = 0.70 + (0.25 * evidence_strength)

        # 3. Education Query
        elif is_education_query:
            edu = self._extract_education(full_text)
            if edu:
                direct_answer = f"**Education Details:**\n\n• {edu}"
                key_points = [edu]
                confidence = 0.70 + (0.25 * evidence_strength)

        # 4. Experience Query
        elif is_experience_query:
            exp_points = self._extract_experience(full_text)
            if exp_points:
                direct_answer = "**Work Experience:**\n\n" + "\n".join([f"• {ep}" for ep in exp_points])
                key_points = exp_points[:3]
                confidence = 0.70 + (0.25 * evidence_strength)

        # 5. Certifications Query
        elif is_certifications_query:
            certs = self._extract_certifications(full_text)
            if certs:
                direct_answer = "The document lists the following Certifications:\n\n" + "\n".join([f"• {c}" for c in certs])
                key_points = certs
                confidence = 0.70 + (0.25 * evidence_strength)

        # 6. Recommendations Query
        elif is_recommendation_query:
            recs = self._extract_recommendations(ranked_candidates)
            if recs:
                formatted_bullets = [f"• **{r['topic']}**: {r['action']}" for r in recs]
                direct_answer = "The document provides the following actionable recommendations and remediation protocols:\n\n" + "\n".join(formatted_bullets)
                key_points = [f"{r['topic']} -> {r['action']}" for r in recs]
                confidence = 0.70 + (0.25 * evidence_strength)

        # 7. Categories / Catalog Query
        elif is_category_query:
            categories = self._extract_structured_categories(ranked_candidates)
            if categories:
                formatted_cats = "\n".join([f"• **{c}**" for c in categories])
                direct_answer = f"The document identifies the following key sections and categories:\n\n{formatted_cats}"
                key_points = categories
                confidence = 0.65 + (0.25 * evidence_strength)

        # 8. Summary Query
        elif is_summary_query:
            extracted_points = self._synthesize_key_points(search_query, ranked_candidates, doc.title)
            if extracted_points:
                primary = extracted_points[0]
                secondary = " ".join(extracted_points[1:3])
                direct_answer = f"{primary} {secondary}".strip()
                key_points = extracted_points
                confidence = 0.65 + (0.25 * evidence_strength)

        # Default: Neural Span Reader + Semantic Highlights
        if not direct_answer:
            best_span = ""
            best_confidence = 0.0
            best_context = ""
            best_chunk_idx = 0

            for cand in ranked_candidates:
                content = self._clean_content(cand.get("content", ""), doc.title)
                span, conf = self._extract_neural_span(question, content)
                if conf > best_confidence and len(span) > 2:
                    best_confidence = conf
                    best_span = span
                    best_context = content
                    best_chunk_idx = cand.get("chunk_index", 0)

            key_points = self._synthesize_key_points(question, ranked_candidates, doc.title)

            if best_span and best_confidence >= 0.20:
                matching_sentence = ""
                for s in self._split_into_sentences(best_context, doc.title):
                    if best_span.lower() in s.lower():
                        matching_sentence = s
                        break

                if matching_sentence and len(matching_sentence) < 280:
                    direct_answer = f"**{best_span}** — {matching_sentence}"
                else:
                    direct_answer = f"**{best_span}** (found in section {best_chunk_idx + 1} of the document)."
                confidence = min(
                    0.95,
                    0.45 + (0.30 * best_confidence) + (0.20 * evidence_strength),
                )
            else:
                if key_points:
                    direct_answer = " ".join(key_points[:2])
                    confidence = min(0.80, 0.45 + (0.35 * evidence_strength))
                else:
                    direct_answer = f"Based on {doc.title}, no direct matching text was found for this query."
                    confidence = min(0.30, 0.10 + (0.20 * evidence_strength))

        sources = []
        feedback_applied = False
        for c in ranked_candidates[:top_k]:
            feedback_boost = float(c.get("feedback_boost", 0.0))
            feedback_applied = feedback_applied or abs(feedback_boost) > 0.00001
            sources.append({
                "chunk_id": c.get("chunk_id", ""),
                "chunk_index": c.get("chunk_index", 0),
                "content": c.get("content", ""),
                "relevance_score": round(float(c.get("final_score", c.get("reranked_score", c.get("fused_score", 0.0)))), 4),
                "retrieval_source": c.get("retrieval_source", "hybrid"),
                "bm25_score": round(float(c.get("bm25_score", 0.0)), 4),
                "dense_score": round(float(c.get("dense_score", 0.0)), 4),
                "fused_score": round(float(c.get("fused_score", 0.0)), 4),
                "feedback_boost": round(feedback_boost, 4),
                "char_start": c.get("char_start", 0),
                "char_end": c.get("char_end", 0),
            })

        execution_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "doc_id": doc.doc_id,
            "document_title": doc.title,
            "filename": doc.filename,
            "question": question,
            "category": category,
            "direct_answer": direct_answer,
            "confidence": round(confidence, 3),
            "key_points": key_points,
            "sources": sources,
            "feedback_applied": feedback_applied,
            "pipeline_stages": {
                "bm25": bool(bm25_candidates),
                "dense": bool(dense_candidates),
                "weighted_score_fusion": True,
                "cross_encoder": enable_rerank,
                "feedback_adaptation": enable_feedback,
            },
            "execution_time_ms": execution_time_ms
        }

    def get_document_overview(self, db: Session, doc_id: str) -> Dict[str, Any]:
        doc = db.query(Document).filter(Document.doc_id == doc_id).first()
        if not doc:
            raise ValueError(f"Document with ID '{doc_id}' not found.")

        chunks = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.doc_id == doc_id)
            .order_by(DocumentChunk.chunk_index.asc())
            .limit(8)
            .all()
        )

        all_text = " ".join([c.content for c in chunks])

        # Check if resume
        is_resume = any(w in all_text.lower() for w in ["resume", "curriculum vitae", "cvr college", "bachelor of technology", "technical skills", "cgpa"])
        if is_resume:
            suggested_categories = [
                "Key Projects",
                "Technical Skills",
                "Work Experience",
                "Education & Academics",
                "Certifications"
            ]
            suggested_questions = [
                "list the projects mentioned in the resume",
                "What technical skills and programming languages are listed?",
                "What is the candidate's work experience and role?",
                "What are the education details and degree?",
                "What certifications has the candidate completed?"
            ]
        else:
            suggested_categories = [
                "Executive Summary",
                "Key Recommendations & Actions",
                "Error Codes & Diagnostics",
                "Infrastructure & Memory Protocols",
                "Networking & DNS Failures"
            ]
            suggested_questions = [
                "What conclusions or recommendations does the document provide?",
                "What error codes and failure types are documented?",
                "How should Kubernetes pod memory evictions be resolved?",
                "What action is required for authentication failure SEC-AUTH-901?"
            ]

        return {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "filename": doc.filename,
            "file_type": doc.file_type,
            "chunk_count": doc.chunk_count,
            "suggested_categories": suggested_categories,
            "suggested_questions": suggested_questions
        }
