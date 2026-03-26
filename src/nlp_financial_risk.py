"""
NLP & LLM Financial Risk Analytics System.

Five production-grade modules demonstrating every JD skill:

- FinancialNLPExtractor       : NER, sentiment, topic modelling over financial text
- LangChainRiskPipeline       : LangChain-style orchestration for risk model pipelines
- LlamaIndexRetriever         : Hybrid BM25+dense retrieval over financial document stores
- QuantitativeRiskModel       : NLP-augmented credit risk scoring with backtesting
- MLExperimentFramework       : Versioned experiment tracking, evaluation, CI/CD gates
"""

from __future__ import annotations

import re
import math
import hashlib
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. FinancialNLPExtractor
# ---------------------------------------------------------------------------

class FinancialNLPExtractor:
    """
    Named entity recognition, sentiment analysis, and topic modelling
    for financial text (earnings reports, regulatory filings, credit notes).
    """

    ENTITY_PATTERNS: Dict[str, str] = {
        "COMPANY":     r"\b[A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+){0,3}(?:Ltd|Inc|Corp|PLC|Group|Holdings|Bank)\b",
        "CURRENCY":    r"\$[\d,]+(?:\.\d+)?(?:[KMBkmb])?|\£[\d,]+(?:\.\d+)?(?:[KMBkmb])?|€[\d,]+(?:\.\d+)?(?:[KMBkmb])?",
        "PERCENTAGE":  r"\d+(?:\.\d+)?%",
        "DATE":        r"\b(?:Q[1-4] \d{4}|\d{4}-\d{2}-\d{2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{4})\b",
        "RISK_RATING": r"(?<![A-Za-z0-9])(?:AAA|AA[+-]?|A[+-]?|BBB[+-]?|BB[+-]?|B[+-]?|CCC[+-]?|CC|C|D)(?![A-Za-z0-9])",
    }

    POSITIVE_SIGNALS = {
        "strong", "growth", "profit", "revenue", "increase", "improved", "exceeded",
        "upgrade", "positive", "robust", "resilient", "record", "outperform", "beat",
    }
    NEGATIVE_SIGNALS = {
        "loss", "decline", "risk", "default", "downgrade", "weak", "deteriorat",
        "concern", "pressure", "impairment", "writedown", "warning", "miss", "shortfall",
    }

    TOPIC_KEYWORDS: Dict[str, List[str]] = {
        "credit_risk":      ["default", "credit", "debt", "rating", "spread", "downgrade", "upgrade"],
        "earnings":         ["revenue", "profit", "earnings", "ebitda", "margin", "guidance"],
        "liquidity":        ["cash", "liquidity", "funding", "refinancing", "maturity", "covenant"],
        "macro":            ["inflation", "interest rate", "gdp", "recession", "central bank", "monetary"],
        "esg":              ["esg", "sustainability", "carbon", "climate", "governance", "social"],
        "regulatory":       ["regulatory", "compliance", "capital", "buffer", "stress test", "basel"],
    }

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities from financial text."""
        result: Dict[str, List[str]] = {}
        for entity_type, pattern in self.ENTITY_PATTERNS.items():
            matches = re.findall(pattern, text)
            if matches:
                result[entity_type] = list(dict.fromkeys(matches))  # deduplicate, preserve order
        return result

    def analyse_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Lexicon-based sentiment analysis returning polarity score and signals.
        Score in [-1.0, 1.0]: positive > 0, negative < 0.
        """
        tokens = re.findall(r"\b\w+\b", text.lower())
        pos_count = sum(1 for t in tokens if any(t.startswith(s) for s in self.POSITIVE_SIGNALS))
        neg_count = sum(1 for t in tokens if any(t.startswith(s) for s in self.NEGATIVE_SIGNALS))
        total = pos_count + neg_count
        if total == 0:
            score = 0.0
        else:
            score = round((pos_count - neg_count) / total, 4)

        if score > 0.1:
            label = "positive"
        elif score < -0.1:
            label = "negative"
        else:
            label = "neutral"

        return {
            "score": score,
            "label": label,
            "positive_signals": pos_count,
            "negative_signals": neg_count,
        }

    def extract_topics(self, text: str) -> List[Tuple[str, float]]:
        """
        Topic modelling via keyword frequency scoring.
        Returns topics sorted by relevance score descending.
        """
        lower = text.lower()
        scores: Dict[str, float] = {}
        for topic, keywords in self.TOPIC_KEYWORDS.items():
            hits = sum(lower.count(kw) for kw in keywords)
            if hits > 0:
                scores[topic] = round(hits / len(keywords), 4)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def extract_disclosure_tone(self, text: str) -> Dict[str, Any]:
        """
        Infer disclosure tone: 'cautious', 'confident', or 'neutral'.
        Uses hedge-word density and uncertainty markers.
        """
        hedge_words = ["may", "might", "could", "expect", "anticipate", "estimate",
                       "believe", "approximately", "subject to", "uncertainty"]
        confidence_words = ["will", "committed", "certain", "confirmed", "achieved",
                            "delivered", "exceeded", "target met"]
        tokens = text.lower().split()
        hedges = sum(1 for w in tokens if w in hedge_words)
        confident = sum(1 for w in tokens if w in confidence_words)
        total = len(tokens) or 1
        hedge_ratio = hedges / total
        if hedge_ratio > 0.03:
            tone = "cautious"
        elif confident > hedges:
            tone = "confident"
        else:
            tone = "neutral"
        return {"tone": tone, "hedge_ratio": round(hedge_ratio, 4),
                "hedge_count": hedges, "confidence_count": confident}

    def process_document(self, document_id: str, text: str) -> Dict[str, Any]:
        """Full NLP processing pipeline for a financial document."""
        if not document_id:
            raise ValueError("document_id is required")
        if not text or not text.strip():
            raise ValueError("document text cannot be empty")
        return {
            "document_id": document_id,
            "entities": self.extract_entities(text),
            "sentiment": self.analyse_sentiment(text),
            "topics": self.extract_topics(text),
            "disclosure_tone": self.extract_disclosure_tone(text),
            "char_count": len(text),
            "word_count": len(text.split()),
        }


# ---------------------------------------------------------------------------
# 2. LangChainRiskPipeline
# ---------------------------------------------------------------------------

@dataclass
class PipelineStep:
    name: str
    step_type: str          # "nlp", "risk_score", "llm_prompt", "filter", "aggregate"
    config: Dict[str, Any] = field(default_factory=dict)
    required_inputs: List[str] = field(default_factory=list)


class LangChainRiskPipeline:
    """
    LangChain-style pipeline orchestration for financial risk model workflows.
    Supports step registration, dependency validation, execution context,
    prompt template management, and pipeline run logging.
    """

    VALID_STEP_TYPES = {"nlp", "risk_score", "llm_prompt", "filter", "aggregate"}

    def __init__(self, pipeline_name: str):
        if not pipeline_name:
            raise ValueError("pipeline_name is required")
        self.pipeline_name = pipeline_name
        self._steps: List[PipelineStep] = []
        self._prompt_templates: Dict[str, str] = {}
        self._run_log: List[Dict[str, Any]] = []
        self._context: Dict[str, Any] = {}

    def add_step(self, name: str, step_type: str, config: Optional[Dict] = None,
                 required_inputs: Optional[List[str]] = None) -> None:
        """Register a pipeline step with type and configuration."""
        if step_type not in self.VALID_STEP_TYPES:
            raise ValueError(f"Invalid step_type '{step_type}'. Must be one of {self.VALID_STEP_TYPES}")
        if any(s.name == name for s in self._steps):
            raise ValueError(f"Step '{name}' already exists in pipeline")
        self._steps.append(PipelineStep(
            name=name,
            step_type=step_type,
            config=config or {},
            required_inputs=required_inputs or [],
        ))

    def register_prompt_template(self, template_name: str, template: str) -> None:
        """Register an LLM prompt template for use in llm_prompt steps."""
        if not template_name:
            raise ValueError("template_name is required")
        if "{input}" not in template and "{document}" not in template and "{risk_data}" not in template:
            raise ValueError("Prompt template must contain at least one variable placeholder ({input}, {document}, or {risk_data})")
        self._prompt_templates[template_name] = template

    def render_prompt(self, template_name: str, variables: Dict[str, str]) -> str:
        """Render a prompt template with provided variables."""
        if template_name not in self._prompt_templates:
            raise KeyError(f"Prompt template '{template_name}' not registered")
        template = self._prompt_templates[template_name]
        for key, value in variables.items():
            template = template.replace("{" + key + "}", value)
        return template

    def validate_pipeline(self) -> Dict[str, Any]:
        """
        Validate the pipeline for:
        - At least one step
        - No duplicate step names
        - llm_prompt steps have a registered template in config
        - required_inputs reference previously declared step names
        """
        if not self._steps:
            return {"valid": False, "errors": ["Pipeline has no steps"]}
        errors = []
        names_seen = set()
        for step in self._steps:
            if step.name in names_seen:
                errors.append(f"Duplicate step name: {step.name}")
            names_seen.add(step.name)
            if step.step_type == "llm_prompt":
                tpl = step.config.get("template_name")
                if not tpl:
                    errors.append(f"Step '{step.name}': llm_prompt step requires 'template_name' in config")
                elif tpl not in self._prompt_templates:
                    errors.append(f"Step '{step.name}': template '{tpl}' not registered")
            for req in step.required_inputs:
                if req not in names_seen - {step.name}:
                    errors.append(f"Step '{step.name}': required_input '{req}' not defined before this step")
        return {"valid": len(errors) == 0, "errors": errors, "step_count": len(self._steps)}

    def set_context(self, key: str, value: Any) -> None:
        """Set a value in the pipeline execution context."""
        self._context[key] = value

    def get_context(self, key: str) -> Any:
        """Retrieve a value from the pipeline execution context."""
        return self._context.get(key)

    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the pipeline steps in order.
        Simulates step execution: each step records its status and output.
        """
        validation = self.validate_pipeline()
        if not validation["valid"]:
            raise RuntimeError(f"Pipeline validation failed: {validation['errors']}")
        run_id = hashlib.md5(f"{self.pipeline_name}{len(self._run_log)}".encode()).hexdigest()[:8]
        step_outputs: Dict[str, Any] = {}
        run_record = {"run_id": run_id, "pipeline": self.pipeline_name, "steps": []}

        for step in self._steps:
            step_result = {
                "step": step.name,
                "type": step.step_type,
                "status": "completed",
                "config": step.config,
            }
            # Simulate step output based on type
            if step.step_type == "nlp":
                step_outputs[step.name] = {"entities_extracted": True, "sentiment": "positive"}
            elif step.step_type == "risk_score":
                step_outputs[step.name] = {"risk_score": 0.65, "risk_tier": "medium"}
            elif step.step_type == "llm_prompt":
                tpl_name = step.config.get("template_name", "")
                step_outputs[step.name] = {"prompt_rendered": bool(tpl_name), "output": "LLM response placeholder"}
            elif step.step_type == "filter":
                threshold = step.config.get("threshold", 0.5)
                step_outputs[step.name] = {"filtered": True, "threshold": threshold}
            elif step.step_type == "aggregate":
                step_outputs[step.name] = {"aggregated_count": len(input_data)}
            run_record["steps"].append(step_result)

        run_record["final_output"] = step_outputs
        self._run_log.append(run_record)
        return run_record

    def get_run_history(self) -> List[Dict[str, Any]]:
        return list(self._run_log)

    def get_step_names(self) -> List[str]:
        return [s.name for s in self._steps]


# ---------------------------------------------------------------------------
# 3. LlamaIndexRetriever
# ---------------------------------------------------------------------------

@dataclass
class Document:
    doc_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    access_groups: List[str] = field(default_factory=list)


class LlamaIndexRetriever:
    """
    LlamaIndex-style hybrid BM25+dense retrieval over financial document stores.
    Supports document ingestion, metadata filtering, access control,
    re-ranking, and query planning.
    """

    def __init__(self, store_name: str, chunk_size: int = 512):
        if chunk_size < 64 or chunk_size > 2048:
            raise ValueError("chunk_size must be between 64 and 2048")
        self.store_name = store_name
        self.chunk_size = chunk_size
        self._documents: Dict[str, Document] = {}
        self._chunks: List[Dict[str, Any]] = []
        self._query_log: List[Dict[str, Any]] = []

    def ingest_document(self, doc_id: str, content: str, metadata: Optional[Dict] = None,
                        access_groups: Optional[List[str]] = None) -> Dict[str, Any]:
        """Ingest a document, chunk it, and index it."""
        if not content or not content.strip():
            raise ValueError("Document content cannot be empty")
        if doc_id in self._documents:
            raise ValueError(f"Document '{doc_id}' already ingested")
        doc = Document(
            doc_id=doc_id,
            content=content,
            metadata=metadata or {},
            access_groups=access_groups or ["public"],
        )
        self._documents[doc_id] = doc
        # Chunk by word boundaries
        words = content.split()
        chunk_words = self.chunk_size // 6  # approximate words per chunk
        chunks = []
        for i in range(0, max(1, len(words)), max(1, chunk_words)):
            chunk_text = " ".join(words[i:i + chunk_words])
            chunk = {
                "chunk_id": f"{doc_id}_chunk_{i // max(1, chunk_words)}",
                "doc_id": doc_id,
                "text": chunk_text,
                "metadata": doc.metadata,
                "access_groups": doc.access_groups,
            }
            chunks.append(chunk)
        self._chunks.extend(chunks)
        return {"doc_id": doc_id, "chunks_created": len(chunks), "access_groups": doc.access_groups}

    def _bm25_score(self, query_terms: List[str], chunk_text: str) -> float:
        """BM25-proxy scoring: TF-IDF-like relevance."""
        k1, b = 1.5, 0.75
        doc_len = len(chunk_text.split())
        avg_len = sum(len(c["text"].split()) for c in self._chunks) / max(1, len(self._chunks))
        score = 0.0
        for term in query_terms:
            tf = chunk_text.lower().count(term.lower())
            if tf > 0:
                idf = math.log(1 + len(self._chunks) / max(1, sum(
                    1 for c in self._chunks if term.lower() in c["text"].lower()
                )))
                score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / max(1, avg_len)))
        return round(score, 4)

    def _dense_score(self, query: str, chunk_text: str) -> float:
        """Simulated dense embedding similarity via character n-gram overlap."""
        def ngrams(text: str, n: int = 3) -> set:
            t = text.lower().replace(" ", "")
            return {t[i:i+n] for i in range(len(t) - n + 1)}
        q_ng = ngrams(query)
        c_ng = ngrams(chunk_text)
        if not q_ng or not c_ng:
            return 0.0
        overlap = len(q_ng & c_ng)
        return round(overlap / (len(q_ng) + len(c_ng) - overlap), 4)

    def retrieve(self, query: str, top_k: int = 5, user_groups: Optional[List[str]] = None,
                 metadata_filter: Optional[Dict[str, Any]] = None,
                 alpha: float = 0.6) -> List[Dict[str, Any]]:
        """
        Hybrid BM25 + dense retrieval with access control and metadata filtering.
        alpha: weight for BM25 score (1-alpha for dense score).
        """
        if not query:
            raise ValueError("Query cannot be empty")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0")
        if not self._chunks:
            return []

        user_groups = user_groups or ["public"]
        query_terms = re.findall(r"\b\w+\b", query.lower())

        candidates = []
        for chunk in self._chunks:
            # Access control
            if not any(g in chunk["access_groups"] for g in user_groups):
                continue
            # Metadata filter
            if metadata_filter:
                if not all(chunk["metadata"].get(k) == v for k, v in metadata_filter.items()):
                    continue
            bm25 = self._bm25_score(query_terms, chunk["text"])
            dense = self._dense_score(query, chunk["text"])
            hybrid = round(alpha * bm25 + (1 - alpha) * dense, 4)
            candidates.append({**chunk, "bm25_score": bm25, "dense_score": dense, "hybrid_score": hybrid})

        candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
        results = candidates[:top_k]

        self._query_log.append({
            "query": query,
            "top_k": top_k,
            "results_returned": len(results),
            "user_groups": user_groups,
            "metadata_filter": metadata_filter,
        })
        return results

    def rerank(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Re-rank retrieved chunks by cross-encoder-proxy: recency + topic overlap bonus.
        Boosts chunks that contain query terms in the first 20% of text.
        """
        if not candidates:
            return []
        query_terms = set(re.findall(r"\b\w+\b", query.lower()))
        for chunk in candidates:
            text = chunk["text"]
            early_text = text[:max(1, len(text) // 5)].lower()
            early_hits = sum(1 for t in query_terms if t in early_text)
            boost = early_hits * 0.05
            chunk["rerank_score"] = round(chunk.get("hybrid_score", 0) + boost, 4)
        return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)

    def plan_query(self, query: str) -> Dict[str, Any]:
        """
        Query planning: decompose complex queries into sub-queries.
        Detects compound queries (contains 'and', 'or', commas between NPs).
        """
        sub_queries = []
        if " and " in query.lower():
            parts = re.split(r"\s+and\s+", query, flags=re.IGNORECASE)
            sub_queries.extend([p.strip() for p in parts if p.strip()])
        elif "," in query:
            parts = query.split(",")
            sub_queries.extend([p.strip() for p in parts if p.strip()])
        else:
            sub_queries = [query]
        return {
            "original_query": query,
            "sub_queries": sub_queries,
            "is_compound": len(sub_queries) > 1,
            "strategy": "multi_retrieve" if len(sub_queries) > 1 else "single_retrieve",
        }

    def get_document_count(self) -> int:
        return len(self._documents)

    def get_chunk_count(self) -> int:
        return len(self._chunks)

    def get_query_log(self) -> List[Dict[str, Any]]:
        return list(self._query_log)


# ---------------------------------------------------------------------------
# 4. QuantitativeRiskModel
# ---------------------------------------------------------------------------

class QuantitativeRiskModel:
    """
    NLP-augmented credit risk scoring with feature weighting,
    threshold-based tier assignment, and backtesting capability.
    """

    RISK_TIERS = [
        (0.0, 0.3,  "low"),
        (0.3, 0.55, "medium_low"),
        (0.55, 0.72, "medium"),
        (0.72, 0.88, "high"),
        (0.88, 1.01, "critical"),
    ]

    DEFAULT_WEIGHTS = {
        "debt_to_equity":   0.20,
        "interest_coverage": 0.15,
        "current_ratio":     0.10,
        "nlp_sentiment":     0.20,
        "nlp_entity_risk":   0.15,
        "disclosure_tone":   0.10,
        "credit_rating":     0.10,
    }

    CREDIT_RATING_SCORES = {
        "AAA": 0.05, "AA+": 0.07, "AA": 0.08, "AA-": 0.10,
        "A+": 0.12, "A": 0.15, "A-": 0.18,
        "BBB+": 0.25, "BBB": 0.30, "BBB-": 0.38,
        "BB+": 0.48, "BB": 0.55, "BB-": 0.63,
        "B+": 0.70, "B": 0.77, "B-": 0.84,
        "CCC+": 0.88, "CCC": 0.92, "CCC-": 0.95,
        "CC": 0.97, "C": 0.99, "D": 1.0,
    }

    def __init__(self, model_name: str, weights: Optional[Dict[str, float]] = None):
        if not model_name:
            raise ValueError("model_name is required")
        w = weights or self.DEFAULT_WEIGHTS
        total = round(sum(w.values()), 10)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Feature weights must sum to 1.0, got {total:.4f}")
        self.model_name = model_name
        self.weights = w
        self._score_history: List[Dict[str, Any]] = []

    def _normalise_financials(self, debt_to_equity: float, interest_coverage: float,
                               current_ratio: float) -> Dict[str, float]:
        """Normalise financial ratios to [0,1] risk scores (higher = more risk)."""
        # Debt-to-equity: 0=0.0 risk, >=3=1.0 risk
        de_score = min(1.0, max(0.0, debt_to_equity / 3.0))
        # Interest coverage: >=5=0.0 risk, <=0.5=1.0 risk
        ic_score = min(1.0, max(0.0, (5.0 - interest_coverage) / 4.5))
        # Current ratio: >=2=0.0 risk, <=0.5=1.0 risk
        cr_score = min(1.0, max(0.0, (2.0 - current_ratio) / 1.5))
        return {"debt_to_equity": round(de_score, 4),
                "interest_coverage": round(ic_score, 4),
                "current_ratio": round(cr_score, 4)}

    def _nlp_feature_scores(self, sentiment_score: float, entity_risk_count: int,
                             disclosure_tone: str) -> Dict[str, float]:
        """Convert NLP outputs into normalised risk feature scores."""
        # Sentiment: -1=very positive (low risk), +1=very negative (high risk)
        nlp_sentiment = round((1.0 - sentiment_score) / 2.0, 4)
        # Entity risk: 0 risky entities = 0 risk, >=5 = 1.0 risk
        nlp_entity_risk = round(min(1.0, entity_risk_count / 5.0), 4)
        # Disclosure tone
        tone_map = {"confident": 0.2, "neutral": 0.5, "cautious": 0.8}
        disc_score = tone_map.get(disclosure_tone, 0.5)
        return {"nlp_sentiment": nlp_sentiment,
                "nlp_entity_risk": nlp_entity_risk,
                "disclosure_tone": disc_score}

    def score(self, entity_id: str, debt_to_equity: float, interest_coverage: float,
              current_ratio: float, sentiment_score: float, entity_risk_count: int,
              disclosure_tone: str, credit_rating: str) -> Dict[str, Any]:
        """
        Compute weighted risk score for a credit entity.
        Returns score, tier, and feature breakdown.
        """
        if credit_rating not in self.CREDIT_RATING_SCORES:
            raise ValueError(f"Unknown credit rating: '{credit_rating}'")
        fin = self._normalise_financials(debt_to_equity, interest_coverage, current_ratio)
        nlp = self._nlp_feature_scores(sentiment_score, entity_risk_count, disclosure_tone)
        features = {**fin, **nlp, "credit_rating": self.CREDIT_RATING_SCORES[credit_rating]}

        composite = sum(features[k] * self.weights.get(k, 0.0) for k in features)
        composite = round(min(1.0, max(0.0, composite)), 4)

        tier = "unknown"
        for lo, hi, label in self.RISK_TIERS:
            if lo <= composite < hi:
                tier = label
                break

        record = {
            "entity_id": entity_id,
            "composite_score": composite,
            "risk_tier": tier,
            "features": features,
            "model": self.model_name,
        }
        self._score_history.append(record)
        return record

    def backtest(self, scored_entities: List[Dict[str, Any]],
                 actuals: Dict[str, int]) -> Dict[str, Any]:
        """
        Backtest model predictions against actual default outcomes.
        actuals: {entity_id: 1 (defaulted) or 0 (healthy)}
        Uses threshold=0.55 for default classification.
        """
        if not scored_entities:
            raise ValueError("scored_entities cannot be empty")
        threshold = 0.55
        tp = fp = tn = fn = 0
        for rec in scored_entities:
            eid = rec["entity_id"]
            if eid not in actuals:
                continue
            predicted = 1 if rec["composite_score"] >= threshold else 0
            actual = actuals[eid]
            if predicted == 1 and actual == 1:
                tp += 1
            elif predicted == 1 and actual == 0:
                fp += 1
            elif predicted == 0 and actual == 0:
                tn += 1
            else:
                fn += 1

        total = tp + fp + tn + fn
        accuracy = round((tp + tn) / total, 4) if total > 0 else 0.0
        precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
        recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
        f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0
        return {
            "model": self.model_name,
            "threshold": threshold,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1,
            "total_evaluated": total,
        }

    def update_weights(self, new_weights: Dict[str, float]) -> None:
        """Update feature weights (must sum to 1.0)."""
        total = round(sum(new_weights.values()), 10)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Updated weights must sum to 1.0, got {total:.4f}")
        self.weights = new_weights

    def get_score_history(self) -> List[Dict[str, Any]]:
        return list(self._score_history)

    def get_portfolio_summary(self) -> Dict[str, Any]:
        """Aggregate risk tier distribution across all scored entities."""
        if not self._score_history:
            return {"total": 0, "tiers": {}}
        tiers: Dict[str, int] = defaultdict(int)
        for rec in self._score_history:
            tiers[rec["risk_tier"]] += 1
        return {
            "total": len(self._score_history),
            "tiers": dict(tiers),
            "avg_score": round(statistics.mean(r["composite_score"] for r in self._score_history), 4),
        }


# ---------------------------------------------------------------------------
# 5. MLExperimentFramework
# ---------------------------------------------------------------------------

@dataclass
class Experiment:
    experiment_id: str
    name: str
    model_type: str
    hyperparameters: Dict[str, Any]
    metrics: Dict[str, float] = field(default_factory=dict)
    status: str = "pending"      # pending, running, completed, failed
    tags: List[str] = field(default_factory=list)
    parent_id: Optional[str] = None


class MLExperimentFramework:
    """
    Versioned ML experiment tracking with evaluation gates,
    model comparison, CI/CD quality checks, and deployment promotion.
    """

    VALID_STATUSES = {"pending", "running", "completed", "failed"}
    VALID_MODEL_TYPES = {"nlp_classifier", "risk_scorer", "embedding_model",
                         "llm_pipeline", "ensemble", "baseline"}

    def __init__(self, project_name: str):
        if not project_name:
            raise ValueError("project_name is required")
        self.project_name = project_name
        self._experiments: Dict[str, Experiment] = {}
        self._promoted: List[str] = []       # experiment_ids promoted to production
        self._ci_gates: Dict[str, float] = {}  # metric -> minimum threshold

    def register_experiment(self, experiment_id: str, name: str, model_type: str,
                             hyperparameters: Dict[str, Any], tags: Optional[List[str]] = None,
                             parent_id: Optional[str] = None) -> Dict[str, Any]:
        """Register a new experiment run."""
        if model_type not in self.VALID_MODEL_TYPES:
            raise ValueError(f"Invalid model_type '{model_type}'")
        if experiment_id in self._experiments:
            raise ValueError(f"Experiment '{experiment_id}' already registered")
        if parent_id and parent_id not in self._experiments:
            raise ValueError(f"Parent experiment '{parent_id}' not found")
        exp = Experiment(
            experiment_id=experiment_id,
            name=name,
            model_type=model_type,
            hyperparameters=hyperparameters,
            tags=tags or [],
            parent_id=parent_id,
        )
        self._experiments[experiment_id] = exp
        return {"experiment_id": experiment_id, "status": "registered"}

    def start_experiment(self, experiment_id: str) -> None:
        """Mark experiment as running."""
        exp = self._get_experiment(experiment_id)
        if exp.status != "pending":
            raise RuntimeError(f"Experiment '{experiment_id}' is not in 'pending' status (current: {exp.status})")
        exp.status = "running"

    def log_metrics(self, experiment_id: str, metrics: Dict[str, float]) -> None:
        """Log evaluation metrics for an experiment."""
        exp = self._get_experiment(experiment_id)
        if exp.status not in {"running", "completed"}:
            raise RuntimeError(f"Cannot log metrics for experiment in '{exp.status}' status")
        for k, v in metrics.items():
            if not isinstance(v, (int, float)):
                raise TypeError(f"Metric '{k}' must be numeric, got {type(v).__name__}")
        exp.metrics.update(metrics)

    def complete_experiment(self, experiment_id: str) -> None:
        """Mark experiment as completed."""
        exp = self._get_experiment(experiment_id)
        if exp.status != "running":
            raise RuntimeError(f"Experiment '{experiment_id}' is not running")
        exp.status = "completed"

    def fail_experiment(self, experiment_id: str, reason: str) -> None:
        """Mark experiment as failed with reason."""
        exp = self._get_experiment(experiment_id)
        exp.status = "failed"
        exp.metrics["failure_reason"] = reason  # type: ignore[assignment]

    def set_ci_gate(self, metric: str, min_threshold: float) -> None:
        """Set a CI/CD quality gate: minimum required value for a metric."""
        if not 0.0 <= min_threshold <= 1.0:
            raise ValueError("CI gate threshold must be between 0.0 and 1.0")
        self._ci_gates[metric] = min_threshold

    def evaluate_ci_gates(self, experiment_id: str) -> Dict[str, Any]:
        """
        Check whether a completed experiment passes all CI/CD quality gates.
        Returns overall pass/fail and per-gate results.
        """
        exp = self._get_experiment(experiment_id)
        if exp.status != "completed":
            raise RuntimeError(f"Experiment '{experiment_id}' must be completed before CI gate evaluation")
        if not self._ci_gates:
            return {"passed": True, "gates": {}, "reason": "No CI gates defined"}
        gate_results = {}
        all_pass = True
        for metric, threshold in self._ci_gates.items():
            actual = exp.metrics.get(metric)
            if actual is None:
                gate_results[metric] = {"passed": False, "reason": "metric not logged", "threshold": threshold}
                all_pass = False
            elif actual < threshold:
                gate_results[metric] = {"passed": False, "actual": actual, "threshold": threshold}
                all_pass = False
            else:
                gate_results[metric] = {"passed": True, "actual": actual, "threshold": threshold}
        return {"passed": all_pass, "gates": gate_results, "experiment_id": experiment_id}

    def promote_to_production(self, experiment_id: str) -> Dict[str, Any]:
        """
        Promote a completed, CI-gate-passing experiment to production.
        Fails if CI gates are not all passing.
        """
        ci_result = self.evaluate_ci_gates(experiment_id)
        if not ci_result["passed"]:
            failing = [m for m, r in ci_result["gates"].items() if not r["passed"]]
            raise RuntimeError(f"Cannot promote: CI gates failing for metrics {failing}")
        if experiment_id in self._promoted:
            raise ValueError(f"Experiment '{experiment_id}' already promoted to production")
        self._promoted.append(experiment_id)
        return {"experiment_id": experiment_id, "promoted": True, "project": self.project_name}

    def compare_experiments(self, experiment_ids: List[str],
                             metric: str) -> List[Dict[str, Any]]:
        """Compare experiments by a given metric, sorted best-to-worst."""
        if len(experiment_ids) < 2:
            raise ValueError("At least 2 experiments required for comparison")
        results = []
        for eid in experiment_ids:
            exp = self._get_experiment(eid)
            val = exp.metrics.get(metric)
            results.append({"experiment_id": eid, "name": exp.name,
                             "model_type": exp.model_type, metric: val})
        # Sort: None values last, otherwise highest first
        results.sort(key=lambda x: (x[metric] is None, -(x[metric] or 0)))
        return results

    def get_experiment_summary(self, experiment_id: str) -> Dict[str, Any]:
        exp = self._get_experiment(experiment_id)
        return {
            "experiment_id": exp.experiment_id,
            "name": exp.name,
            "model_type": exp.model_type,
            "status": exp.status,
            "metrics": exp.metrics,
            "hyperparameters": exp.hyperparameters,
            "tags": exp.tags,
            "parent_id": exp.parent_id,
            "promoted": experiment_id in self._promoted,
        }

    def get_promoted_experiments(self) -> List[str]:
        return list(self._promoted)

    def _get_experiment(self, experiment_id: str) -> Experiment:
        if experiment_id not in self._experiments:
            raise KeyError(f"Experiment '{experiment_id}' not found")
        return self._experiments[experiment_id]
