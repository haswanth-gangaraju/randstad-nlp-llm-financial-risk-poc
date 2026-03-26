"""
Tests for NLP & LLM Financial Risk Analytics System.
Pure Python stdlib + pytest — no external ML libraries required.
"""
import pytest
from src.nlp_financial_risk import (
    FinancialNLPExtractor,
    LangChainRiskPipeline,
    LlamaIndexRetriever,
    QuantitativeRiskModel,
    MLExperimentFramework,
)


# ============================================================
# FinancialNLPExtractor
# ============================================================

class TestFinancialNLPExtractorEntities:
    def setup_method(self):
        self.extractor = FinancialNLPExtractor()

    def test_extracts_currency_entities(self):
        text = "Revenue grew to $2.5B driven by core lending."
        result = self.extractor.extract_entities(text)
        assert "CURRENCY" in result
        assert any("$" in c for c in result["CURRENCY"])

    def test_extracts_percentage_entities(self):
        text = "Net margin improved by 12.5% year-on-year."
        result = self.extractor.extract_entities(text)
        assert "PERCENTAGE" in result
        assert "12.5%" in result["PERCENTAGE"]

    def test_extracts_risk_rating(self):
        text = "Moody's assigned an AA- rating to the issuer."
        result = self.extractor.extract_entities(text)
        assert "RISK_RATING" in result
        assert "AA-" in result["RISK_RATING"]

    def test_extracts_date_q_format(self):
        text = "Results for Q3 2024 exceeded expectations."
        result = self.extractor.extract_entities(text)
        assert "DATE" in result
        assert "Q3 2024" in result["DATE"]

    def test_no_entities_empty_text(self):
        result = self.extractor.extract_entities("no entities here at all")
        assert result == {} or all(len(v) == 0 for v in result.values())

    def test_deduplicates_entities(self):
        text = "Revenue: $1M, profit: $1M, forecast: $1M"
        result = self.extractor.extract_entities(text)
        assert result.get("CURRENCY", ["$1M"]).count("$1M") == 1


class TestFinancialNLPExtractorSentiment:
    def setup_method(self):
        self.extractor = FinancialNLPExtractor()

    def test_positive_sentiment(self):
        text = "Strong growth and record revenue exceeded all profit targets."
        result = self.extractor.analyse_sentiment(text)
        assert result["label"] == "positive"
        assert result["score"] > 0

    def test_negative_sentiment(self):
        text = "Significant loss and default risk caused a sharp decline in revenue."
        result = self.extractor.analyse_sentiment(text)
        assert result["label"] == "negative"
        assert result["score"] < 0

    def test_neutral_sentiment(self):
        text = "The company released its quarterly report on schedule."
        result = self.extractor.analyse_sentiment(text)
        assert result["label"] == "neutral"

    def test_sentiment_keys_present(self):
        result = self.extractor.analyse_sentiment("Revenue increased but debt risk remains.")
        for key in ["score", "label", "positive_signals", "negative_signals"]:
            assert key in result

    def test_sentiment_score_range(self):
        result = self.extractor.analyse_sentiment("Growth and profit.")
        assert -1.0 <= result["score"] <= 1.0


class TestFinancialNLPExtractorTopics:
    def setup_method(self):
        self.extractor = FinancialNLPExtractor()

    def test_credit_risk_topic_detected(self):
        text = "Credit spread widened as default risk increased following the downgrade."
        topics = dict(self.extractor.extract_topics(text))
        assert "credit_risk" in topics
        assert topics["credit_risk"] > 0

    def test_earnings_topic_detected(self):
        text = "Revenue and EBITDA margin guidance was revised upward."
        topics = dict(self.extractor.extract_topics(text))
        assert "earnings" in topics

    def test_topics_sorted_descending(self):
        text = "Default credit downgrade rating spread debt earnings revenue profit margin."
        topics = self.extractor.extract_topics(text)
        scores = [s for _, s in topics]
        assert scores == sorted(scores, reverse=True)

    def test_no_topics_unrelated_text(self):
        text = "The weather was pleasant and the flowers bloomed."
        topics = self.extractor.extract_topics(text)
        assert len(topics) == 0


class TestFinancialNLPExtractorTone:
    def setup_method(self):
        self.extractor = FinancialNLPExtractor()

    def test_cautious_tone_high_hedges(self):
        text = "We may expect that results could be approximately in line with estimates, subject to uncertainty."
        result = self.extractor.extract_disclosure_tone(text)
        assert result["tone"] == "cautious"
        assert result["hedge_count"] > 0

    def test_confident_tone(self):
        text = "We will deliver on our committed targets. Revenue exceeded guidance. Targets met."
        result = self.extractor.extract_disclosure_tone(text)
        assert result["tone"] == "confident"

    def test_tone_keys_present(self):
        result = self.extractor.extract_disclosure_tone("Standard corporate disclosure.")
        for key in ["tone", "hedge_ratio", "hedge_count", "confidence_count"]:
            assert key in result


class TestFinancialNLPExtractorProcess:
    def setup_method(self):
        self.extractor = FinancialNLPExtractor()

    def test_process_document_returns_all_keys(self):
        result = self.extractor.process_document("DOC001", "Revenue grew by 10%. Credit risk declined.")
        for key in ["document_id", "entities", "sentiment", "topics", "disclosure_tone", "char_count", "word_count"]:
            assert key in result

    def test_process_document_id_preserved(self):
        result = self.extractor.process_document("FILING_001", "Some financial text.")
        assert result["document_id"] == "FILING_001"

    def test_process_empty_text_raises(self):
        with pytest.raises(ValueError, match="empty"):
            self.extractor.process_document("DOC002", "   ")

    def test_process_empty_id_raises(self):
        with pytest.raises(ValueError, match="document_id"):
            self.extractor.process_document("", "Some text.")


# ============================================================
# LangChainRiskPipeline
# ============================================================

class TestLangChainRiskPipelineSetup:
    def setup_method(self):
        self.pipeline = LangChainRiskPipeline("credit_risk_pipeline")

    def test_add_nlp_step(self):
        self.pipeline.add_step("extract_nlp", "nlp")
        assert "extract_nlp" in self.pipeline.get_step_names()

    def test_add_risk_score_step(self):
        self.pipeline.add_step("score", "risk_score")
        assert "score" in self.pipeline.get_step_names()

    def test_duplicate_step_raises(self):
        self.pipeline.add_step("step1", "nlp")
        with pytest.raises(ValueError, match="already exists"):
            self.pipeline.add_step("step1", "filter")

    def test_invalid_step_type_raises(self):
        with pytest.raises(ValueError, match="Invalid step_type"):
            self.pipeline.add_step("bad", "unknown_type")

    def test_empty_pipeline_name_raises(self):
        with pytest.raises(ValueError, match="pipeline_name"):
            LangChainRiskPipeline("")


class TestLangChainRiskPipelinePrompts:
    def setup_method(self):
        self.pipeline = LangChainRiskPipeline("test_pipeline")

    def test_register_and_render_prompt(self):
        self.pipeline.register_prompt_template("risk_summary", "Summarise risk for {document}.")
        rendered = self.pipeline.render_prompt("risk_summary", {"document": "Acme Corp filing"})
        assert "Acme Corp filing" in rendered

    def test_render_unknown_template_raises(self):
        with pytest.raises(KeyError):
            self.pipeline.render_prompt("nonexistent", {})

    def test_prompt_without_placeholder_raises(self):
        with pytest.raises(ValueError, match="placeholder"):
            self.pipeline.register_prompt_template("bad_tpl", "No placeholders here.")

    def test_render_multiple_variables(self):
        self.pipeline.register_prompt_template("multi", "Entity: {input}, Data: {risk_data}")
        rendered = self.pipeline.render_prompt("multi", {"input": "BankX", "risk_data": "high risk"})
        assert "BankX" in rendered and "high risk" in rendered


class TestLangChainRiskPipelineValidation:
    def setup_method(self):
        self.pipeline = LangChainRiskPipeline("validation_pipeline")

    def test_empty_pipeline_invalid(self):
        result = self.pipeline.validate_pipeline()
        assert result["valid"] is False

    def test_valid_pipeline(self):
        self.pipeline.add_step("nlp_step", "nlp")
        self.pipeline.add_step("score_step", "risk_score", required_inputs=["nlp_step"])
        result = self.pipeline.validate_pipeline()
        assert result["valid"] is True
        assert result["step_count"] == 2

    def test_llm_step_missing_template_invalid(self):
        self.pipeline.add_step("llm", "llm_prompt")  # no template_name in config
        result = self.pipeline.validate_pipeline()
        assert result["valid"] is False

    def test_required_input_forward_reference_invalid(self):
        self.pipeline.add_step("step_a", "nlp", required_inputs=["step_b"])  # step_b not yet defined
        result = self.pipeline.validate_pipeline()
        assert result["valid"] is False


class TestLangChainRiskPipelineRun:
    def setup_method(self):
        self.pipeline = LangChainRiskPipeline("run_pipeline")
        self.pipeline.add_step("extract", "nlp")
        self.pipeline.add_step("score", "risk_score", required_inputs=["extract"])

    def test_run_returns_run_id(self):
        result = self.pipeline.run({"doc": "test"})
        assert "run_id" in result

    def test_run_logs_all_steps(self):
        result = self.pipeline.run({})
        assert len(result["steps"]) == 2

    def test_run_history_grows(self):
        self.pipeline.run({})
        self.pipeline.run({})
        assert len(self.pipeline.get_run_history()) == 2

    def test_context_set_and_get(self):
        self.pipeline.set_context("company", "Acme")
        assert self.pipeline.get_context("company") == "Acme"

    def test_context_missing_key_returns_none(self):
        assert self.pipeline.get_context("nonexistent") is None


# ============================================================
# LlamaIndexRetriever
# ============================================================

class TestLlamaIndexRetrieverIngestion:
    def setup_method(self):
        self.retriever = LlamaIndexRetriever("financial_store", chunk_size=128)

    def test_ingest_document(self):
        result = self.retriever.ingest_document("DOC1", "Credit default risk analysis report.")
        assert result["doc_id"] == "DOC1"
        assert result["chunks_created"] >= 1

    def test_ingest_duplicate_raises(self):
        self.retriever.ingest_document("DOC2", "Some content.")
        with pytest.raises(ValueError, match="already ingested"):
            self.retriever.ingest_document("DOC2", "Duplicate content.")

    def test_ingest_empty_content_raises(self):
        with pytest.raises(ValueError, match="empty"):
            self.retriever.ingest_document("DOC3", "   ")

    def test_chunk_size_too_small_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            LlamaIndexRetriever("store", chunk_size=10)

    def test_chunk_size_too_large_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            LlamaIndexRetriever("store", chunk_size=3000)

    def test_document_count_increments(self):
        self.retriever.ingest_document("D1", "Content A.")
        self.retriever.ingest_document("D2", "Content B.")
        assert self.retriever.get_document_count() == 2

    def test_access_groups_assigned(self):
        result = self.retriever.ingest_document("D3", "Restricted content.", access_groups=["analysts"])
        assert "analysts" in result["access_groups"]


class TestLlamaIndexRetrieverRetrieval:
    def setup_method(self):
        self.retriever = LlamaIndexRetriever("test_store", chunk_size=256)
        self.retriever.ingest_document(
            "REPORT1",
            "The credit default rate increased significantly. Loan losses rose by 15%. "
            "Management expects continued pressure on net interest margin. "
            "Risk provisioning has been increased by 20% to cover potential defaults.",
            metadata={"doc_type": "annual_report", "year": 2024},
            access_groups=["analysts", "public"],
        )
        self.retriever.ingest_document(
            "REPORT2",
            "Strong revenue growth driven by investment banking fees. "
            "EBITDA margin improved to 32%. Capital ratios remain well above regulatory requirements.",
            metadata={"doc_type": "earnings", "year": 2024},
            access_groups=["public"],
        )

    def test_retrieve_returns_results(self):
        results = self.retriever.retrieve("credit default risk")
        assert len(results) > 0

    def test_retrieve_empty_query_raises(self):
        with pytest.raises(ValueError, match="Query cannot be empty"):
            self.retriever.retrieve("")

    def test_retrieve_top_k_respected(self):
        results = self.retriever.retrieve("risk", top_k=1)
        assert len(results) <= 1

    def test_retrieve_invalid_top_k_raises(self):
        with pytest.raises(ValueError, match="top_k"):
            self.retriever.retrieve("risk", top_k=0)

    def test_retrieve_invalid_alpha_raises(self):
        with pytest.raises(ValueError, match="alpha"):
            self.retriever.retrieve("risk", alpha=1.5)

    def test_access_control_restricts_results(self):
        # "restricted_group" cannot access any documents
        results = self.retriever.retrieve("credit", user_groups=["restricted_group"])
        assert len(results) == 0

    def test_metadata_filter_applied(self):
        results = self.retriever.retrieve("growth", metadata_filter={"doc_type": "earnings"})
        for r in results:
            assert r["metadata"].get("doc_type") == "earnings"

    def test_hybrid_score_present(self):
        results = self.retriever.retrieve("credit risk")
        for r in results:
            assert "hybrid_score" in r

    def test_query_log_records_query(self):
        self.retriever.retrieve("default rates")
        log = self.retriever.get_query_log()
        assert len(log) == 1
        assert log[0]["query"] == "default rates"

    def test_retrieve_no_chunks_returns_empty(self):
        empty_retriever = LlamaIndexRetriever("empty_store")
        assert empty_retriever.retrieve("anything") == []


class TestLlamaIndexRetrieverRerank:
    def setup_method(self):
        self.retriever = LlamaIndexRetriever("rerank_store", chunk_size=256)
        self.retriever.ingest_document("D1", "Credit default risk analysis and provisioning.")

    def test_rerank_returns_sorted(self):
        results = self.retriever.retrieve("credit default")
        reranked = self.retriever.rerank("credit default", results)
        scores = [r["rerank_score"] for r in reranked]
        assert scores == sorted(scores, reverse=True)

    def test_rerank_empty_returns_empty(self):
        assert self.retriever.rerank("query", []) == []

    def test_rerank_score_added(self):
        results = self.retriever.retrieve("credit")
        reranked = self.retriever.rerank("credit", results)
        for r in reranked:
            assert "rerank_score" in r


class TestLlamaIndexRetrieverQueryPlanning:
    def setup_method(self):
        self.retriever = LlamaIndexRetriever("plan_store")

    def test_simple_query_not_compound(self):
        plan = self.retriever.plan_query("credit risk")
        assert plan["is_compound"] is False
        assert plan["strategy"] == "single_retrieve"

    def test_compound_query_with_and(self):
        plan = self.retriever.plan_query("credit risk and liquidity exposure")
        assert plan["is_compound"] is True
        assert len(plan["sub_queries"]) == 2

    def test_compound_query_with_comma(self):
        plan = self.retriever.plan_query("earnings growth, debt ratio, liquidity")
        assert plan["is_compound"] is True
        assert len(plan["sub_queries"]) == 3

    def test_original_query_preserved(self):
        plan = self.retriever.plan_query("revenue and profit")
        assert plan["original_query"] == "revenue and profit"


# ============================================================
# QuantitativeRiskModel
# ============================================================

class TestQuantitativeRiskModelSetup:
    def test_valid_model_creation(self):
        model = QuantitativeRiskModel("test_model")
        assert model.model_name == "test_model"

    def test_empty_name_raises(self):
        with pytest.raises(ValueError, match="model_name"):
            QuantitativeRiskModel("")

    def test_weights_not_summing_raises(self):
        with pytest.raises(ValueError, match="sum to 1.0"):
            QuantitativeRiskModel("bad", weights={"a": 0.5, "b": 0.3})

    def test_default_weights_sum_to_one(self):
        model = QuantitativeRiskModel("default_model")
        total = sum(model.weights.values())
        assert abs(total - 1.0) < 1e-6


class TestQuantitativeRiskModelScoring:
    def setup_method(self):
        self.model = QuantitativeRiskModel("credit_scorer")

    def _score(self, **overrides):
        defaults = dict(
            entity_id="E001",
            debt_to_equity=1.5,
            interest_coverage=3.0,
            current_ratio=1.5,
            sentiment_score=0.0,
            entity_risk_count=2,
            disclosure_tone="neutral",
            credit_rating="BBB",
        )
        defaults.update(overrides)
        return self.model.score(**defaults)

    def test_score_returns_required_keys(self):
        result = self._score()
        for key in ["entity_id", "composite_score", "risk_tier", "features", "model"]:
            assert key in result

    def test_composite_score_in_range(self):
        result = self._score()
        assert 0.0 <= result["composite_score"] <= 1.0

    def test_high_debt_high_risk(self):
        low_risk = self._score(debt_to_equity=0.1, interest_coverage=10.0, current_ratio=3.0,
                               sentiment_score=0.8, entity_risk_count=0, credit_rating="AAA")
        high_risk = self._score(debt_to_equity=4.0, interest_coverage=0.5, current_ratio=0.3,
                                sentiment_score=-0.8, entity_risk_count=5, credit_rating="B-")
        assert high_risk["composite_score"] > low_risk["composite_score"]

    def test_unknown_credit_rating_raises(self):
        with pytest.raises(ValueError, match="Unknown credit rating"):
            self._score(credit_rating="ZZZ")

    def test_risk_tier_assigned(self):
        result = self._score()
        assert result["risk_tier"] in {"low", "medium_low", "medium", "high", "critical"}

    def test_low_risk_tier_for_strong_entity(self):
        result = self._score(
            debt_to_equity=0.1, interest_coverage=15.0, current_ratio=3.0,
            sentiment_score=0.9, entity_risk_count=0, disclosure_tone="confident",
            credit_rating="AAA"
        )
        assert result["risk_tier"] in {"low", "medium_low"}

    def test_score_history_appended(self):
        self._score(entity_id="E001")
        self._score(entity_id="E002")
        assert len(self.model.get_score_history()) == 2

    def test_portfolio_summary_counts_tiers(self):
        self._score(entity_id="A")
        self._score(entity_id="B")
        summary = self.model.get_portfolio_summary()
        assert summary["total"] == 2
        assert "tiers" in summary


class TestQuantitativeRiskModelBacktest:
    def setup_method(self):
        self.model = QuantitativeRiskModel("backtest_model")

    def _score(self, eid, high_risk=False):
        if high_risk:
            return self.model.score(eid, 4.0, 0.5, 0.3, -0.8, 5, "cautious", "B-")
        else:
            return self.model.score(eid, 0.2, 12.0, 2.5, 0.9, 0, "confident", "AAA")

    def test_backtest_returns_metrics(self):
        s1 = self._score("E1", high_risk=True)
        s2 = self._score("E2", high_risk=False)
        actuals = {"E1": 1, "E2": 0}
        result = self.model.backtest([s1, s2], actuals)
        for key in ["accuracy", "precision", "recall", "f1"]:
            assert key in result

    def test_backtest_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            self.model.backtest([], {})

    def test_update_weights_valid(self):
        new_w = {k: v for k, v in self.model.weights.items()}
        self.model.update_weights(new_w)

    def test_update_weights_invalid_raises(self):
        with pytest.raises(ValueError, match="sum to 1.0"):
            self.model.update_weights({"a": 0.9, "b": 0.05})


# ============================================================
# MLExperimentFramework
# ============================================================

class TestMLExperimentFrameworkSetup:
    def setup_method(self):
        self.fw = MLExperimentFramework("nlp_risk_project")

    def test_register_experiment(self):
        result = self.fw.register_experiment("EXP001", "Baseline NLP", "nlp_classifier",
                                             {"lr": 0.01, "epochs": 10})
        assert result["experiment_id"] == "EXP001"
        assert result["status"] == "registered"

    def test_duplicate_experiment_raises(self):
        self.fw.register_experiment("EXP002", "Model A", "risk_scorer", {})
        with pytest.raises(ValueError, match="already registered"):
            self.fw.register_experiment("EXP002", "Model A dup", "risk_scorer", {})

    def test_invalid_model_type_raises(self):
        with pytest.raises(ValueError, match="Invalid model_type"):
            self.fw.register_experiment("EXP003", "Bad", "neural_net_v9", {})

    def test_empty_project_name_raises(self):
        with pytest.raises(ValueError, match="project_name"):
            MLExperimentFramework("")

    def test_parent_id_validation(self):
        with pytest.raises(ValueError, match="Parent experiment"):
            self.fw.register_experiment("EXP004", "Child", "baseline", {}, parent_id="NONEXISTENT")

    def test_register_with_valid_parent(self):
        self.fw.register_experiment("PARENT", "Parent model", "nlp_classifier", {})
        result = self.fw.register_experiment("CHILD", "Child model", "nlp_classifier", {},
                                              parent_id="PARENT")
        assert result["status"] == "registered"


class TestMLExperimentFrameworkLifecycle:
    def setup_method(self):
        self.fw = MLExperimentFramework("risk_project")
        self.fw.register_experiment("EXP001", "Test model", "risk_scorer", {})

    def test_start_experiment(self):
        self.fw.start_experiment("EXP001")
        summary = self.fw.get_experiment_summary("EXP001")
        assert summary["status"] == "running"

    def test_start_non_pending_raises(self):
        self.fw.start_experiment("EXP001")
        with pytest.raises(RuntimeError, match="not in 'pending'"):
            self.fw.start_experiment("EXP001")

    def test_log_metrics(self):
        self.fw.start_experiment("EXP001")
        self.fw.log_metrics("EXP001", {"f1": 0.85, "accuracy": 0.91})
        summary = self.fw.get_experiment_summary("EXP001")
        assert summary["metrics"]["f1"] == 0.85

    def test_log_metrics_wrong_status_raises(self):
        with pytest.raises(RuntimeError, match="status"):
            self.fw.log_metrics("EXP001", {"f1": 0.5})

    def test_non_numeric_metric_raises(self):
        self.fw.start_experiment("EXP001")
        with pytest.raises(TypeError, match="numeric"):
            self.fw.log_metrics("EXP001", {"status": "good"})

    def test_complete_experiment(self):
        self.fw.start_experiment("EXP001")
        self.fw.complete_experiment("EXP001")
        assert self.fw.get_experiment_summary("EXP001")["status"] == "completed"

    def test_fail_experiment(self):
        self.fw.start_experiment("EXP001")
        self.fw.fail_experiment("EXP001", "OOM error")
        assert self.fw.get_experiment_summary("EXP001")["status"] == "failed"

    def test_get_unknown_experiment_raises(self):
        with pytest.raises(KeyError):
            self.fw.get_experiment_summary("DOES_NOT_EXIST")


class TestMLExperimentFrameworkCIGates:
    def setup_method(self):
        self.fw = MLExperimentFramework("ci_project")
        self.fw.register_experiment("E1", "Model A", "nlp_classifier", {})
        self.fw.start_experiment("E1")
        self.fw.log_metrics("E1", {"f1": 0.88, "accuracy": 0.92})
        self.fw.complete_experiment("E1")

    def test_no_gates_always_passes(self):
        result = self.fw.evaluate_ci_gates("E1")
        assert result["passed"] is True

    def test_gate_passes_when_metric_above_threshold(self):
        self.fw.set_ci_gate("f1", 0.80)
        result = self.fw.evaluate_ci_gates("E1")
        assert result["passed"] is True
        assert result["gates"]["f1"]["passed"] is True

    def test_gate_fails_when_metric_below_threshold(self):
        self.fw.set_ci_gate("f1", 0.95)
        result = self.fw.evaluate_ci_gates("E1")
        assert result["passed"] is False
        assert result["gates"]["f1"]["passed"] is False

    def test_gate_fails_when_metric_missing(self):
        self.fw.set_ci_gate("precision", 0.80)
        result = self.fw.evaluate_ci_gates("E1")
        assert result["passed"] is False
        assert result["gates"]["precision"]["reason"] == "metric not logged"

    def test_gate_threshold_out_of_range_raises(self):
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            self.fw.set_ci_gate("f1", 1.5)

    def test_ci_gate_on_non_completed_raises(self):
        self.fw.register_experiment("E2", "Running model", "baseline", {})
        self.fw.start_experiment("E2")
        with pytest.raises(RuntimeError, match="completed"):
            self.fw.evaluate_ci_gates("E2")


class TestMLExperimentFrameworkPromotion:
    def setup_method(self):
        self.fw = MLExperimentFramework("prod_project")
        self.fw.set_ci_gate("f1", 0.80)
        self.fw.register_experiment("PROD1", "Prod candidate", "risk_scorer", {})
        self.fw.start_experiment("PROD1")
        self.fw.log_metrics("PROD1", {"f1": 0.87})
        self.fw.complete_experiment("PROD1")

    def test_promote_passing_experiment(self):
        result = self.fw.promote_to_production("PROD1")
        assert result["promoted"] is True
        assert "PROD1" in self.fw.get_promoted_experiments()

    def test_promote_failing_gates_raises(self):
        self.fw.set_ci_gate("f1", 0.95)
        with pytest.raises(RuntimeError, match="CI gates failing"):
            self.fw.promote_to_production("PROD1")

    def test_double_promotion_raises(self):
        self.fw.promote_to_production("PROD1")
        with pytest.raises(ValueError, match="already promoted"):
            self.fw.promote_to_production("PROD1")

    def test_promoted_flag_in_summary(self):
        self.fw.promote_to_production("PROD1")
        assert self.fw.get_experiment_summary("PROD1")["promoted"] is True


class TestMLExperimentFrameworkComparison:
    def setup_method(self):
        self.fw = MLExperimentFramework("compare_project")
        for eid, f1 in [("A", 0.91), ("B", 0.85), ("C", 0.78)]:
            self.fw.register_experiment(eid, f"Model {eid}", "nlp_classifier", {})
            self.fw.start_experiment(eid)
            self.fw.log_metrics(eid, {"f1": f1})
            self.fw.complete_experiment(eid)

    def test_comparison_sorted_best_first(self):
        results = self.fw.compare_experiments(["A", "B", "C"], "f1")
        scores = [r["f1"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_comparison_requires_two_experiments(self):
        with pytest.raises(ValueError, match="At least 2"):
            self.fw.compare_experiments(["A"], "f1")

    def test_comparison_includes_all_experiments(self):
        results = self.fw.compare_experiments(["A", "B", "C"], "f1")
        assert len(results) == 3
