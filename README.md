# randstad-nlp-llm-financial-risk-poc

Production-grade NLP & LLM Financial Risk Analytics system — built as a POC for the Randstad Technologies Data Scientist NLP & LLM Specialist role (global credit ratings & financial information firm).

## What This Demonstrates

Five fully-tested modules covering every JD skill:

| Module | Technique | JD Skill |
|---|---|---|
| `FinancialNLPExtractor` | NER, sentiment analysis, topic modelling, disclosure tone | NLP expertise, insight extraction from structured/unstructured data |
| `LangChainRiskPipeline` | Step registration, prompt templates, dependency validation, pipeline runs | LangChain, ML pipeline development |
| `LlamaIndexRetriever` | Hybrid BM25+dense retrieval, RBAC, re-ranking, query planning | LlamaIndex, financial document analytics |
| `QuantitativeRiskModel` | NLP-augmented credit scoring, feature weighting, backtesting | Risk modeling, quantitative model design |
| `MLExperimentFramework` | Versioned experiment tracking, CI/CD gates, deployment promotion | ML experimentation, deployment, CI/CD |

## Structure

```
src/
  nlp_financial_risk.py      ← All 5 modules
tests/
  test_nlp_financial_risk.py ← 107 tests (pytest)
  conftest.py
requirements.txt
```

## Run Tests

```bash
pip install pytest
pytest tests/ -v
```

All 107 tests pass. Pure Python stdlib — no ML libraries required to run tests.

## Key Techniques

- **Financial NLP**: Named entity recognition (companies, currencies, risk ratings, dates), lexicon-based sentiment scoring, topic modelling via keyword frequency, disclosure tone classification (cautious/confident/neutral) from hedge-word density.
- **LangChain-style Pipeline**: Step registry with typed step categories (nlp, risk_score, llm_prompt, filter, aggregate). Prompt template management with variable placeholder validation. Dependency graph validation — required_inputs must reference previously declared steps. Full run logging with run IDs.
- **LlamaIndex-style Retrieval**: Document ingestion with word-boundary chunking. Hybrid BM25 + character n-gram dense scoring with configurable alpha weighting. Role-based access control (user_groups vs document access_groups). Metadata filtering. Re-ranking via early-text term density boost. Compound query planning decomposition.
- **Quantitative Risk Model**: Seven-feature weighted composite scoring (financial ratios + NLP features + credit rating). Normalisation of debt-to-equity, interest coverage, current ratio to [0,1] risk scale. Backtesting with TP/FP/TN/FN confusion matrix, accuracy/precision/recall/F1. Portfolio risk tier distribution summary.
- **ML Experiment Framework**: Versioned experiment registration with model types, hyperparameters, and parent-child lineage. Full lifecycle management (pending → running → completed/failed). Metric logging with type enforcement. CI/CD quality gates with configurable per-metric thresholds. Production promotion gated by all CI gates passing. Multi-experiment comparison sorted by metric.
