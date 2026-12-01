# Research & Technical Standards Justification — ClearGuard AI

Every architectural layer in **ClearGuard AI** is grounded in peer-reviewed machine learning, information retrieval, AI security, and regulatory compliance research. This document maps each component of the stack to the specific studies and standards that motivated its design, along with the exact files where those principles are implemented.

---

## Quick Reference Matrix

| Stack Layer | ClearGuard AI Implementation | Backing Research & Standards |
| :--- | :--- | :--- |
| **Stage-1 Tabular ML** | LightGBM + 24h embargoed temporal split + PR-AUC/calibration gates ([`train.py`](../services/orchestrator/app/ml/train.py)) | Ke et al. (NeurIPS 2017); Grinsztajn et al. (NeurIPS 2022); Dal Pozzolo et al. (ESWA 2014; IEEE TNNLS 2018) |
| **Explainable AI (XAI)** | Exact native TreeSHAP (`pred_contrib=True`) in `1.20 ms` p95 ([`scorer.py`](../services/orchestrator/app/ml/scorer.py)) | Lundberg et al. (*Nature Machine Intelligence*, 2020) |
| **Compliance Hybrid RAG** | BM25 + 384-dim `pgvector` HNSW + Reciprocal Rank Fusion + Reranker ([`retriever.py`](../services/orchestrator/app/rag/retriever.py)) | Lewis et al. (NeurIPS 2020); Robertson & Zaragoza (2009); Malkov & Yashunin (IEEE TPAMI 2020); Cormack et al. (SIGIR 2009) |
| **RAG & Agent Evaluation** | Context recall, precision, citation faithfulness, OOD refusal, 56-case red-team CI ([`eval_rag.py`](../services/orchestrator/app/rag/eval_rag.py), [`run_ci_evals.py`](../evals/run_ci_evals.py)) | Es et al. — RAGAS (EACL 2024); NIST AI 600-1 (2024) |
| **Adaptive LLM Routing** | Stage-1 Auto-Clear → Local Ollama SLM → Frontier Escalation + `CostTracker` ([`router.py`](../services/orchestrator/app/llm/router.py)) | Chen, Zaharia & Zou — FrugalGPT (2023); Ong et al. — RouteLLM (2024) |
| **Stateful Tool-Use Agents** | Bounded 6-node LangGraph `StateGraph` + durable `interrupt()` HITL ([`graph.py`](../services/orchestrator/app/agents/graph.py)) | Yao et al. — ReAct (ICLR 2023); OWASP LLM06:2025 |
| **MCP v2 Ledger Boundary** | Streamable HTTP JSON-RPC server + PostgreSQL RO vs. Stager RBAC ([`server.py`](../services/mcp_ledger/mcp_ledger/server.py), [`001_extensions_and_roles.sh`](../db/init/001_extensions_and_roles.sh)) | Model Context Protocol Specification (Streamable HTTP); OWASP LLM06:2025; FinCEN `31 CFR § 1020.320` |
| **Prompt-Injection Defense** | NFKC + invisible/bidi stripping + Cyrillic/Greek homoglyph folding + `<untrusted_memo>` taint propagation ([`features.py`](../services/orchestrator/app/ml/features.py), [`audit.py`](../services/mcp_ledger/mcp_ledger/audit.py)) | Greshake et al. (ACM AISec 2023); Boucher et al. (IEEE S&P 2022); OWASP LLM01:2025 |
| **Mission-Control UI & Tracing** | WCAG 2.2 React 19 Workbench + OpenTelemetry spans → Arize Phoenix ([`App.tsx`](../frontend/src/App.tsx), [`tracing.py`](../services/orchestrator/app/telemetry/tracing.py)) | W3C WCAG 2.2 Recommendation (2023); CNCF OpenTelemetry Specification |

---

## 1. Stage-1 Fraud Scoring: LightGBM, Temporal Evaluation & Exact TreeSHAP

### Why Gradient-Boosted Trees (LightGBM) Over Deep Learning or Direct LLM Scoring
1. **Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* Advances in Neural Information Processing Systems (NeurIPS 2017).
   - **Relevance:** Introduces Gradient-based One-Side Sampling (GOSS) and Exclusive Feature Bundling (EFB), enabling sub-2 ms inference latency on structured clearing transactions while supporting safe plain-text model serialization (`model.txt`) without unsafe `pickle` deserialization.
2. **Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022).** *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022 Datasets and Benchmarks Track ([arXiv:2207.08815](https://arxiv.org/abs/2207.08815)).
   - **Relevance:** Benchmarked 45 tabular datasets and demonstrated that tree-based ensembles consistently outperform neural architectures on heterogeneous tabular data because of axis-aligned splits, robustness to uninformative columns, and ability to model irregular step functions (e.g., the BSA \$10,000 structuring threshold band).
3. **Dal Pozzolo, A., Caelen, O., Le Borgne, Y.-A., Waterschoot, S., & Bontempi, G. (2014).** *Learned lessons in credit card fraud detection from a practitioner perspective.* Expert Systems with Applications, 41(10), 4915–4928.
4. **Dal Pozzolo, A., Boracchi, G., Caelen, O., Alippi, C., & Bontempi, G. (2018).** *Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy.* IEEE Transactions on Neural Networks and Learning Systems (TNNLS), 29(8), 3784–3797.
   - **Relevance:** Establishes three operational realities of real-world payment fraud systems: extreme class imbalance (requiring **PR-AUC** and **FPR at threshold** rather than accuracy), non-stationarity/concept drift, and verification latency. Directly motivates ClearGuard AI's causal point-in-time ledger replay, 24-hour embargoed temporal holdout, probability calibration (ECE = `0.0026`), and `0.00%` hard-negative FPR gate.

### Why Exact Native TreeSHAP (`pred_contrib=True`)
5. **Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020).** *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence, 2(1), 56–67 ([arXiv:1905.04610](https://arxiv.org/abs/1905.04610)).
   - **Relevance:** Proves polynomial-time exact Shapley value attribution for decision tree ensembles, overcoming the inconsistency bias of Gini/gain importance. ClearGuard AI computes exact TreeSHAP per transaction in `1.20 ms` p95 and feeds those structured attributions directly into both the React workbench and the downstream SAR drafting agent.

---

## 2. Compliance Hybrid RAG: BM25, `pgvector` HNSW, RRF & Automated Evaluation

6. **Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020).** *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020 ([arXiv:2005.11401](https://arxiv.org/abs/2005.11401)).
   - **Relevance:** Grounds parametric language models in updatable non-parametric regulatory knowledge bases (Compliance SOPs) so policy changes require re-indexing rather than model retraining.
7. **Robertson, S., & Zaragoza, H. (2009).** *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval, 3(4), 333–389.
   - **Relevance:** Dense embeddings alone frequently miss exact statutory identifiers (e.g., `BSA-AML-31CFR§1020`, `CTR`, `OFAC`). Combining lexical BM25 (`tsvector` GIN in PostgreSQL) with dense vectors delivered a `+6.25%` recall lift over dense-only retrieval (`93.75%` → `100.00%`) in ClearGuard AI's 20-case golden benchmark.
8. **Malkov, Y. A., & Yashunin, D. A. (2020).** *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.* IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 42(4), 824–836 ([arXiv:1603.09320](https://arxiv.org/abs/1603.09320)).
   - **Relevance:** Underpins PostgreSQL `pgvector`'s HNSW index (`m=16`, `ef_construction=64`), unifying relational ACID ledger storage and logarithmic-time vector similarity search in a single database engine.
9. **Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009).** *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* Proceedings of the 32nd International ACM SIGIR Conference (SIGIR 2009), 758–759.
   - **Relevance:** Combines incompatible BM25 lexical scores and cosine vector similarity rankings cleanly via $\text{RRF}(d) = \sum \frac{1}{k + r_m(d)}$ ($k=60$) without brittle score-distribution calibration.
10. **Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024).** *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* EACL 2024 System Demonstrations ([arXiv:2309.15217](https://arxiv.org/abs/2309.15217)).
    - **Relevance:** Defines the core RAG evaluation triad—**context recall**, **context precision**, and **faithfulness**—adopted directly in ClearGuard AI's automated `rag_baseline_v1` CI regression gates (`1.000` across all three metrics).

---

## 3. Adaptive Small-to-Frontier LLM Routing & Cost Optimization

11. **Chen, L., Zaharia, M., & Zou, J. (2023).** *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance.* Stanford University ([arXiv:2305.05176](https://arxiv.org/abs/2305.05176)).
    - **Relevance:** Demonstrates that cascading queries from lightweight/low-cost scorers and models to frontier LLMs only when uncertainty or risk demands it can match frontier accuracy while cutting inference spend by up to 98%.
12. **Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E., Kadous, M. W., & Stoica, I. (2024).** *RouteLLM: Learning to Route LLMs with Preference Data.* UC Berkeley / LMSYS ([arXiv:2406.18665](https://arxiv.org/abs/2406.18665)).
    - **Relevance:** Validates dynamic routing between strong (frontier cloud) and weak/local (SLM) models. ClearGuard AI applies a risk-calibrated 3-tier cascade (`Stage-1 Auto-Clear` → `Local Ollama qwen2.5:7b-instruct` → `Frontier Cloud Escalation`) with immutable per-case `CostTracker` caps.

---

## 4. Stateful Agentic Orchestration, MCP v2 & Financial Governance

13. **Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023).** *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023 ([arXiv:2210.03629](https://arxiv.org/abs/2210.03629)).
    - **Relevance:** Shows that grounding LLM reasoning in structured external tool observations significantly reduces hallucinations. ClearGuard AI constrains this paradigm inside a deterministic, bounded **LangGraph `StateGraph`** (`recursion_limit=10`) so tool execution cannot loop infinitely.
14. **Model Context Protocol (MCP) Specification — Streamable HTTP Transport.** Anthropic / Open Standard ([modelcontextprotocol.io](https://modelcontextprotocol.io/)).
    - **Relevance:** Standardizes typed JSON-RPC tool discovery and invocation over HTTP, enabling strict microservice and credential isolation between the AI orchestrator and the core PostgreSQL clearing ledger.
15. **U.S. Financial Crimes Enforcement Network (FinCEN) — Bank Secrecy Act, `31 CFR § 1020.320`.** *Reports by banks of suspicious transactions.*
    - **Relevance:** Mandates Suspicious Activity Report (SAR) filing for suspicious transactions or structuring patterns aggregating \$5,000 or more, with strict human compliance accountability—directly justifying ClearGuard AI's `stage_sar_filing` + mandatory HITL `interrupt()` sign-off before any filing or account freeze executes.

---

## 5. Adversarial Prompt-Injection Defense & AI Risk Management

16. **Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023).** *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection.* Proceedings of the 16th ACM Workshop on Artificial Intelligence and Security (AISec 2023) ([arXiv:2302.12173](https://arxiv.org/abs/2302.12173)).
    - **Relevance:** Demonstrates that untrusted data retrieved from external databases or tool outputs (such as payment memos or historical counterparty descriptions) can hijack tool-calling agents. Directly motivates ClearGuard AI's `<untrusted_memo>` structural quarantine, MCP-to-graph `taint_isolated` propagation, immediate raw-memo scrubbing from checkpoints, and deterministic post-LLM verdict/narrative override.
17. **Boucher, N., Shumailov, I., Anderson, R., & Papernot, N. (2022).** *Bad Characters: Imperceptible NLP Attacks.* Proceedings of the 2022 IEEE Symposium on Security and Privacy (IEEE S&P 2022) ([arXiv:2106.09898](https://arxiv.org/abs/2106.09898)).
    - **Relevance:** Proves that invisible zero-width characters, soft hyphens, Unicode bidirectional overrides (Trojan Source), and Cyrillic/Greek homoglyphs bypass naive regex filters while remaining visually deceptive to humans. Directly motivates ClearGuard AI's NFKC normalization, invisible/control stripping, Cyrillic/Greek confusable folding in [`features.py`](../services/orchestrator/app/ml/features.py) and [`audit.py`](../services/mcp_ledger/mcp_ledger/audit.py), and bidi display sanitization in [`security.ts`](../frontend/src/utils/security.ts).
18. **OWASP Foundation (2025).** *OWASP Top 10 for Large Language Model Applications (2025 Edition)* ([genai.owasp.org](https://genai.owasp.org/)).
    - **LLM01:2025 (Prompt Injection):** Mitigated via multi-layer sanitization, taint isolation, and our 12-vector adversarial red-team CI suite (`100%` block/isolation rate).
    - **LLM06:2025 (Excessive Agency):** Mitigated via least-privilege PostgreSQL roles (`clearguard_mcp_ro` with `default_transaction_read_only=on` vs. `clearguard_mcp_stager`), cross-entity `transaction_id -> account_id` ownership verification, and zero autonomous ledger mutations before human approval.
19. **National Institute of Standards and Technology (NIST) (2024).** *Artificial Intelligence Risk Management Framework: Generative AI Profile (NIST AI 600-1)* ([nist.gov](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)).
    - **Relevance:** Establishes operational risk controls for GenAI provenance, hallucination measurement, red-teaming, and human-in-the-loop governance—mirrored in ClearGuard AI's append-only audit logs, citation verification, and release-blocking GitHub Actions CI gates.

---

## 6. Accessibility & Production Observability Standards

20. **World Wide Web Consortium (W3C) (2023).** *Web Content Accessibility Guidelines (WCAG) 2.2 — W3C Recommendation (October 2023)* ([w3.org/TR/WCAG22](https://www.w3.org/TR/WCAG22/)).
    - **Relevance:** Guides the React 19 Mission-Control Workbench implementation: roving `tabIndex` keyboard navigation on `role="tablist"`, WCAG 2.4.7 / 2.4.13 visible focus indicators, WCAG 2.5.3 Label-in-Name compliance, field-scoped `aria-describedby` form errors, `prefers-reduced-motion` support, and `sr-only` tabular fallbacks for Recharts and React Flow visualizations.
21. **Cloud Native Computing Foundation (CNCF).** *OpenTelemetry Specification* ([opentelemetry.io](https://opentelemetry.io/)) & **Arize Phoenix / OpenInference Semantic Conventions**.
    - **Relevance:** Provides vendor-neutral distributed tracing (`OTLP/gRPC` on port `4317`) across Stage-1 ML, MCP tool calls, Hybrid RAG, LLM routing, and HITL checkpoint transitions.
