# ResearchHub agentic research assistant

## Objective

The research assistant will provide grounded scientific
discovery and question answering using ResearchHub's
existing publication catalog, personalization system
and explainability service.

## Research tool layer

The first implementation provides six validated,
read-only tools:

1. search_catalog
2. get_publication
3. get_research_profile
4. recommend_publications
5. explain_recommendation
6. get_full_text

Tool arguments are validated using Pydantic.
Unexpected arguments and unregistered tool names
are rejected.

## Information retrieval

Catalog search uses the existing trained TF-IDF
vectorizer and publication matrix. Results are ranked
by lexical content similarity with deterministic
publication-ID tie breaking.

The search layer does not retrain the recommendation
models or access the held-out evaluation interactions.

## Personalization

The recommendation tool reuses the existing hybrid
recommendation and explainability services.

The authenticated account identity is bound to the
tool context by the application. A language model
cannot supply a different researcher ID.

Active saved, selected and read publications are
excluded from new recommendations.

## Evidence grounding

Publication references use stable ResearchHub IDs,
represented as P followed by the publication ID.

Abstract evidence and licensed article-text evidence
are explicitly distinguished.

Recommendation explanations come from actual model
contributions and existing rule-based evidence.

A publication that is not currently recommended
does not receive an invented explanation.

## Full-text access

Full-text retrieval delegates to the existing
license-aware publication access service.

Article text is returned in bounded character ranges
to constrain the amount of evidence sent to the agent.

The original source and license are included.

## Safety and limitations

Tools are read-only. No arbitrary SQL execution,
shell execution, account modification or unrestricted
network browsing is provided.

Scientific source content must be treated as
untrusted data by the future agent orchestration layer.

External provider coverage is not guaranteed.

TF-IDF search is lexical rather than semantic.
Abstracts may not provide sufficient information
for detailed methodology or findings comparisons.

The current milestone implements research tools only.
Language-model orchestration, conversation management,
the authenticated assistant endpoint and frontend
integration remain subsequent milestones.

## Local language model integration

ResearchHub uses Ollama with Qwen3-4B as its initial
language model for natural-language interaction and
native function calling.

The selected model is independent of the four trained
recommendation components.

The language-model adapter communicates with the local
Ollama server using its native HTTP chat API.

The initial inference configuration uses:

- Model: qwen3:4b
- Context window: 8192 tokens
- Maximum generated tokens: 768
- Temperature: 0.1
- Thinking output disabled
- Non-streaming responses
- Two-minute model keep-alive

The provider handles malformed responses, connection
failures, timeouts and truncated generation.

Tool calls are normalized into a consistent representation
and must pass the existing Pydantic argument validation
before execution.

Unit tests use simulated HTTP responses.

A separate smoke test performs actual local generation
and verifies native selection of a registered research tool.

The smoke test does not execute the requested research
tool or establish scientific answer accuracy.

The agent orchestration layer is responsible for
controlling tool execution, evidence budgets, citation
validation and final answer generation.

Model inference runs locally using the selected downloaded
model. No paid language-model API is required.

The local model's scientific reliability, tool-selection
accuracy and performance must be evaluated separately.


## Agentic orchestration

The research workflow uses LangGraph StateGraph with
four nodes: plan, execute, synthesize and validate.

Native Ollama tool calls are executed through the
existing validated research tool dispatcher.

Conditional graph edges permit additional retrieval
when the model requests more evidence.

The workflow is limited to:

- Two tool execution rounds
- Four attempted tool calls
- Three language-model calls
- 9,000 characters of successful tool evidence
- 1,500 characters per question

Duplicate tool requests are rejected.

Character limits provide approximate context controls,
not exact tokenizer-based guarantees.

Publication references are collected from the compact
evidence supplied to the language model.

Unknown citation identifiers or missing required citations
cause a deterministic evidence-only fallback.

Empty catalog results cannot alone support an answer.

Citation identity validation does not establish scientific
claim accuracy or claim-level entailment.

External graph tracing and persistent graph checkpointing
are disabled.

The live smoke test restricts execution to public catalog
tools and does not access an existing account.

The authenticated API, conversational context, frontend
integration and broader evaluation remain subsequent
milestones.


## Evidence grounding and response modes

The assistant supports two response modes.

Research synthesis mode uses the bounded agentic
workflow to generate scientific answers.

Quick evidence mode stops after its first tool
execution round, avoiding a second language-model
call. It returns retrieved publication records
and evidence excerpts rather than generated summaries.

The source ledger preserves abstract excerpts,
licensed article excerpts and recommendation evidence.

Citation validation rejects unknown and malformed
publication references.

Title-only and access-status-only records cannot
support generated scientific findings.

A conservative list-level check requires references
for publication list items.

When generated answers fail validation, the assistant
returns the actual retrieved evidence.

Language-model failures preserve evidence that has
already been retrieved.

The maximum generation budget is 512 tokens, which
reduces worst-case generation length but may also
truncate complex answers. Incomplete generation
uses the evidence-preserving fallback.

Performance reporting distinguishes language-model
time, tool execution time and total request latency.

These checks do not establish claim-level factual
accuracy. Scientific answer quality must be evaluated
separately.

The live response-mode comparison is a single paired
smoke test rather than a statistically reliable
performance benchmark. Warm-up effects may influence
the comparison.


## General-purpose conversational intelligence

ResearchHub AI supports an automatic response mode.

General questions can be answered directly using
the local language model's knowledge without calling
scientific retrieval tools.

When research evidence is requested, native tool calling
provides access to the existing bounded research workflow.

A supplementary heuristic detects some explicit research
requests and prevents unsupported answers when retrieval
was expected. This is not a comprehensive intent classifier.

General answers cannot present fabricated internal
publication references.

Research synthesis and quick evidence modes remain available.

The workflow accepts bounded previous conversation turns.
Only user and assistant text roles are accepted.
The latest two complete turns are retained, with
a maximum of 900 characters per message.

History provides conversational context rather than
verified scientific evidence.

Persistent authenticated conversation storage has not
yet been implemented.

The generation budget is increased to 1024 tokens.
Model failures now expose bounded diagnostic messages.

The language model has no unrestricted web browsing.
General model knowledge may be incomplete or incorrect.

Live tests cover normal conversation, follow-up context,
automatic research retrieval and quick evidence retrieval.
These smoke tests do not prove general factual accuracy,
intent-classification accuracy or scientific entailment.


## Explicit catalog routing

Simple, recognized English publication-search requests
can bypass language-model planning.

The application extracts the topic and result count
using a conservative deterministic routing rule.

The existing validated search tool executes normally.

Quick evidence mode requires zero language-model calls
for these recognized requests.

Automatic research synthesis requires one language-model
call after retrieval.

Other requests continue through the existing model-driven
LangGraph workflow.

General conversation remains available without retrieval.

Routing decisions are exposed in the response metadata.

If synthesis fails, retrieved publication evidence
is preserved by the existing fallback.

This routing rule is not a comprehensive natural-language
intent classifier. Multilingual and complex requests
continue to depend on model-driven interpretation.

The local model's speed and factual reliability remain
subject to evaluation.


## Instruction-model correction

The original qwen3:4b download resolved to the
Qwen3-4B-Thinking variant with digest prefix
359d7dd4bcda.

Live experiments demonstrated excessive generation
length and token-budget exhaustion.

The default language model was changed to the
explicit qwen3:4b-instruct-2507-q4_K_M tag.

The instruction model does not require a thinking
mode switch.

The existing LangGraph workflow, research tools,
recommendation models, citation validation and
evidence-preserving fallback remain unchanged.

The application retains its 8192-token context
configuration and 1024-token generation budget.

Performance and response quality must be measured
again with the replacement model.


## Authenticated conversational API

POST /api/assistant/chat accepts:

- question: 1 to 1500 characters
- response_mode: auto, synthesis, or evidence
- conversation_id: optional UUID for follow-up requests

Automatic mode is the default.

The response includes the conversation identifier,
answer, answer kind, retrieved sources, tool activity,
limitations and performance metrics.

DELETE /api/assistant/conversations/{conversation_id}
removes an existing conversation owned by the
authenticated researcher.

All assistant requests require a valid application
session. Conversation identities and research-tool
execution are scoped to the authenticated user.

Client-supplied user identities, system instructions
and conversation-history fields are rejected.

Recent conversation context is stored in process memory
for this local demonstration. The two most recent
successful turns are retained, with bounded message sizes.

Conversations expire after two hours of inactivity
and expired entries are removed during assistant requests.

Storage is bounded to 64 conversations overall and
eight per account. The oldest entries are evicted
when the corresponding limit is reached.

Conversation history does not survive a backend restart.

One assistant request can run at a time per backend
process. Concurrent requests receive HTTP 503.

Research tools use short-lived database sessions.
Personalized tools require completed or skipped onboarding.

Raw collaborative recommendation reason text is withheld
from assistant responses to avoid exposing small
co-selection counts. Actual model contributions remain
available. Detailed explanations remain accessible through
the existing recommendation interface.

Article source and license attribution are preserved in
the evidence ledger for frontend display.

The API is designed for a single-process local demo,
not a production multi-worker deployment.

Automated API tests use simulated inference, while
the live smoke test uses actual Ollama inference and
the publication database through authenticated endpoints.

No additional database migration or model training is
required for this integration.


## Assistant frontend

The authenticated workspace includes an expandable
ResearchHub AI chat interface.

The interface connects to the actual authenticated
assistant API using the existing application session.

Automatic response mode is selected by default.
Research synthesis and quick evidence modes are optional.

The frontend supports conversation reset, temporary
conversation context, response copying, Markdown,
formatted code and tables.

Internal publication references open publication
details retrieved from the authenticated catalog API.

Research activity displays actual completed tool events.
No model reasoning trace or simulated progress events
are presented as real research activity.

Retrieved evidence and general model knowledge are
visually distinguished.

Licensed article source and license links are displayed
when available in the retrieved evidence.

Raw HTML and model-generated images are not rendered.
Arbitrary model-generated links are not executable.

The assistant uses a native accessible modal dialog.
Conversation state is cleared when its authenticated
workspace unmounts. Backend memory remains temporary.

This interface does not implement token streaming or
persistent chat storage.
