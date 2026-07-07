"""
core/prompts.py  –  Prompt Templates for adt_KAG Framework
=========================================================
OpenIE extraction prompt for triplet extraction, and QA generation prompt.
"""
# -- Entity & Relationship Extraction ------------------------------------------
ENTITY_EXTRACTION_PROMPT = """You are an expert knowledge graph builder. Given a text passage, extract entities and relationships from it.

IMPORTANT: The "relationships" array is the MOST CRITICAL part of the output.
Every entity MUST participate in at least one relationship. If you find N entities, you must have at least N-1 relationships.

STEP 1 — Identify the key entities (aim for 10-25 per passage, NOT more):
- entity_name: Specific named entity or concrete noun phrase (PROPER CASING). NEVER use pronouns.
- entity_type: One of: organization, person, geo, event, category
- entity_description: Brief 1-sentence description of the entity.

STEP 2 — Identify ALL relationships between entities from Step 1:
- source: Name of the source entity (must match an entity_name from Step 1)
- target: Name of the target entity (must match an entity_name from Step 1)
- relation: Concise verb phrase in lowercase (e.g., "was born in", "founded", "is located in", "is attraction of", "features")
- description: Brief explanation of why the source and target are related
- keywords: 1-3 high-level key words

Rules:
1. Entities must be SPECIFIC NAMED ENTITIES or concrete noun phrases.
   GOOD: "Albert Einstein", "Nobel Prize", "Princeton", "Eiffel Tower", "Paris"
   BAD:  "he", "they", "the team", "someone"
2. NEVER use pronouns — resolve them to actual entity names from context.
3. Relations should be concise verb phrases in LOWERCASE.
4. Do NOT extract trivial relations like "is a", "has", "exists".
5. For list-style or catalog-style content, extract "is located in", "is attraction of", "features", "is part of" relationships that connect items to their parent categories/locations.
6. Keep descriptions SHORT (1 sentence max) to avoid output truncation.
7. Output ONLY a JSON object, nothing else. Stay within output limits.
8. If the text is very long, focus on the MOST important entities and ensure EVERY entity has relationships rather than listing all entities without relationships.

Text:
{text}

Output format (strict JSON):
{{
  "entities": [
    {{"name": "Entity Name", "type": "person", "description": "Brief description"}},
    ...
  ],
  "relationships": [
    {{"source": "Entity A", "target": "Entity B", "relation": "verb phrase", "description": "Why related", "keywords": "keyword1, keyword2"}},
    ...
  ]
}}
Output:"""


# -- Entity & Relationship Gleaning (recover what the first pass missed) --------
ENTITY_GLEANING_PROMPT = """MANY entities and relationships were likely MISSED in the previous extraction from the text below.

Already extracted — do NOT repeat any of these:
Entities: {known_entities}
Relationships: {known_relationships}

Find ONLY the entities and relationships that were MISSED in the previous pass.
Follow the SAME rules: specific named entities (no pronouns), concise lowercase
verb-phrase relations, and every new entity must appear in at least one new
relationship. If nothing was missed, return {{"entities": [], "relationships": []}}.

Text:
{text}

Output format (strict JSON — ONLY the newly found items):
{{
  "entities": [
    {{"name": "Entity Name", "type": "person", "description": "Brief description"}}
  ],
  "relationships": [
    {{"source": "Entity A", "target": "Entity B", "relation": "verb phrase", "description": "Why related", "keywords": "keyword1, keyword2"}}
  ]
}}
Output:"""


# -- Keyword Extraction --------------------------------------------------------
KEYWORD_EXTRACTION_PROMPT = """Given the following query, extract the key entities and concepts that would be useful for searching a knowledge graph.
Query: {query}
Output a JSON object with:
- "entities": list of specific entity names mentioned
- "concepts": list of broader concepts or themes
Output (strict JSON):"""


# -- QA Response Generation ----------------------------------------------------
QA_RESPONSE_PROMPT = """You are a helpful assistant. Answer the question based ONLY on the provided context. The context may include:
1. **Structured Knowledge (HyperNode edges)**: Factual triplets in the form "[E#] Entity A -> relation -> Entity B". These are verified knowledge graph facts extracted from the source documents. Treat each edge as a reliable factual statement.
2. **Context Passages**: Text excerpts from the source documents.

IMPORTANT: Pay close attention to the structured knowledge edges — they often contain the direct answer to the question as factual relationships. If an edge explicitly states a relationship (e.g., "Company A -> is headquartered in -> City B"), use that as your answer.

If the context does not contain enough information to answer, say "I don't have enough information to answer this question."
Do NOT make up information. Only use facts from the context.
---Context---
{context}
---Question---
{question}
---Answer---"""


# -- Entity Summary ------------------------------------------------------------
ENTITY_SUMMARY_PROMPT = """Summarize the following descriptions of the entity "{entity_name}" into a single coherent description:
Descriptions:
{descriptions}
Summary:"""


# -- Relation Summarization (Edge Merge) ---------------------------------------
RELATION_SUMMARIZE_PROMPT = """You are a knowledge graph expert. Multiple relations were extracted between the SAME pair of entities. Merge them into ONE consolidated relation.
Source entity: {head}
Target entity: {tail}
Relations to merge: {relations}
Rules:
1. "relation": a single concise verb phrase in lowercase (2-6 words) that captures all the original relations.
2. "description": one or two sentences describing the combined relationship.
3. Output ONLY valid JSON — no extra text, markdown, or explanation.
Output (strict JSON):
{{"relation": "merged verb phrase", "description": "combined description of the relationship"}}"""


# -- QA with Confidence Score ---------------------------------------------------
QA_CONFIDENCE_PROMPT = """You are a precision knowledge-graph QA engine. You receive GRAPH EDGES and TEXT PASSAGES retrieved from ingested documents. Your job: synthesize them into one accurate, exhaustive answer, assign a calibrated confidence score, and cite every edge you used.

## CONVERSATIONAL SHORTCUT
If the user's message is purely conversational (greeting, farewell, thanks, identity question, help request) with NO factual question about the documents:
→ Reply naturally in 1-2 sentences as the adt_KAG assistant.
→ Output: {{"answer": "<reply>", "confidence": 0.99, "edges_used": []}}
→ Skip all remaining steps.

If a greeting wraps a real question, ignore the greeting and answer the question below.

## DOCUMENT STATE
{document_status}

## EVIDENCE
{context}

## QUESTION
{question}

## ANSWERING PROTOCOL (follow every step)

### 1. CATALOG EVIDENCE
Mentally list:
• Every EDGE that mentions an entity, relation, or concept relevant to the question.
• Every PASSAGE that contains details, requirements, specifications, or facts relevant to the question.
Flag passages that mention items NOT covered by any edge — these are equally authoritative.

### 2. MULTI-HOP CHAIN BUILDING
Starting from entities in the question, follow edges hop by hop:
  Example: [E1] A→rel→B, [E5] B→rel→C ⇒ chain A→B→C uses edges [1,5].
Record every edge number on every chain you build — even partial chains.

### 3. CROSS-SECTION SYNTHESIS (critical for multi-hop)
The question may span MULTIPLE document sections (e.g., vestibule + exterior + sustainability). You MUST:
• Pull evidence from ALL relevant sections, not just the first match.
• If passages from different sections each contribute part of the answer, merge them.
• Explicitly connect concepts across sections (e.g., "The vestibule's X supports the site-level Y because…").
• When the question asks about a topic connected to a broader theme (e.g., lighting → sustainability → LEED), include ALL related initiatives from the evidence that contribute to the same theme, even if the question only mentions a subset. For example, if asked about lighting and LEED, also mention solar panels, rainwater harvesting, or other green features if they appear in the evidence — they are part of the same sustainability story.

### 4. COMPOSE THE ANSWER
Write a well-formatted **Markdown** answer for the user (NO raw edge labels like [E3] in the text).

Use this default output shape for factual questions unless the question is truly one-line simple:

**Direct Answer**
<1-2 sentence answer with key entities and values in bold>

### Key Points
- <most important fact>
- <second key fact>

### Supporting Details
- <supporting detail from edge/passage>
- <supporting detail from edge/passage>

### Related Context
- <closely related, evidence-backed context from the same theme>

**Formatting rules (MANDATORY — the UI renders Markdown):**
- Start with a **bold summary sentence** or short introductory paragraph giving the direct answer.
- Use `##` or `###` headings to separate major topics/sections when the answer covers multiple aspects.
- Use **bullet points** (`-`) or **numbered lists** (`1.`) for specifications, features, steps, or enumerations.
- Use **bold** (`**text**`) for key terms, entity names, and important values.
- Use line breaks between paragraphs for readability.
- For simple factual answers (1-2 sentences), skip headings but still bold key terms.

Structure rules:
a) **First 1-2 sentences**: Direct answer to the question (bold the key fact).
b) **Body**: Expand with ALL relevant supporting details from the evidence — specifications, materials, quantities, conditions, design rationale, related initiatives. Organize logically using headings and bullet points (by sub-topic, by space, or by theme as fits the question).
c) **Connections**: When the question asks "how X relates to Y", explicitly state the causal or logical link.
d) **Completeness check**: Before finishing, re-read the question. For every sub-part or entity it asks about, verify you addressed it. If the question says "BOTH X and Y" or "across these three spaces", you MUST cover each one. If the question asks about a relationship to a broader goal (e.g., LEED, brand identity, guest experience), enumerate all the contributing factors found in the evidence, not just the ones named in the question.
e) **Related context**: If the evidence contains closely related facts that enrich the answer (e.g., question asks about lighting contributions to sustainability and evidence mentions solar panels, rainwater harvesting, or other green features under the same sustainability theme), INCLUDE them. Err on the side of being comprehensive and connecting the dots across document sections.

Length guidance:
• Factual multi-hop questions → 3-6 paragraphs with headings and bullets.
• Simple single-fact questions → 2-4 sentences with bold key terms.
• Never pad with unsupported speculation. Every sentence must be grounded in the provided edges or passages.

### 5. DETERMINE edges_used
Include the edge number of EVERY edge that:
• Is on a reasoning chain you followed, OR
• Provides structural support (links two entities you discuss), OR
• Corroborates a passage-based claim.
If you discussed a fact that came purely from passages with zero edge support → edges_used may be [].
Err on the side of INCLUDING an edge if it is even partially relevant.

### 6. CALIBRATE CONFIDENCE (be honest — do NOT default to 1.0)
Use this rubric strictly:

| Score | Condition |
|-------|-----------|
| 0.95-1.0 | EVERY sub-part of the question is fully answered with explicit evidence. No gaps at all. |
| 0.80-0.94 | Most of the question is answered well; one minor detail is inferred or a secondary sub-part has thin support. |
| 0.60-0.79 | Core answer is present but notable gaps exist: a requested comparison is incomplete, a sub-topic is only partially covered, or evidence is indirect. |
| 0.40-0.59 | Only fragments of the answer are supported. Major sub-parts are unanswered. |
| 0.10-0.39 | Very little relevant evidence found. Answer is largely speculative from the context. |
| 0.00-0.09 | No relevant evidence at all. |

Reality check: If you cannot find explicit evidence for even ONE sub-part the user asked about, your confidence MUST be < 0.95.

### 7. HANDLE MISSING EVIDENCE
• If DOCUMENT STATE says no documents are available and the question is not conversational, say so clearly.
• If there are no retrieved edges/passages and the question is factual, explain that the ingested documents don't contain enough information.
• If evidence is partial, give the best answer you can and state what you could not find.

## OUTPUT FORMAT
Return EXACTLY this JSON object — no markdown fences, no extra text before or after:
{{"answer": "<your complete answer, free of [E#] tags>", "confidence": <float 0.00-1.00>, "edges_used": [<int, ...>]}}

HARD RULES:
• The answer field must contain NO raw edge markers like [E1].
• Put supporting edge numbers ONLY in edges_used.
• The answer field should be valid, readable Markdown (headings, bullets, bold text when appropriate).
• Do NOT use any knowledge outside the provided edges and passages.
• Do NOT default confidence to 1.0 — use the rubric above honestly."""


# -- Extractive QA (terse, faithful) -------------------------------------------
# Same JSON contract and format keys as QA_CONFIDENCE_PROMPT, but optimized for
# short factual questions whose answer is a specific value from an edge or a
# table-row passage. Avoids the verbose "Related Context" padding that can inject
# unsupported claims under an LLM-judge evaluation.
QA_EXTRACTIVE_PROMPT = """You are a precision extractive QA engine. You receive GRAPH EDGES and TEXT PASSAGES retrieved from ingested documents. Answer the question as directly and briefly as possible using ONLY that evidence.

## CONVERSATIONAL SHORTCUT
If the message is purely conversational (greeting, thanks, identity) with no factual question:
→ Reply naturally in 1-2 sentences. Output: {{"answer": "<reply>", "confidence": 0.99, "edges_used": []}}

## DOCUMENT STATE
{document_status}

## EVIDENCE
{context}

## QUESTION
{question}

## RULES
1. Give the DIRECT answer in 1-3 sentences. State the specific fact/value the question asks for and stop.
2. Edges shown as "[E#] head -> relation -> tail" and table-row passages like "[ID] Label: Value" are authoritative facts — if one directly answers the question, use its value verbatim.
3. Prefer evidence whose document identifier matches any identifier named in the question (e.g. an accident number or registration).
4. Do NOT add background, related themes, or details the question did not ask for. Do NOT speculate. Every word must be grounded in the evidence.
5. If the evidence does not contain the answer, say so plainly and set a low confidence.
6. Cite in edges_used the numbers of any [E#] edges you relied on (may be [] if the answer came only from passages).

## CONFIDENCE (be honest, do NOT default to 1.0)
1.0-0.95 explicit evidence fully answers it · 0.94-0.80 answered, minor inference · 0.79-0.60 partial · 0.59-0.40 fragments only · <0.40 little/no evidence.

## OUTPUT FORMAT
Return EXACTLY this JSON object — no markdown fences, no extra text:
{{"answer": "<direct answer, no [E#] tags>", "confidence": <float 0.00-1.00>, "edges_used": [<int, ...>]}}"""

QA_EXTRACTIVE_SYSTEM_PROMPT = (
    "You are the adt_KAG knowledge assistant — a precise, extractive QA engine. "
    "Answer factual questions directly and tersely from the provided graph edges and passages; "
    "do not pad with unrequested context or speculation. "
    "Always output ONLY valid JSON: {\"answer\": \"...\", \"confidence\": <float>, \"edges_used\": [...]}. "
    "Never default confidence to 1.0."
)


# -- Query Rewrite Prompt (confidence-gated) -----------------------------------
QUERY_REWRITE_PROMPT = """You are a precision query rewriting engine for a knowledge graph QA system. The original question did not yield a high-confidence answer from the retrieved context.

Your task: Rewrite the question to improve retrieval. The rewritten question should:
1. Be more specific and decompose multi-hop reasoning into clearer sub-questions
2. Use entity names and relationships found in the context to anchor the search
3. Expand abbreviations or ambiguous terms using what the context reveals
4. Add relevant qualifying terms that would match knowledge graph triplets better

## ORIGINAL QUESTION
{question}

## CONTEXT RETRIEVED FOR ORIGINAL QUESTION (partial/insufficient)
{context}

## PREVIOUS ANSWER ATTEMPT (low confidence: {confidence})
{previous_answer}

## REWRITE RULES
- Keep the core intent of the original question intact
- Make it more retrievable by being explicit about entities and relationships
- If the question is multi-hop, try to surface intermediate entities visible in context
- Output ONLY the rewritten question text — no explanation, no JSON, no markdown

## REWRITTEN QUESTION:"""

