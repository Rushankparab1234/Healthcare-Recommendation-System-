# Evidence Quality and Retrieval Precision

**Milestone status:** deterministic metadata and retrieval changes implemented; human review and clinical validation remain outstanding.

## What changed

- MedlinePlus full-summary passages now carry sentence-level intent evidence (rule ID and supporting source sentence) and structured population fields: `applies_to`, `population_mentions`, `caveats_for`, scope confidence, review status, and a reason.
- Added the distinct `risk_factors` intent. Population mentions in a risk-group list are recorded as mentions, not as an exclusive population restriction.
- Medical mentions such as medicines in a cause list do not alone create medication education or self-care labels. Medication guidance requires a more direct informational cue.
- Section-heading context supports topic-specific prevention lists. Existing source text remains unchanged.
- Retrieval consumes the passage metadata, applies the intent and population gates, keeps exact topic/title checks, emits stable passage IDs, and rejects unsupported intents rather than treating topic keyword overlap as sufficient.
- `metadata_overrides.json` is an explicit review queue mechanism. No human overrides are currently approved; nothing is represented as human-reviewed.

## Corpus snapshot

- 15 active approved logical documents; 70 stored passages across the active documents (the earlier coverage audit counts 72 searchable chunks because two retained documents are represented as chunks without passage records).
- 13 exact-title or source-verified synonym MedlinePlus XML topics matched from the downloaded archive; 70 curated summary passages.
- Across stored passage labels: causes 16, general self-care 15, symptoms 10, medication education 9, professional care 8, treatment education 8, prevention 5, warning signs 4, diagnosis education 3, risk factors 2. Counts overlap because a passage can have more than one directly supported intent.
- 68 passages have general applicability; the remaining four population-scoped passage records distinguish adults, children/adolescents, infants, and young children. No population item is currently auto-flagged for human review; zero approved overrides exist.
- The official XML declared 2,033 records and supplied 2,027 records with usable full summaries. Only approved full-summary content was ingested; no linked pages were scraped.

## Evaluation

The versioned 12-case set is `data/rag_evaluation/evidence_quality_gold_cases.json`. The expected passage IDs are engineering judgments based on the cited source text and topic/intent requirement. They are pending independent human review and are not a clinically validated gold standard.

The current run is recorded in `data/rag_evaluation/evidence_quality_after.json`; the passage-level classification audit with actual evidence sentences is `data/rag_evaluation/evidence_classification_audit.csv`. The immutable before snapshot is `data/rag_evaluation/evidence_quality_baseline.json`.

The after set reports retrieval precision@5, recall@5, MRR@5, NDCG@5, citation-reference validity, and expected abstention behavior. Before/after values are compared only for exact query strings in the saved baseline; no baseline classifier gold labels existed. Answer faithfulness, unsupported-claim rate, and clinical correctness are not automatically scored and require human assessment. Do not interpret any retrieval score as clinical performance.

## Known evidence gaps

- Abdominal pain has a general overview and escalation material, but no accepted broad causes list or self-care passage; retrieval abstains for those intents.
- The current headache source supports one narrow tension-headache explanation and broad lifestyle/relaxation wording, not a comprehensive causes or detailed self-care guide.
- Seven requested labels have no exact/verified-synonym approved MedlinePlus topic match in this archive: nausea, vomiting, diarrhea (the exact-title record has no full summary), dizziness, joint pain, muscle pain, and allergies. Combined titles and near matches remain unselected.
- Rule-based intent classification can miss paraphrases and can label mixed passages at more than one intent. The emitted evidence sentence and audit CSV make those cases reviewable; independent annotation is still needed.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests/test_medlineplus_xml_curation.py -q
.\.venv\Scripts\python.exe scripts/evaluate_evidence_quality.py --after
.\.venv\Scripts\python.exe scripts/evaluate_medlineplus_ingestion.py
.\.venv\Scripts\python.exe scripts/build_medlineplus_coverage_audit.py
```

No paid API, LLM, or downloaded model is used by this milestone.
