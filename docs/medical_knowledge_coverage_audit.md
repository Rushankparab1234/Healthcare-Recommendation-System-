# HealthWise AI — MedlinePlus XML Coverage Audit
**Audit date:** 2026-11-29

**Scope:** Persistent approved local evidence from the official MedlinePlus Health Topic XML; coverage and retrieval audit, not clinical validation.

## Results

- Official XML declares 2,033 records; 2,027 English/usable-summary records parsed.
- 13 of 20 requested topics matched by exact title or explicit source synonym; 13 XML documents were approved and indexed.
- Active corpus: 15 approved logical documents and 72 usable indexed passages (including retained non-XML documents). The index is version 2 with 17 versioned records; the registry has 15 active/retained entries.
- Coverage: **2 adequate**, **11 partial**, **7 without approved evidence**. Baseline was 0 / 4 / 16 respectively.
- 37 topic-intent cells now have at least partial approved passage support; this does not mean the passages are sufficient for every user question.

The archive is stored separately from processed data. Only the XML `full-summary` was ingested. The source states the health-topic summary content is public domain with attribution; linked third-party pages were not fetched. Required attribution: **MedlinePlus, National Library of Medicine**.

## Curated XML document inventory

| Topic | Source title | Topic ID | Original URL | Summary passages | Supported intents | Population | Language | XML date-created | Update date |
|---|---|---:|---|---:|---|---|---|---|---|
| Headache | Headache | 273 | [https://medlineplus.gov/headache.html](https://medlineplus.gov/headache.html) | 4 | causes, medication_education, professional_care, self_care_education, warning_signs | general | English | 01/27/1999 | Not provided |
| Abdominal pain | Abdominal Pain | 3061 | [https://medlineplus.gov/abdominalpain.html](https://medlineplus.gov/abdominalpain.html) | 2 | professional_care, warning_signs | general | English | 01/07/2003 | Not provided |
| Fever | Fever | 511 | [https://medlineplus.gov/fever.html](https://medlineplus.gov/fever.html) | 4 | causes, medication_education, self_care_education, treatment_education | general | English | 01/05/2000 | Not provided |
| Cough | Cough | 1543 | [https://medlineplus.gov/cough.html](https://medlineplus.gov/cough.html) | 2 | causes, self_care_education | general | English | 10/03/2001 | Not provided |
| Common cold | Common Cold | 196 | [https://medlineplus.gov/commoncold.html](https://medlineplus.gov/commoncold.html) | 8 | causes, medication_education, prevention, professional_care, self_care_education, symptoms, treatment_education | general | English | 10/01/1999 | Not provided |
| Sore throat | Sore Throat | 4748 | [https://medlineplus.gov/sorethroat.html](https://medlineplus.gov/sorethroat.html) | 3 | causes, medication_education, self_care_education, treatment_education | general | English | 07/23/2008 | Not provided |
| Constipation | Constipation | 200 | [https://medlineplus.gov/constipation.html](https://medlineplus.gov/constipation.html) | 3 | causes, prevention, self_care_education, symptoms | general | English | 02/26/1999 | Not provided |
| Back pain | Back Pain | 157 | [https://medlineplus.gov/backpain.html](https://medlineplus.gov/backpain.html) | 4 | medication_education, professional_care, self_care_education, symptoms, treatment_education | general | English | 04/23/1999 | Not provided |
| Migraine | Migraine | 3157 | [https://medlineplus.gov/migraine.html](https://medlineplus.gov/migraine.html) | 14 | causes, medication_education, prevention, risk_factors, self_care_education, symptoms, treatment_education | general | English | 03/05/2003 | Not provided |
| Fatigue | Fatigue | 5324 | [https://medlineplus.gov/fatigue.html](https://medlineplus.gov/fatigue.html) | 6 | causes, diagnosis_education, professional_care, self_care_education, symptoms | general | English | 03/08/2010 | Not provided |
| Heartburn | Heartburn | 1653 | [https://medlineplus.gov/heartburn.html](https://medlineplus.gov/heartburn.html) | 5 | causes, medication_education, symptoms, warning_signs | general | English | 05/28/2002 | Not provided |
| Skin rash | Rashes | 208 | [https://medlineplus.gov/rashes.html](https://medlineplus.gov/rashes.html) | 4 | causes, professional_care, symptoms, treatment_education | general | English | 08/12/1999 | Not provided |
| Dehydration | Dehydration | 6051 | [https://medlineplus.gov/dehydration.html](https://medlineplus.gov/dehydration.html) | 11 | causes, diagnosis_education, prevention, professional_care, risk_factors, self_care_education, symptoms, treatment_education, warning_signs | adults; children_adolescents/infants/young_children; general | English | 10/01/2012 | Not provided |

### Retained preexisting approved documents

These records were preserved and remain searchable; their existing source permissions and content were not replaced by the XML curation.

| Document ID | Title | Publisher | Original URL | Indexed passages | Supported intents | Permission/attribution basis |
|---|---|---|---|---:|---|---|
| medlineplus-chest-pain | Chest Pain | U.S. National Library of Medicine | [https://medlineplus.gov/chestpain.html](https://medlineplus.gov/chestpain.html) | 1 | causes, emergency_warning_signs | MedlinePlus identifies health topic summaries as public domain. This exact allowlisted URL is a health topic summary, not a licensed medical encyclopedia article. See https://medlineplus.gov/about/using/usingcontent/. |
| icmr-headache-warning-signs | Headache red flag signs and referral | Indian Council of Medical Research | [https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952344_neurology_headache.pdf](https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952344_neurology_headache.pdf) | 1 | emergency_warning_signs | ICMR website copyright policy permits free, accurate reproduction with prominent source acknowledgment and excludes third-party material. Only the clearly labeled red-flag/referral section was manually reviewed and transcribed; medication and treatment tables are excluded. See https://www.icmr.gov.in/copyright-policy. |

**Licensing and attribution:** The MedlinePlus source states its health-topic summaries are public domain and may be reused with MedlinePlus attribution. The summary text is retained after XML markup-to-text extraction and whitespace normalization; passage boundaries and intent labels are derived metadata. No linked article, image, drug monograph, or third-party material was copied. See [MedlinePlus XML](https://medlineplus.gov/xml.html), [XML description](https://medlineplus.gov/xmldescription.html), and [Using MedlinePlus content](https://medlineplus.gov/about/using/usingcontent/).

## Coverage matrix

| Topic | Causes | Symptoms | Self-care | Prevention | Warning signs | Professional care | Overall |
|---|---|---|---|---|---|---|---|
| Headache | Partial | Partial | Partial | None | Verified | Verified | Partial |
| Abdominal pain | None | Partial | None | None | Verified | Verified | Partial |
| Fever | Verified | None | Partial | None | None | None | Partial |
| Cough | Verified | Partial | Partial | None | None | None | Partial |
| Common cold | Verified | Verified | Verified | Verified | Verified | Verified | Adequate |
| Sore throat | Verified | None | Verified | None | None | None | Partial |
| Nausea | None | None | None | None | None | None | No approved evidence |
| Vomiting | None | None | None | None | None | None | No approved evidence |
| Diarrhea | None | None | None | None | None | None | No approved evidence |
| Constipation | None | Verified | Partial | Verified | None | Partial | Partial |
| Back pain | None | Verified | Verified | None | Partial | Verified | Partial |
| Migraine | Verified | Verified | Verified | Partial | None | Partial | Partial |
| Dizziness | None | None | None | None | None | None | No approved evidence |
| Fatigue | Verified | Verified | Verified | None | None | Verified | Partial |
| Heartburn | Verified | Verified | Partial | None | Verified | Verified | Partial |
| Joint pain | None | None | None | None | None | None | No approved evidence |
| Muscle pain | None | None | None | None | None | None | No approved evidence |
| Skin rash | Verified | Verified | None | None | None | Verified | Partial |
| Dehydration | Verified | Verified | Verified | Verified | Verified | Verified | Adequate |
| Allergies | None | None | None | None | None | None | No approved evidence |

A verified cell means the source passage directly supports that general-education intent. Partial cells denote narrow or limited evidence. No evidence means no approved passage in this persisted scope. Topic names in taxonomies, query aliases, and evaluation prompts are not counted as evidence.

## Retrieval evaluation

All cases ran against the local approved corpus with live search and external inference disabled. Retrieved passages and their exact content/URLs, answer sections, rejected evidence, and abstention state are in `data/rag_evaluation/medlineplus_xml_before_after_evaluation.json`.

| Case | Accepted passages | Result |
|---|---:|---|
| headache_causes | 1 | Evidence returned; inspect cited answer sections |
| headache_self_care | 1 | Evidence returned; inspect cited answer sections |
| abdominal_pain_causes | 0 | Appropriate abstention |
| abdominal_pain_self_care | 0 | Appropriate abstention |
| fever_causes | 2 | Evidence returned; inspect cited answer sections |
| cough_self_care | 1 | Evidence returned; inspect cited answer sections |

### Interpretation and remaining answer gaps

- **Headache causes:** Retrieval now selects the Headache summary passage that names tension headache and describes its associated muscle tightness/stress factors. This remains one narrow explanation, not a comprehensive cause list.
- **Headache self-care:** Retrieval selects the passage mentioning lifestyle changes, relaxation, and pain relievers. The source does not provide concrete relaxation steps or medication selection/dosing; response remains appropriately general.
- **Abdominal pain causes and self-care:** Neither query has an accepted passage. The exact topic summary describes where pain may originate and supplies escalation signs, but not common cause categories or home-care steps. Abstention is appropriate.
- **Fever causes:** Two topic-specific passages were retrieved: infections as the most common cause and a list of other causes. The treatment passage is screened out as cause evidence unless it contains a causal assertion.
- **Cough self-care:** The topic-specific passage supports water and humidified air/steam as general information. It also includes medicine cautions, which are not converted into personalized advice.

### Source matching and gaps

Unmatched scope labels: Nausea, Vomiting, Diarrhea, Dizziness, Joint pain, Muscle pain, Allergies. The XML has an exact-title Diarrhea record but it lacks a `full-summary`, so it is not a usable approved evidence document. Nausea/Vomiting are present only in a combined title without those labels as source synonyms; Dizziness is present only in a combined Dizziness and Vertigo title; Allergy is singular and does not list Allergies as an explicit synonym; joint and muscle pain have no exact title or source synonym. These were not force-mapped.

## Reproducibility and integrity

- Dataset version/date: `11/28/2026 02:30:04` / `11/28/2026 02:30:04`.
- Retrieved: `2026-11-28T21:19:49.683756+00:00`; archive SHA-256: `305fc7fd2fdf361e874d0fb25f0dedaf465819a153513b4197d221834ac91061`; XML SHA-256: `ca8eb1320eea5b5b838597391779ea8df9347fe5488f62b243d2bc1a295bf681`.
- Original archive: `data/knowledge_base/raw/medlineplus/mplus_topics_compressed_2026-11-28.zip`.
- The ingestion created pre-change timestamped backups of source documents, registry, and index under `data/knowledge_base/backups/`.
- The curator merges by canonical URL, keeps prior content versions, skips identical source content, and writes an index snapshot containing versioned records.
- Run `python scripts/download_medlineplus_xml.py` to retrieve the latest official archive and `python scripts/curate_medlineplus_topics.py --apply` to parse and merge it.

## Next evidence work

1. Acquire approved general abdominal pain education covering common broad causes and general self-care, with explicit reuse terms.
2. Find dedicated MedlinePlus XML records or another approved source for nausea, vomiting, diarrhea, dizziness, joint pain, muscle pain, and allergies; require exact source synonym verification and review the full summary before adding.
3. Acquire more specific headache self-care and causes material with clear attribution/reuse terms. The current summary supports only broad self-care and one tension-headache explanation.
4. Review limited passages for constipation, sore throat, rash, fatigue, and fever to determine whether additional warnings and escalation guidance are needed.
5. Add intent-level answer quality review and source-entailment checks before describing a topic as adequately supported beyond this coverage audit.

**No clinical accuracy or clinical validation is claimed.**