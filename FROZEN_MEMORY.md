# Can a frozen language model use two compressed memories?

**31 December 2026.** [Resume](REUSABLE_PREDICTORS.md#where-to-resume) · [Earlier retrieval study](RETRIEVAL_STUDY.md)

Put two independent records into one context, then ask a new question.
Start by checking the original reader and the representation. Keep
correct addresses supplied until this works. A useful change in either
record should change the answer. Hold out entire object and person
pairs. Do not assume a smaller context saves storage or that selecting
among two answers amounts to a general reasoning ability.

## Findings

### [F590](llm-fundamentals/00590-memory-reader/README.md) · Qualify the two-record reader

Inverse English solved 88/128 complete scenes. Direct English solved 65/128 and missed the row floor. Compact text solved 87/128. Both records are supplied and names are scored as a pair. Reverse either assignment, ask about both objects and split by clause order. Direct English got only 1/62 complete scenes in opposite order.

### [F591](llm-fundamentals/00591-memory-bridge/README.md) · Fit an independent adapter on answer supervision

Both adapters solved 0/128 complete scenes after 1,024 updates. One frozen reader, two objectives and one seed leave better interfaces open. Audit each record through a one-hop question. The original decoder recovered all 492 records, yet the joint adapter scored only 504/1,024 against 961 for English.
