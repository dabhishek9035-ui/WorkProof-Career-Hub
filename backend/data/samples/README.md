# Demo samples

Use these to reproduce the demo in minutes.

- `offer_a.txt` — sample offer with **planted warning signs**: registration fee,
  UPI payment to a personal number, Gmail recruiter for a "Pvt Ltd" company,
  urgency language, guaranteed certificate, Aadhaar/bank details request.
  Expected report: high-severity warnings; status band advises not to pay.
- `offer_b.txt` — clean offer: matching corporate domain, stipend paid **to**
  the student, named mentor, concrete work, no fees, a real deadline (not
  pressure). Expected report: domain-consistency evidence, no warnings, some
  honest unknowns (the demo company is fictional, so its website will not
  resolve and it will not appear in the checked-source list — the report
  labels both as unknown, never as fraud).
- `sample_resume.txt` + `sample_jd.txt` — a resume and job description pair
  for the resume scorer demo. The resume deliberately misses a few
  requirements (Docker, AWS) and lists FastAPI without project evidence so
  the breakdown and suggestions have something to show.

Load them from the UI (paste the text) or via the API:

```bash
curl -X POST http://127.0.0.1:8000/api/verify/text \
  -H "Content-Type: application/json" \
  -d '{"text": "<contents of offer_a.txt>"}'
```
