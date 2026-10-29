import { useEffect, useState } from "react";
import { api } from "../api.js";

function ScoreBar({ b }) {
  const pct = Math.round((b.earned / b.weight) * 100);
  return (
    <div className="score-bar">
      <div className="bar-track">
        <div className="bar-fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="bar-meta">
        <span><strong>{b.component}</strong> — {b.detail}</span>
        <span>{b.earned} / {b.weight}</span>
      </div>
    </div>
  );
}

function ScoreView({ result }) {
  return (
    <div className="card mt">
      <h2>Match result — {result.job_title}</h2>
      <div className="score-head mt">
        <div className="score-big">
          {result.overall}<small> / {result.max}</small>
        </div>
        <div style={{ flex: 1, minWidth: 260 }}>
          <strong>{result.score_label}</strong>
          <p className="muted">{result.methodology}</p>
        </div>
      </div>

      {result.breakdown.map((b) => <ScoreBar b={b} key={b.component} />)}

      {result.predicted_roles && result.predicted_roles.length > 0 && (
        <div className="mt">
          <h3>How the model reads your resume</h3>
          <p className="muted">
            A classifier trained on 962 labelled real resumes predicts which role families your
            resume text reads as. This job description reads as{" "}
            <strong>{result.jd_predicted_role ? result.jd_predicted_role.role : "unknown"}</strong>.
          </p>
          <div className="chips-wrap">
            {result.predicted_roles.map((r) => (
              <span className="keyword-chip" key={r.role}>
                {r.role} · {(r.probability * 100).toFixed(0)}%
              </span>
            ))}
          </div>
          {result.model_info && (
            <p className="muted" style={{ marginTop: 8 }}>
              Role model CV accuracy: {result.model_info.role_model_cv_accuracy ?? "—"} ·
              Matcher rank-1 on held-out resumes: {result.model_info.matcher_retrieval_rank1 ?? "—"} ·
              Skill weights: {result.model_info.skill_weights_source ?? "—"}
            </p>
          )}
        </div>
      )}

      <div className="grid-2 mt">
        <div>
          <h3>Matched keywords ({result.matched_keywords.length})</h3>
          <div className="chips-wrap">
            {result.matched_keywords.map((k) => (
              <span className="keyword-chip" key={k}>{k}</span>
            ))}
            {result.matched_keywords.length === 0 && <span className="muted">None found</span>}
          </div>
          <h3 className="mt">Listed but not evidenced</h3>
          <p className="muted">
            These appear in your skills list but not in any project or experience bullet.
          </p>
          <div className="chips-wrap">
            {result.skills_only_listed.map((k) => (
              <span className="keyword-chip weak" key={k}>{k}</span>
            ))}
            {result.skills_only_listed.length === 0 && <span className="muted">None — good.</span>}
          </div>
        </div>
        <div>
          <h3>Missing from your resume ({result.missing_keywords.length})</h3>
          <p className="muted">
            Required by the job description. Add only if genuinely true for you.
          </p>
          <div className="chips-wrap">
            {result.missing_keywords.map((k) => (
              <span className="keyword-chip missing" key={k}>{k}</span>
            ))}
            {result.missing_keywords.length === 0 && <span className="muted">None — full coverage.</span>}
          </div>
          <div className="callout">{result.integrity_note}</div>
        </div>
      </div>

      <h3 className="mt">Requirement-by-requirement evidence</h3>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr><th>Job requirement</th><th>Evidence found?</th><th>Where</th></tr>
          </thead>
          <tbody>
            {result.requirements_evidence.map((r, i) => (
              <tr key={i}>
                <td>{r.requirement}</td>
                <td>
                  <span className={`chip ${r.found ? "chip-ok" : "chip-unknown"}`}>
                    {r.found ? "Found" : "Not found"}
                  </span>
                </td>
                <td>{r.where.join(", ") || "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3 className="mt">Suggestions</h3>
      {result.suggestions.map((s, i) => (
        <div className="suggestion" key={i}>
          <span className="sug-type">{s.type.replace("_", " ")}</span>{s.text}
        </div>
      ))}
      {result.suggestions.length === 0 && <p className="muted">No suggestions — strong alignment.</p>}

      <h3 className="mt">Structure checklist</h3>
      <ul className="check-list">
        {result.structure_checklist.map((c) => <li key={c}>{c.replace("✓ ", "").replace("✗ ", "").split(" — ")[0]}</li>)}
      </ul>
    </div>
  );
}

export default function ResumeScorer() {
  const [resumeText, setResumeText] = useState("");
  const [file, setFile] = useState(null);
  const [jd, setJd] = useState("");
  const [title, setTitle] = useState("");
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [jobs, setJobs] = useState([]);
  const [loadedSample, setLoadedSample] = useState(false);

  useEffect(() => {
    api.get("/api/jobs").then(setJobs).catch(() => {});
  }, []);

  async function loadSample() {
    setError("");
    try {
      const s = await api.get("/api/resume/samples");
      setResumeText(s.resume);
      setJd(s.job_description);
      setTitle(s.job_title);
      setLoadedSample(true);
    } catch (err) {
      setError(err.message);
    }
  }

  function pickPortalJob(e) {
    const job = jobs.find((j) => j.id === e.target.value);
    if (!job) return;
    setJd(job.description);
    setTitle(job.title);
    setLoadedSample(false);
  }

  async function score() {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      let out;
      if (file) {
        const form = new FormData();
        form.append("file", file);
        form.append("job_description", jd);
        if (title) form.append("job_title", title);
        out = await api.post("/api/resume/score", form);
      } else {
        out = await api.post("/api/resume/score-text", {
          resume_text: resumeText,
          job_description: jd,
          job_title: title || undefined,
        });
      }
      setResult(out);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const ready = jd.trim() && (file || resumeText.trim());

  return (
    <main className="page container">
      <h1>Resume scorer</h1>
      <p className="section-intro">
        An ATS-style match score with a fully visible, data-trained methodology: 30%
        required-skill coverage weighted by how rare each skill is across ~20,000 real
        job postings, 25% evidence of those skills inside project/experience bullets,
        30% role alignment from a classifier trained on 962 labelled resumes plus
        TF-IDF similarity, 15% structure. It measures alignment, not your worth — and
        it never asks you to invent skills.
      </p>

      <div className="card">
        <div className="form-row">
          <div>
            <label className="field-label" htmlFor="portal-job">Pick a job from the portal (optional)</label>
            <select id="portal-job" defaultValue="" onChange={pickPortalJob}>
              <option value="">— choose a listing —</option>
              {jobs.map((j) => (
                <option value={j.id} key={j.id}>{j.title} · {j.employer}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="field-label" htmlFor="jd-title">Job title (optional)</label>
            <input id="jd-title" type="text" value={title}
              onChange={(e) => setTitle(e.target.value)} placeholder="e.g. Full Stack Developer Intern" />
          </div>
        </div>
        <label className="field-label" htmlFor="jd-text">Job description</label>
        <textarea id="jd-text" value={jd} onChange={(e) => setJd(e.target.value)}
          placeholder="Paste the full job description here…" />

        <label className="field-label" htmlFor="resume-text">Resume text</label>
        <textarea id="resume-text" value={resumeText} onChange={(e) => setResumeText(e.target.value)}
          placeholder="Paste your resume text, or upload a PDF/DOCX below…" />

        <div className="form-actions">
          <button className="btn btn-primary" disabled={busy || !ready} onClick={score}>
            {busy ? "Scoring…" : "Score match"}
          </button>
          <div>
            <input type="file" id="resume-file" style={{ display: "none" }}
              accept=".pdf,.docx,.txt,.md"
              onChange={(e) => setFile(e.target.files[0])} />
            <label className="btn btn-ghost" htmlFor="resume-file" style={{ cursor: "pointer" }}>
              {file ? `File: ${file.name}` : "Upload resume PDF / DOCX"}
            </label>
          </div>
          <button className="btn btn-ghost btn-small" onClick={loadSample}>
            Load demo resume + job
          </button>
          {loadedSample && <span className="file-note">Demo pair loaded — press “Score match”.</span>}
        </div>
        {error && <div className="error-box">{error}</div>}
      </div>

      {result && <ScoreView result={result} />}
    </main>
  );
}
