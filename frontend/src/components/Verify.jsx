import { useEffect, useState } from "react";
import { api } from "../api.js";

const SEVERITY_LABEL = { high: "High", medium: "Medium", low: "Minor", info: "Info" };

function bandClass(band) {
  if (band.startsWith("Warning signs")) return "band-high";
  if (band.startsWith("Some warning")) return "band-medium";
  if (band.startsWith("Minor concerns")) return "band-low";
  return "band-clean";
}

function FindingCard({ f }) {
  return (
    <div className={`finding finding-col-${f.category}`}>
      <div className="finding-head">
        <h3>{f.title}</h3>
        <span className={`chip chip-${f.severity}`}>
          {SEVERITY_LABEL[f.severity] || f.severity}
        </span>
      </div>
      <blockquote>“{f.evidence}”</blockquote>
      <p>{f.explanation}</p>
      <p className="recommendation">
        <strong>What to do: </strong>{f.recommendation}
      </p>
    </div>
  );
}

function ReportView({ report }) {
  const groups = {
    warning: report.findings.filter((f) => f.category === "warning"),
    evidence: report.findings.filter((f) => f.category === "evidence"),
    unknown: report.findings.filter((f) => f.category === "unknown"),
  };
  const s = report.summary;
  return (
    <div className="card mt">
      <h2>Evidence report</h2>
      <div className={`band ${bandClass(report.status_band)}`}>{report.status_band}</div>
      <div className="summary-chips">
        <span className="chip chip-info">{s.checks_run} checks run</span>
        <span className="chip chip-high">{s.warnings_high} serious</span>
        <span className="chip chip-medium">{s.warnings_medium} medium</span>
        <span className="chip chip-low">{s.warnings_low} minor</span>
        <span className="chip chip-ok">{s.evidence_items} positive evidence</span>
        <span className="chip chip-unknown">{s.unknowns} unknown</span>
      </div>

      {groups.warning.length > 0 && (
        <>
          <h3 className="mt">Warning signs</h3>
          {groups.warning.map((f) => <FindingCard f={f} key={f.rule} />)}
        </>
      )}
      {groups.evidence.length > 0 && (
        <>
          <h3 className="mt">Supporting evidence</h3>
          {groups.evidence.map((f) => <FindingCard f={f} key={f.rule} />)}
        </>
      )}
      {groups.unknown.length > 0 && (
        <>
          <h3 className="mt">Could not verify — ask the employer</h3>
          {groups.unknown.map((f) => <FindingCard f={f} key={f.rule} />)}
        </>
      )}

      <div className="grid-2 mt">
        <div className="card">
          <h3>Questions to ask the employer</h3>
          <ul className="check-list">
            {report.questions_to_ask.map((q) => <li key={q}>{q}</li>)}
          </ul>
        </div>
        <div className="card">
          <h3>Recommended next steps</h3>
          <ul className="steps-list">
            {report.next_steps.map((n) => <li key={n}>{n}</li>)}
          </ul>
          <h3 className="mt">Detected details</h3>
          <div className="table-wrap">
            <table className="data-table">
              <tbody>
                <tr><th>Company</th><td>{report.detected.company || "Not detected"}</td></tr>
                <tr><th>Role</th><td>{report.detected.role || "Not detected"}</td></tr>
                <tr><th>Emails</th><td>{report.detected.emails.join(", ") || "—"}</td></tr>
                <tr><th>Phone numbers</th><td>{report.detected.phones.join(", ") || "—"}</td></tr>
                <tr><th>Amounts</th><td>{report.detected.amounts.map((a) => a.amount).join(", ") || "None found"}</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <CampusPatterns />

      <div className="disclaimer">{report.disclaimer}</div>
    </div>
  );
}

function CampusPatterns() {
  const [patterns, setPatterns] = useState(null);
  useEffect(() => {
    api.get("/api/reports/patterns").then(setPatterns).catch(() => {});
  }, []);
  if (!patterns || !patterns.repeated_recruiters.length) return null;
  return (
    <div className="card mt">
      <h3>Campus pattern view (placement cell)</h3>
      <p className="muted">
        The same recruiter signals appearing across multiple reports. Repetition is a
        prompt for human review — never a public accusation.
      </p>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr><th>Recruiter contact</th><th>Reports</th><th>Serious warnings</th><th>Last seen</th></tr>
          </thead>
          <tbody>
            {patterns.repeated_recruiters.map((r) => (
              <tr key={r.contact}>
                <td>{r.contact}</td><td>{r.reports}</td><td>{r.high_warnings}</td>
                <td>{(r.last_seen || "").slice(0, 10)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted">{patterns.note}</p>
    </div>
  );
}

export default function Verify() {
  const [text, setText] = useState("");
  const [url, setUrl] = useState("");
  const [file, setFile] = useState(null);
  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [samples, setSamples] = useState([]);

  useEffect(() => {
    api.get("/api/verify/samples").then(setSamples).catch(() => {});
  }, []);

  async function run(fn) {
    setBusy(true);
    setError("");
    setReport(null);
    try {
      const result = await fn();
      setReport(result);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const submitText = () =>
    run(() =>
      api.post("/api/verify/text", { text, url: url.trim() || undefined })
    );
  const submitFile = () => {
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    return run(() => api.post("/api/verify/file", form));
  };

  return (
    <main className="page container">
      <h1>Verify an offer</h1>
      <p className="section-intro">
        Ten transparent checks run over the text — fees, payment channels, urgency
        language, certificate focus, email-domain consistency, missing details,
        sensitive-document requests, known sources, and website reachability. Every
        finding quotes its evidence. There is no scam percentage: read the report and
        decide.
      </p>

      <div className="card">
        <label className="field-label" htmlFor="offer-text">Paste the offer message</label>
        <textarea
          id="offer-text"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Paste the WhatsApp message, email, or offer letter text here…"
        />
        <div className="form-row mt">
          <div>
            <label className="field-label" htmlFor="offer-url">Optional: offer or company URL</label>
            <input
              id="offer-url" type="url" value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://example.com/careers/internship"
            />
          </div>
        </div>
        <div className="form-actions">
          <button className="btn btn-primary" disabled={busy || !text.trim()} onClick={submitText}>
            {busy ? "Checking…" : "Verify offer"}
          </button>
          <div>
            <input
              type="file" id="offer-file" style={{ display: "none" }}
              accept=".pdf,.docx,.txt,.md,.png,.jpg,.jpeg"
              onChange={(e) => setFile(e.target.files[0])}
            />
            <label className="btn btn-ghost" htmlFor="offer-file" style={{ cursor: "pointer" }}>
              {file ? `File: ${file.name}` : "…or upload PDF / DOCX / image"}
            </label>
          </div>
          <button className="btn btn-ghost" disabled={busy || !file} onClick={submitFile}>
            Verify uploaded file
          </button>
        </div>
        <p className="file-note">
          Files up to 10 MB. Screenshots need OCR (Tesseract) on the server — otherwise
          paste the text. Uploaded content is processed for extraction only.
        </p>
        {samples.length > 0 && (
          <div className="mt">
            <div className="file-note">Try a demo sample:</div>
            <div className="sample-buttons mt">
              {samples.map((s) => (
                <button
                  key={s.id} className="btn btn-ghost btn-small"
                  onClick={() => setText(s.text)}
                >
                  {s.label}
                </button>
              ))}
            </div>
          </div>
        )}
        {error && <div className="error-box">{error}</div>}
      </div>

      {report && <ReportView report={report} />}
    </main>
  );
}
