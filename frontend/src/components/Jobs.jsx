import { useEffect, useState } from "react";
import { api } from "../api.js";

const STATUS_LABEL = {
  official_source_confirmed: "Official source confirmed",
  source_checked: "Source checked",
  needs_review: "Needs review",
  unavailable: "Unavailable / expired",
};

function JobDetail({ job, onClose, onFlagged }) {
  const [reason, setReason] = useState("");
  const [flagBusy, setFlagBusy] = useState(false);
  const [error, setError] = useState("");

  async function flag() {
    setFlagBusy(true);
    setError("");
    try {
      const updated = await api.post(`/api/jobs/${job.id}/flag`, { reason });
      onFlagged(updated);
    } catch (err) {
      setError(err.message);
    } finally {
      setFlagBusy(false);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h2>{job.title}</h2>
        <p className="muted">{job.employer} · {job.location || "—"} · {job.work_mode || "—"} · {job.employment_type || "—"}</p>
        <span className={`chip status-${job.status}`}>{STATUS_LABEL[job.status] || job.status}</span>
        {job.stipend && <p className="mt"><strong>Stipend:</strong> {job.stipend}</p>}
        {job.skills?.length > 0 && (
          <div className="chips-wrap">
            {job.skills.map((s) => <span className="keyword-chip" key={s}>{s}</span>)}
          </div>
        )}
        <p className="job-desc mt">{job.description}</p>

        <div className="card mt" style={{ boxShadow: "none", background: "var(--bg)" }}>
          <h3>Source & verification</h3>
          <div className="table-wrap">
            <table className="data-table">
              <tbody>
                <tr><th>Source</th><td>{job.source_name || "—"}</td></tr>
                <tr><th>Source URL</th>
                  <td>{job.source_url ? <a href={job.source_url} target="_blank" rel="noreferrer">{job.source_url}</a> : "—"}</td>
                </tr>
                <tr><th>Application</th>
                  <td>{job.application_url
                    ? <a href={job.application_url} target="_blank" rel="noreferrer">Apply at the original source →</a>
                    : "No official link — see notes"}</td>
                </tr>
                <tr><th>First collected</th><td>{job.first_collected}</td></tr>
                <tr><th>Last checked</th><td>{job.last_checked}</td></tr>
                <tr><th>Notes</th><td>{job.verification_notes || "—"}</td></tr>
              </tbody>
            </table>
          </div>
          <p className="muted mt">
            A checked URL is not proof that an employer is trustworthy. Always apply
            through the original source.
          </p>
        </div>

        {job.status !== "unavailable" && (
          <div className="mt">
            <label className="field-label" htmlFor="flag-reason">Flag this listing (expired, wrong, or suspicious)</label>
            <div className="form-row">
              <input id="flag-reason" type="text" value={reason}
                onChange={(e) => setReason(e.target.value)}
                placeholder="e.g. link expired, recruiter asked for money…" />
              <button className="btn btn-danger" disabled={flagBusy || reason.trim().length < 3} onClick={flag}>
                {flagBusy ? "Flagging…" : "Flag for review"}
              </button>
            </div>
            {error && <div className="error-box">{error}</div>}
          </div>
        )}

        <div className="form-actions">
          <button className="btn btn-ghost" onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}

export default function Jobs() {
  const [jobs, setJobs] = useState([]);
  const [meta, setMeta] = useState(null);
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("");
  const [type, setType] = useState("");
  const [status, setStatus] = useState("");
  const [skill, setSkill] = useState("");
  const [selected, setSelected] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function load() {
    setLoading(true);
    setError("");
    try {
      const params = new URLSearchParams();
      if (query) params.set("query", query);
      if (mode) params.set("work_mode", mode);
      if (type) params.set("employment_type", type);
      if (status) params.set("status", status);
      if (skill) params.set("skill", skill);
      setJobs(await api.get(`/api/jobs?${params.toString()}`));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    api.get("/api/jobs/meta").then(setMeta).catch(() => {});
  }, []);
  useEffect(() => {
    const t = setTimeout(load, 250);
    return () => clearTimeout(t);
  }, [query, mode, type, status, skill]); // eslint-disable-line

  return (
    <main className="page container">
      <h1>Jobs</h1>
      <p className="section-intro">
        A small, clearly disclosed catalogue — not a scrape of every board. Every
        listing shows its source, its verification status, and when it was last
        checked. Apply only through the original source link.
      </p>

      <div className="filters">
        <input type="text" placeholder="Search role or employer…" value={query}
          onChange={(e) => setQuery(e.target.value)} />
        <select value={mode} onChange={(e) => setMode(e.target.value)}>
          <option value="">Any work mode</option>
          {meta?.work_modes.map((m) => <option key={m} value={m}>{m}</option>)}
        </select>
        <select value={type} onChange={(e) => setType(e.target.value)}>
          <option value="">Any type</option>
          {meta?.employment_types.map((t) => <option key={t} value={t}>{t}</option>)}
        </select>
        <select value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">Any status</option>
          {meta?.statuses.map((s) => <option key={s} value={s}>{STATUS_LABEL[s] || s}</option>)}
        </select>
        <select value={skill} onChange={(e) => setSkill(e.target.value)}>
          <option value="">Any skill</option>
          {meta?.skills.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>
      </div>

      {loading && <div className="loading">Loading listings…</div>}
      {error && <div className="error-box">{error}</div>}
      {!loading && !error && jobs.length === 0 && (
        <div className="card"><p>No listings match those filters. Try clearing a filter.</p></div>
      )}

      <div className="grid-2">
        {jobs.map((job) => (
          <div className="card job-card" key={job.id} style={{ cursor: "pointer" }}
            onClick={() => setSelected(job)}>
            <div className="job-head">
              <h3>{job.title}</h3>
              <span className={`chip status-${job.status}`}>{STATUS_LABEL[job.status] || job.status}</span>
            </div>
            <div className="job-meta">
              <span><strong>{job.employer}</strong></span>
              {job.location && <span>{job.location}</span>}
              <span>{job.work_mode}</span>
              <span>{job.employment_type}</span>
              {job.stipend && <span>{job.stipend}</span>}
            </div>
            <p className="job-desc">{job.description}</p>
            <div className="job-source">
              Source: {job.source_name || "—"} · last checked {job.last_checked}
              {job.flags > 0 && <> · ⚑ {job.flags} flag{job.flags > 1 ? "s" : ""}</>}
            </div>
          </div>
        ))}
      </div>

      {selected && (
        <JobDetail
          job={selected}
          onClose={() => setSelected(null)}
          onFlagged={(updated) => { setSelected(updated); load(); }}
        />
      )}
    </main>
  );
}
