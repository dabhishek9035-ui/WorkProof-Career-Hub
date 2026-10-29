import { Link } from "react-router-dom";

const steps = [
  {
    no: "Step 1 · Discover",
    title: "Find opportunities with traceable sources",
    body: "Browse internships and entry-level jobs where every listing shows its original source, when it was last checked, and an honest verification status.",
    to: "/jobs",
    cta: "Browse jobs",
  },
  {
    no: "Step 2 · Prepare",
    title: "See how your resume matches the role",
    body: "Compare your resume against a job description with a transparent weighted breakdown — and get suggestions you can act on truthfully.",
    to: "/resume",
    cta: "Score my resume",
  },
  {
    no: "Step 3 · Verify",
    title: "Check an offer before you commit",
    body: "Paste an offer, upload a PDF, or give a URL. WorkProof runs ten deterministic checks plus a trained fraud classifier (15,900 labelled real postings) and shows warning signs, evidence, and unknowns — never a mystery scam score.",
    to: "/verify",
    cta: "Verify an offer",
  },
  {
    no: "Step 4 · Understand",
    title: "Ask the assistant anything about WorkProof",
    body: "A grounded chatbot explains the methodology, statuses, and privacy handling — and admits when something is outside its knowledge.",
    to: "/verify",
    cta: "Open the assistant",
  },
];

export default function Home() {
  return (
    <>
      <section className="hero">
        <div className="container">
          <h1>Check the opportunity before it checks you.</h1>
          <p className="tagline">
            WorkProof helps students verify internships with evidence, discover jobs
            from traceable sources, and understand how their resume matches a role —
            decision support built on inspectable checks, not opaque AI scores.
          </p>
          <div className="hero-cta">
            <Link className="btn btn-primary" to="/verify">Verify an offer</Link>
            <Link className="btn btn-ghost" to="/jobs">Browse verified jobs</Link>
          </div>
        </div>
      </section>

      <main className="page container">
        <h2>One student journey, four connected tools</h2>
        <p className="section-intro">
          Each module reinforces the same promise: know where an opportunity came
          from, what has been checked, and what remains unknown.
        </p>
        <div className="grid-3">
          {steps.map((s) => (
            <div className="card journey-step" key={s.no}>
              <div className="step-no">{s.no}</div>
              <h3>{s.title}</h3>
              <p className="job-desc">{s.body}</p>
              <p><Link to={s.to}><strong>{s.cta} →</strong></Link></p>
            </div>
          ))}
        </div>

        <h2 className="mt">What makes a finding trustworthy</h2>
        <div className="grid-3">
          <div className="card">
            <h3>Evidence with sources</h3>
            <p className="job-desc">
              Every check quotes the exact line it found, names the rule, and links
              its reasoning. You can disagree with a finding because you can see it.
            </p>
          </div>
          <div className="card">
            <h3>Unknowns stay unknown</h3>
            <p className="job-desc">
              An absent website or an unfamiliar company is reported as{" "}
              <em>unknown</em> — never as fraud. Most genuine small companies will
              not appear in any checked-source list.
            </p>
          </div>
          <div className="card">
            <h3>No scores you can't question</h3>
            <p className="job-desc">
              The resume score shows its weights and model metrics; the verification
              report shows every check and the classifier's most influential words.
              Every trained model's dataset and held-out metrics are published at
              /api/models.
            </p>
          </div>
        </div>

        <div className="callout mt">
          <strong>Student rule of thumb:</strong> genuine internships pay you. If
          anyone asks for a fee, a deposit, or your OTP — walk away and report it to
          your placement cell.
        </div>
      </main>
    </>
  );
}
