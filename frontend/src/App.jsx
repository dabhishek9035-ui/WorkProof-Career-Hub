import { Routes, Route, NavLink, Link } from "react-router-dom";
import Home from "./components/Home.jsx";
import Verify from "./components/Verify.jsx";
import ResumeScorer from "./components/ResumeScorer.jsx";
import Jobs from "./components/Jobs.jsx";
import Assistant from "./components/Assistant.jsx";

export default function App() {
  return (
    <>
      <header className="site-header">
        <div className="container">
          <Link to="/" className="brand">
            <span className="brand-badge">WP</span>
            WorkProof
          </Link>
          <nav className="main-nav">
            <NavLink to="/" end>Home</NavLink>
            <NavLink to="/verify">Verify an Offer</NavLink>
            <NavLink to="/resume">Resume Scorer</NavLink>
            <NavLink to="/jobs">Jobs</NavLink>
          </nav>
        </div>
      </header>

      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/verify" element={<Verify />} />
        <Route path="/resume" element={<ResumeScorer />} />
        <Route path="/jobs" element={<Jobs />} />
      </Routes>

      <footer className="site-footer">
        <div className="container">
          <div>
            <strong>WorkProof — hackathon MVP.</strong> Decision support, not a verdict:
            never pay for an internship, and verify employers through official sources
            before accepting.
          </div>
          <div>Built at BMSIT · Evidence over opaque scores</div>
        </div>
      </footer>

      <Assistant />
    </>
  );
}
