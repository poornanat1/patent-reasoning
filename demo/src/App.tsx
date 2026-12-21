import { useEffect, useState } from "react";
import { useIndex, useRoute } from "./lib";
import ClaimPage from "./pages/ClaimPage";
import Claims from "./pages/Claims";
import Home from "./pages/Home";
import Method from "./pages/Method";
import Results from "./pages/Results";

const NAV = [
  ["", "Introduction", "What this project is, in plain words"],
  ["claims", "Claims", "Read 96 real claims and what each version decided"],
  ["results", "Results", "How the six versions score on 2,821 claims"],
  ["method", "Method", "How it was built, a glossary, and the limits"],
] as const;

export default function App() {
  const route = useRoute();
  const index = useIndex();
  const [menu, setMenu] = useState(false);
  const page = route[0] ?? "";

  useEffect(() => {
    setMenu(false);
    window.scrollTo(0, 0);
  }, [route.join("/")]);

  let body;
  if (page === "claims" && route[1]) body = <ClaimPage id={route[1]} index={index} />;
  else if (page === "claims") body = <Claims index={index} />;
  else if (page === "results") body = <Results />;
  else if (page === "method") body = <Method />;
  else body = <Home index={index} />;

  return (
    <div className="frame">
      <div className="notch notch-top" aria-hidden="true">
        <i />
        <i />
      </div>
      <header className="bar">
        <button className="bar-link" onClick={() => setMenu(!menu)} aria-expanded={menu}>
          {menu ? "Close" : "Menu"}
        </button>
        <a className="bar-title" href="#/">
          Patent Reasoning
        </a>
        <a className="bar-link right" href="#/claims">
          Claims ({index?.length ?? 96})
        </a>
      </header>
      {menu ? (
        <nav className="menu">
          {NAV.map(([path, label, note], i) => (
            <a key={path} href={`#/${path}`} className={page === path ? "on" : ""}>
              <span className="menu-no">{String(i + 1).padStart(2, "0")}</span>
              {label}
              <span className="menu-note">{note}</span>
            </a>
          ))}
        </nav>
      ) : (
        <main key={route.join("/")}>{body}</main>
      )}
      <footer className="foot">
        <div className="foot-cols">
          <div>
            An 8-billion-parameter open model, Qwen3-8B
            <br />
            Scored on 2,821 claims it never trained on, 96 shown here
            <br />
            Real decisions from the US Patent Office
          </div>
          <div className="foot-links">
            <a href="#/">Introduction</a>
            <a href="#/claims">Claims</a>
            <a href="#/results">Results</a>
            <a href="#/method">Method</a>
          </div>
          <div className="foot-links right">
            <a href="#/method">Glossary</a>
          </div>
        </div>
        <p className="foot-note">
          A research demo. Outputs are a model's reading of public patent documents, not legal advice.
        </p>
      </footer>
      <div className="notch notch-bottom" aria-hidden="true">
        <i />
      </div>
    </div>
  );
}
