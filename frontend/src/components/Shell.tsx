import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { Activity, BarChart3, Bell, History, ScanLine, SplitSquareHorizontal } from "lucide-react";
import { BrandMark } from "./BrandMark";
import { useApp } from "../lib/context";
import { usePlots } from "../lib/live";
import { useModelStatus } from "../lib/hooks";
import { FreshnessChip } from "./Freshness";
import { PilotChip, SourceBadge } from "./StatusChips";

export const NAV = [
  { to: "/", label: "Overview", icon: Activity, title: "Plot overview", sub: "Live conditions and what to inspect first" },
  { to: "/scan", label: "Leaf scan", icon: ScanLine, title: "Leaf scan", sub: "Check a photo, then screen it for three diseases" },
  { to: "/compare", label: "Compare", icon: SplitSquareHorizontal, title: "Compare conditions", sub: "Same leaf, different greenhouse conditions" },
  { to: "/history", label: "History", icon: History, title: "Scan history", sub: "Every photo, result and report" },
  { to: "/evaluation", label: "Evaluation", icon: BarChart3, title: "Model evaluation", sub: "Measured on held-out photos" },
];

function titleFor(path: string) {
  const item = [...NAV].reverse().find((n) => (n.to === "/" ? path === "/" : path.startsWith(n.to)));
  return { title: item?.title ?? "CropPulse", sub: item?.sub ?? "" };
}

export function Shell() {
  const { pathname } = useLocation();
  const { plotId, setPlotId } = useApp();
  const navigate = useNavigate();
  // An open scan belongs to one plot. Switching plot leaves it for the new plot's own scan.
  const selectPlot = (id: string) => {
    if (id === plotId) return;
    setPlotId(id);
    const open = pathname.match(/^\/(scan|compare)\/./);
    if (open) navigate(`/${open[1]}`);
  };
  const plots = usePlots();
  const model = useModelStatus();
  const plot = plots.data?.plots.find((p) => p.id === plotId);
  const alertCount = plots.data?.plots.reduce((n, p) => n + p.active_alerts.length, 0) ?? 0;

  return (
    <div className="shell">
      <a href="#main" className="skip-link">Skip to content</a>
      <aside className="sidebar" aria-label="Main navigation">
        <div className="brand">
          <BrandMark />
          <div>
            <div className="brand-name">CropPulse</div>
            <div className="brand-sub">Tomato health screening</div>
          </div>
        </div>
        <nav className="nav">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === "/"}>
              <Icon size={17} strokeWidth={1.8} aria-hidden="true" />
              {label}
              {to === "/" && alertCount > 0 && <span className="count" aria-label={`${alertCount} active alerts`}>{alertCount}</span>}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-foot">
          <span className="upper">Crop model</span>
          {model.data?.status === "ready" ? (
            <>
              <span className="small" style={{ fontWeight: 600 }}>{model.data.display_name}</span>
              <span className="row wrap" style={{ gap: 6 }}>{model.data.pilot && <PilotChip />}</span>
            </>
          ) : (
            <span className="chip warn">Model setup required</span>
          )}
          <span className="tiny faint">Screening aid · not a diagnosis</span>
        </div>
      </aside>
      <div className="main">
        <header className="topbar">
          <div className="topbar-title">
            <h1>{titleFor(pathname).title}</h1>
            <span className="eyebrow">{titleFor(pathname).sub}</span>
          </div>
          <div className="topbar-right">
            {plots.data && (
              <div className="seg" role="group" aria-label="Active plot">
                {plots.data.plots.map((p) => (
                  <button key={p.id} aria-pressed={p.id === plotId} onClick={() => selectPlot(p.id)}>
                    {p.name}
                    {p.active_alerts.length > 0 && <span className="seg-dot" aria-label="has active alert" />}
                  </button>
                ))}
              </div>
            )}
            {plots.data && pathname !== "/" && <SourceBadge source={plots.data.source} />}
            {plots.data && pathname !== "/" && <span className="hide-sm"><FreshnessChip ts={plot?.latest?.ts} staleAfter={plots.data.stale_after_s} /></span>}
            <Link to="/" className={`bell ${alertCount ? "on" : ""}`} aria-label={`${alertCount} active alerts`}>
              <Bell size={17} aria-hidden="true" />
              {alertCount > 0 && <span className="bell-count num">{alertCount}</span>}
            </Link>
          </div>
        </header>
        <main className="content" id="main" tabIndex={-1}>
          <Outlet />
        </main>
      </div>
      <nav className="tabbar" aria-label="Main navigation">
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink key={to} to={to} end={to === "/"}>
            <Icon size={20} strokeWidth={1.8} aria-hidden="true" />
            {label}
            {to === "/" && alertCount > 0 && <span className="badge">{alertCount}</span>}
          </NavLink>
        ))}
      </nav>
    </div>
  );
}
