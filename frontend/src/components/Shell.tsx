import { NavLink, Outlet, useLocation } from "react-router-dom";
import { Activity, BarChart3, History, ScanLine, SplitSquareHorizontal } from "lucide-react";
import { BrandMark } from "./BrandMark";

export const NAV = [
  { to: "/", label: "Overview", icon: Activity, title: "Plot overview" },
  { to: "/scan", label: "Leaf scan", icon: ScanLine, title: "Leaf scan" },
  { to: "/compare", label: "Compare", icon: SplitSquareHorizontal, title: "Compare conditions" },
  { to: "/history", label: "History", icon: History, title: "Scan history" },
  { to: "/evaluation", label: "Evaluation", icon: BarChart3, title: "Model evaluation" },
];

function titleFor(path: string) {
  const item = [...NAV].reverse().find((n) => (n.to === "/" ? path === "/" : path.startsWith(n.to)));
  return item?.title ?? "CropPulse";
}

export function Shell() {
  const { pathname } = useLocation();
  return (
    <div className="shell">
      <aside className="sidebar" aria-label="Main navigation">
        <div className="brand">
          <BrandMark />
          <div>
            <div className="brand-name">CropPulse</div>
            <div className="brand-sub">Tomato leaf screening and live field monitoring</div>
          </div>
        </div>
        <nav className="nav">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === "/"}>
              <Icon size={17} strokeWidth={1.8} aria-hidden="true" />
              {label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <div className="main">
        <header className="topbar">
          <div className="topbar-title">
            <span className="eyebrow">CropPulse</span>
            <h1>{titleFor(pathname)}</h1>
          </div>
        </header>
        <main className="content" id="main">
          <Outlet />
        </main>
      </div>
      <nav className="tabbar" aria-label="Main navigation">
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink key={to} to={to} end={to === "/"}>
            <Icon size={20} strokeWidth={1.8} aria-hidden="true" />
            {label}
          </NavLink>
        ))}
      </nav>
    </div>
  );
}
