import { Navigate, Route, Routes } from "react-router-dom";
import { Shell } from "./components/Shell";
import OverviewPage from "./pages/Overview";
import ScanPage from "./pages/Scan";
import ComparePage from "./pages/Compare";
import HistoryPage from "./pages/History";
import EvaluationPage from "./pages/Evaluation";

export default function App() {
  return (
    <Routes>
      <Route element={<Shell />}>
        <Route index element={<OverviewPage />} />
        <Route path="scan" element={<ScanPage />} />
        <Route path="scan/:scanId" element={<ScanPage />} />
        <Route path="compare" element={<ComparePage />} />
        <Route path="compare/:scanId" element={<ComparePage />} />
        <Route path="history" element={<HistoryPage />} />
        <Route path="evaluation" element={<EvaluationPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}
