import { lazy, Suspense } from "react";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import Home from "./pages/Home";
const Dashboard = lazy(() => import("./pages/Dashboard"));
const Analyze = lazy(() => import("./pages/Analyze"));
const PredictionHistory = lazy(() => import("./pages/PredictionHistory"));
const PredictionDetail = lazy(() => import("./pages/PredictionDetail"));
const Analytics = lazy(() => import("./pages/Analytics"));
const ExportReport = lazy(() => import("./pages/ExportReport"));
const About = lazy(() => import("./pages/About"));
const Faq = lazy(() => import("./pages/Faq"));

export default function App() {
  return (
    <BrowserRouter>
      <Suspense fallback={<div role="status" className="min-h-screen bg-ink p-8 text-slate-300">Loading page…</div>}>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/analyze" element={<Analyze />} />
          <Route path="/predictions" element={<PredictionHistory />} />
          <Route path="/predictions/:id" element={<PredictionDetail />} />
          <Route path="/analytics" element={<Analytics />} />
          <Route path="/export" element={<ExportReport />} />
          <Route path="/about" element={<About />} />
          <Route path="/faq" element={<Faq />} />
        </Routes>
      </Suspense>
    </BrowserRouter>
  );
}