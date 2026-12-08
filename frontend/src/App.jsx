import React, { useState, useEffect } from "react";
import Navbar from "./components/Navbar";
import DocumentManager from "./components/DocumentManager";
import EvaluationDashboard from "./components/EvaluationDashboard";
import ArchitectureGuide from "./components/ArchitectureGuide";
import SinglePdfQa from "./components/SinglePdfQa";
import { fetchSystemStatus } from "./services/api";

export default function App() {
  const [activeTab, setActiveTab] = useState("pdf-qa");
  const [systemStatus, setSystemStatus] = useState(null);

  const loadStatus = async () => {
    try {
      const status = await fetchSystemStatus();
      setSystemStatus(status);
    } catch (err) {
      console.warn("Backend not yet ready:", err.message);
    }
  };

  useEffect(() => {
    loadStatus();
    const interval = setInterval(loadStatus, 15000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="app-container">
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        systemStatus={systemStatus}
      />

      {activeTab === "pdf-qa" && (
        <main>
          <SinglePdfQa onShowBenchmark={() => setActiveTab("evaluation")} />
        </main>
      )}

      {activeTab === "corpus" && (
        <DocumentManager onCorpusUpdated={loadStatus} />
      )}

      {activeTab === "evaluation" && (
        <EvaluationDashboard />
      )}

      {activeTab === "architecture" && (
        <ArchitectureGuide />
      )}
    </div>
  );
}
