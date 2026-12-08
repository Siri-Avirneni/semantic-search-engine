const API_BASE_URL = `${import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"}/api`;

export async function searchEngine({
  query,
  alpha = 0.5,
  top_k = 5,
  enable_rerank = true,
  enable_feedback = true,
  candidate_pool_size = 20,
  doc_id = null
}) {
  const response = await fetch(`${API_BASE_URL}/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      alpha,
      top_k,
      enable_rerank,
      enable_feedback,
      candidate_pool_size,
      doc_id
    })
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || `Search failed with status ${response.status}`);
  }
  return response.json();
}

export async function askPdfQuestion({
  doc_id,
  question,
  category = null,
  top_k = 5,
  alpha = 0.4,
  enable_rerank = true,
  enable_feedback = true
}) {
  const response = await fetch(`${API_BASE_URL}/pdf/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      doc_id,
      question,
      category,
      top_k,
      alpha,
      enable_rerank,
      enable_feedback
    })
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || `QA failed with status ${response.status}`);
  }
  return response.json();
}

export async function fetchPdfOverview(docId) {
  const response = await fetch(`${API_BASE_URL}/pdf/${docId}/overview`);
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Failed to fetch document overview.");
  }
  return response.json();
}

export async function sendFeedback({ query, doc_id, chunk_id, feedback_type }) {
  const response = await fetch(`${API_BASE_URL}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, doc_id, chunk_id, feedback_type })
  });
  if (!response.ok) {
    throw new Error("Failed to record feedback.");
  }
  return response.json();
}

export async function fetchFeedbackStats() {
  const response = await fetch(`${API_BASE_URL}/feedback/stats`);
  if (!response.ok) throw new Error("Failed to fetch feedback stats.");
  return response.json();
}

export async function fetchDocuments() {
  const response = await fetch(`${API_BASE_URL}/documents`);
  if (!response.ok) throw new Error("Failed to fetch documents.");
  return response.json();
}

export async function uploadDocumentFile(file, customTitle = "") {
  const formData = new FormData();
  formData.append("file", file);
  if (customTitle) {
    formData.append("custom_title", customTitle);
  }
  const response = await fetch(`${API_BASE_URL}/documents/upload`, {
    method: "POST",
    body: formData
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Upload failed.");
  }
  return response.json();
}

export async function uploadDocumentBatch(files) {
  const formData = new FormData();
  Array.from(files).forEach((file) => formData.append("files", file));
  const response = await fetch(`${API_BASE_URL}/documents/upload-batch`, {
    method: "POST",
    body: formData
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || "Batch upload failed.");
  }
  return response.json();
}

export async function triggerReindex() {
  const response = await fetch(`${API_BASE_URL}/documents/index`, {
    method: "POST"
  });
  if (!response.ok) throw new Error("Reindexing failed.");
  return response.json();
}

export async function deleteDocument(doc_id) {
  const response = await fetch(`${API_BASE_URL}/documents/${doc_id}`, {
    method: "DELETE"
  });
  if (!response.ok) throw new Error("Failed to delete document.");
  return response.json();
}

export async function executeEvaluationBenchmark() {
  const response = await fetch(`${API_BASE_URL}/evaluation/run`);
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || `Evaluation run failed with status ${response.status}.`);
  }
  return response.json();
}

export async function fetchSystemStatus() {
  const response = await fetch(`${API_BASE_URL}/system/status`);
  if (!response.ok) throw new Error("System status unreachable.");
  return response.json();
}
