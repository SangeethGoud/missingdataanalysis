const state = {
  missingChart: null,
  performanceChart: null,
  trendChart: null,
  datasetId: null,
  uploadSummary: null,
  predictions: [],
  latestData: null,
  currentPage: "overview",
  apiBase: null,
  liveTrend: [],
  autoRefreshTimer: null,
  lastUpdatedAt: null,
  isAuthenticated: false,
};

const primaryBase = window.location.origin && window.location.origin !== "null"
  ? window.location.origin
  : "http://127.0.0.1:8000";
const API_BASE_CANDIDATES = [primaryBase, "http://127.0.0.1:8000", "http://localhost:8000"];

const elements = {
  pageTitle: document.getElementById("pageTitle"),
  pageNav: document.getElementById("pageNav"),
  pages: document.querySelectorAll(".page"),
  navItems: document.querySelectorAll(".nav-item"),
  heroMetrics: document.getElementById("heroMetrics"),
  datasetSummary: document.getElementById("datasetSummary"),
  datasetSummaryText: document.getElementById("datasetSummaryText"),
  datasetDescriptionBox: document.getElementById("datasetDescriptionBox"),
  missingSummary: document.getElementById("missingSummary"),
  mechanismSummary: document.getElementById("mechanismSummary"),
  bestRunSummary: document.getElementById("bestRunSummary"),
  validationSummary: document.getElementById("validationSummary"),
  liveSummary: document.getElementById("liveSummary"),
  liveStatus: document.getElementById("liveStatus"),
  liveUpdated: document.getElementById("liveUpdated"),
  predictionsTable: document.getElementById("predictionsTable"),
  predictionsEmptyState: document.getElementById("predictionsEmptyState"),
  downloadPredictionsButton: document.getElementById("downloadPredictionsButton"),
  missingChart: document.getElementById("missingChart"),
  performanceChart: document.getElementById("performanceChart"),
  trendChart: document.getElementById("trendChart"),
  heatmapImage: document.getElementById("heatmapImage"),
  predictionImage: document.getElementById("predictionImage"),
  residualsVsPredictedImage: document.getElementById("residualsVsPredictedImage"),
  qqPlotImage: document.getElementById("qqPlotImage"),
  resultsTable: document.getElementById("resultsTable"),
  datasetFile: document.getElementById("datasetFile"),
  quickDatasetFile: document.getElementById("quickDatasetFile"),
  targetColumn: document.getElementById("targetColumn"),
  randomState: document.getElementById("randomState"),
  imputationMethod: document.getElementById("imputationMethod"),
  modelName: document.getElementById("modelName"),
  optimizeModel: document.getElementById("optimizeModel"),
  introduceMissing: document.getElementById("introduceMissing"),
  structuredMissingness: document.getElementById("structuredMissingness"),
  missingRate: document.getElementById("missingRate"),
  missingRateLabel: document.getElementById("missingRateLabel"),
  analyzeButton: document.getElementById("analyzeButton"),
  trainButton: document.getElementById("trainButton"),
  refreshButton: document.getElementById("refreshButton"),
  insightsGrid: document.getElementById("insightsGrid"),
  featureImportance: document.getElementById("featureImportance"),
  imputationRanking: document.getElementById("imputationRanking"),
  loginLink: document.getElementById("loginLink"),
  userMenu: document.getElementById("userMenu"),
  userMenuTrigger: document.getElementById("userMenuTrigger"),
  userMenuDropdown: document.getElementById("userMenuDropdown"),
  currentUserName: document.getElementById("currentUserName"),
};

const pageTitles = {
  overview: "Overview",
  experiment: "Experiment",
  insights: "Insights",
  visuals: "Visuals",
  results: "Results",
};

function getApiCandidates() {
  const set = new Set(API_BASE_CANDIDATES.filter(Boolean));
  if (state.apiBase) {
    set.delete(state.apiBase);
    return [state.apiBase, ...set];
  }
  return [...set];
}

async function fetchWithFallback(endpoint, options = {}) {
  let lastError = null;
  const candidates = getApiCandidates();

  for (const base of candidates) {
    try {
      const requestOptions = {
        credentials: "include",
        cache: "no-store",
        ...options,
        headers: {
          Accept: "application/json",
          ...(options.headers || {}),
        },
      };
      const response = await fetch(`${base}${endpoint}`, requestOptions);
      state.apiBase = base;
      return response;
    } catch (error) {
      lastError = error;
    }
  }

  throw lastError || new Error("Network request failed");
}

function setUserState(user) {
  const loggedIn = Boolean(user && user.name);
  state.isAuthenticated = loggedIn;

  if (elements.loginLink) {
    elements.loginLink.hidden = loggedIn;
  }

  if (elements.userMenu) {
    elements.userMenu.hidden = !loggedIn;
  }

  if (elements.currentUserName) {
    elements.currentUserName.textContent = loggedIn ? user.name : "User";
  }

  if (!loggedIn) {
    stopAutoRefresh();
    renderLiveStatus("Login required for live updates", "Waiting for authentication", true);
  }
}

async function loadCurrentUser() {
  try {
    const response = await fetchWithFallback("/auth/me");
    if (!response.ok) {
      setUserState(null);
      return;
    }
    const payload = await response.json();
    setUserState(payload?.user || null);
  } catch (_) {
    setUserState(null);
  }
}

function formatNumber(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "-";
  }
  return Number(value).toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

function escapeCsvValue(value) {
  const text = value === null || value === undefined ? "" : String(value);
  if (/[",\n\r]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

function renderLiveStatus(title, subtitle, warn = false) {
  if (elements.liveStatus) {
    elements.liveStatus.classList.toggle("warn", Boolean(warn));
  }
  if (elements.liveStatus?.querySelector("strong")) {
    elements.liveStatus.querySelector("strong").textContent = title;
  }
  if (elements.liveUpdated) {
    elements.liveUpdated.textContent = subtitle;
  }
}

function formatTimestamp(value) {
  if (!value) {
    return "Waiting for updates";
  }

  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "Waiting for updates";
  }

  return `Last sync ${date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}`;
}

function appendCacheBuster(url, value) {
  if (!url) {
    return "";
  }

  const separator = url.includes("?") ? "&" : "?";
  return `${url}${separator}ts=${encodeURIComponent(value)}`;
}

function summarizeCard(container, pairs) {
  if (!container) {
    return;
  }

  container.innerHTML = "";
  pairs.forEach(([label, value, warn]) => {
    const row = document.createElement("div");
    row.className = "summary-item";
    row.innerHTML = `
      <strong>${label}</strong>
      <span class="${warn ? "badge warn" : "badge"}">${value}</span>
    `;
    container.appendChild(row);
  });
}

function setPage(page) {
  const safePage = pageTitles[page] ? page : "overview";
  state.currentPage = safePage;

  elements.pages.forEach((section) => {
    section.classList.toggle("active", section.id === `page-${safePage}`);
  });

  elements.navItems.forEach((button) => {
    button.classList.toggle("active", button.dataset.page === safePage);
  });

  if (elements.pageTitle) {
    elements.pageTitle.textContent = pageTitles[safePage];
  }

  const hash = `#${safePage}`;
  if (window.location.hash !== hash) {
    history.replaceState(null, "", hash);
  }
}

function renderHeroMetrics(data) {
  const metrics = [
    ["Rows", data?.analysis?.row_count ?? "-"],
    ["Columns", data?.analysis?.column_count ?? "-"],
    ["Missing cells", data?.analysis?.missing_cells ?? "-"],
    ["Missing rate", `${formatNumber(data?.analysis?.missing_rate, 2)}%`],
  ];

  if (!elements.heroMetrics) {
    return;
  }

  elements.heroMetrics.innerHTML = "";
  metrics.forEach(([label, value]) => {
    const card = document.createElement("div");
    card.className = "metric-card";
    card.innerHTML = `<strong>${value}</strong><span>${label}</span>`;
    elements.heroMetrics.appendChild(card);
  });
}

function renderDatasetSummary(data) {
  const summary = data?.rows !== undefined ? data : data?.analysis;
  if (!summary) {
    summarizeCard(elements.datasetSummary, [["Status", "No data loaded", true]]);
    if (elements.datasetSummaryText) {
      elements.datasetSummaryText.textContent = "Upload a CSV file to generate a compact dataset summary.";
    }
    if (elements.datasetDescriptionBox) {
      elements.datasetDescriptionBox.textContent =
        "Upload or generate data to see a full description of columns, target meaning, and missingness context.";
    }
    return;
  }

  if (summary.rows !== undefined) {
    summarizeCard(elements.datasetSummary, [
      ["Rows", summary.rows],
      ["Columns", summary.columns],
      ["Target", summary.target],
      ["Missing values", summary.missing_total],
      ["Missing %", `${formatNumber(summary.missing_percent, 2)}%`],
      ["Most missing", summary.most_missing_column],
    ]);
    if (elements.datasetSummaryText) {
      elements.datasetSummaryText.textContent = summary.summary_text || "";
    }
    if (elements.datasetDescriptionBox) {
      const targetMeaning = `The target '${summary.target}' is the value predicted by the regression model.`;
      const missingMeaning = summary.missing_total > 0
        ? `Missing values (${summary.missing_percent}%) are imputed before training.`
        : "No missing values were detected in this dataset.";
      elements.datasetDescriptionBox.textContent =
        summary.dataset_description
        || `${targetMeaning} Dataset includes ${summary.rows} rows and ${summary.columns} columns. ${missingMeaning}`;
    }
    return;
  }

  summarizeCard(elements.datasetSummary, [
    ["Rows", summary.row_count],
    ["Columns", summary.column_count],
    ["Missing cells", summary.missing_cells],
    ["Missing rate", `${summary.missing_rate}%`],
  ]);

  if (elements.datasetSummaryText) {
    elements.datasetSummaryText.textContent =
      `This dataset contains ${summary.row_count} rows and ${summary.column_count} columns. Missing cells: ${summary.missing_cells}.`;
  }
  if (elements.datasetDescriptionBox) {
    elements.datasetDescriptionBox.textContent =
      `This benchmark dataset includes ${summary.column_count - 1} feature columns and one target column used for prediction. Missingness is analyzed before imputation and model training.`;
  }
}

function renderMissingSummary(data) {
  const pattern = data?.analysis?.pattern_summary || {};
  summarizeCard(elements.missingSummary, [
    ["Pattern", pattern.pattern || "-", pattern.pattern === "structured"],
    ["Avg correlation", formatNumber(pattern.average_missing_correlation, 4)],
    ["Max correlation", formatNumber(pattern.max_missing_correlation, 4)],
    ["Interpretation", pattern.interpretation || "-", true],
  ]);
}

function renderMechanismSummary(data) {
  const mechanism = data?.analysis?.mechanism || "unknown";
  const description = data?.analysis?.mechanism_description || "Analyzing missingness mechanism...";
  summarizeCard(elements.mechanismSummary, [
    ["Mechanism", mechanism],
    ["Description", description, true],
  ]);
}

function renderBestRun(data) {
  const run = data?.best_run;
  if (!run) {
    summarizeCard(elements.bestRunSummary, [["Status", "No optimized run available", true]]);
    return;
  }

  summarizeCard(elements.bestRunSummary, [
    ["Imputation", run.imputation_method || run.imputation || "-"],
    ["Model", run.model_name || "-"],
    ["MSE", formatNumber(run.mse, 4)],
    ["R2", formatNumber(run.r2, 4)],
    ["Optimization", run.optimized ? "Bayesian tuned" : "Baseline"],
  ]);
}

function renderValidationSummary(data) {
  if (!elements.validationSummary) {
    return;
  }

  const run = data?.best_run;
  if (!run) {
    summarizeCard(elements.validationSummary, [["Status", "No validation data available", true]]);
    return;
  }

  summarizeCard(elements.validationSummary, [
    ["Validation MSE", formatNumber(run.val_mse, 4)],
    ["Validation R2", formatNumber(run.val_r2, 4)],
    ["Test MSE", formatNumber(run.mse, 4), true],
    ["Test R2", formatNumber(run.r2, 4)],
  ]);
}

function renderLiveSummary(data) {
  const run = data?.best_run;
  const trendCount = Array.isArray(state.liveTrend) ? state.liveTrend.length : 0;

  if (!run) {
    summarizeCard(elements.liveSummary, [
      ["Polling", state.autoRefreshTimer ? "Active" : "Idle", !state.autoRefreshTimer],
      ["Trend points", trendCount],
      ["Last sync", formatTimestamp(state.lastUpdatedAt), true],
    ]);
    return;
  }

  summarizeCard(elements.liveSummary, [
    ["Polling", state.autoRefreshTimer ? "Active" : "Idle", !state.autoRefreshTimer],
    ["Latest model", run.model_name || "-"],
    ["Latest MSE", formatNumber(run.mse, 4)],
    ["Trend points", trendCount],
  ]);
}

function renderPredictions(data) {
  const predictions = Array.isArray(data?.predictions) ? data.predictions : [];
  state.predictions = predictions;

  if (elements.predictionsTable) {
    if (predictions.length === 0) {
      elements.predictionsTable.innerHTML = "";
    } else {
      const errors = predictions.map((row) => Math.abs(Number(row.Error ?? row.error ?? 0)));
      const maxError = errors.length ? Math.max(...errors) : 0;
      const threshold = maxError > 0 ? maxError * 0.75 : Number.POSITIVE_INFINITY;

      elements.predictionsTable.innerHTML = predictions
        .map((row) => {
          const actual = Number(row.Actual ?? row.actual ?? 0);
          const predicted = Number(row.Predicted ?? row.predicted ?? 0);
          const absError = Number(row.AbsError ?? row.abs_error ?? Math.abs(row.Error ?? row.error ?? actual - predicted));
          const highlight = Math.abs(absError) >= threshold && threshold !== Number.POSITIVE_INFINITY;
          return `
            <tr class="${highlight ? "prediction-row-error" : ""}">
              <td>${actual.toFixed(2)}</td>
              <td>${predicted.toFixed(2)}</td>
              <td>${absError.toFixed(2)}</td>
            </tr>
          `;
        })
        .join("");
    }
  }

  if (elements.predictionsEmptyState) {
    elements.predictionsEmptyState.textContent =
      predictions.length > 0 ? `${predictions.length} prediction rows generated.` : "Train a model to generate prediction results.";
  }

  if (elements.downloadPredictionsButton) {
    elements.downloadPredictionsButton.disabled = predictions.length === 0;
  }
}

function renderInsights(data) {
  const insights = data?.insights || {};
  if (!elements.insightsGrid) {
    return;
  }

  if (!insights || Object.keys(insights).length === 0) {
    elements.insightsGrid.innerHTML = "<div class='insight-item'><p>Run analysis to generate automated insights.</p></div>";
    return;
  }

  elements.insightsGrid.innerHTML = "";
  Object.entries(insights).forEach(([key, text]) => {
    const label = key.replace(/_/g, " ").replace(/insight/i, "").trim() || "Insight";
    const item = document.createElement("div");
    item.className = "insight-item";
    item.innerHTML = `
      <strong>${label}</strong>
      <p>${text}</p>
    `;
    elements.insightsGrid.appendChild(item);
  });
}

function renderFeatureImportance(data) {
  const importance = data?.feature_importance || {};
  if (!elements.featureImportance) {
    return;
  }

  if (!importance.features || importance.features.length === 0) {
    elements.featureImportance.innerHTML = "<div class='summary-item'><span>Not available for this model</span></div>";
    return;
  }

  elements.featureImportance.innerHTML = "";
  importance.features.slice(0, 5).forEach((feat, idx) => {
    const row = document.createElement("div");
    row.className = "summary-item";
    row.innerHTML = `
      <strong>${idx + 1}. ${feat.name}</strong>
      <span class="badge">${formatNumber(feat.importance_pct ?? feat.importance, 2)}${feat.importance_pct !== undefined ? "%" : ""}</span>
    `;
    elements.featureImportance.appendChild(row);
  });
}

function renderImputationRanking(data) {
  const ranking = Array.isArray(data?.imputation_ranking) ? data.imputation_ranking : [];
  if (!elements.imputationRanking) {
    return;
  }

  const fallbackRanking = [];
  if (ranking.length === 0 && Array.isArray(data?.results_table)) {
    const bestByMethod = new Map();

    data.results_table.forEach((row) => {
      const method = row.imputation_method || "unknown";
      const mse = Number(row.mse);
      if (!Number.isFinite(mse)) {
        return;
      }

      const current = bestByMethod.get(method);
      if (!current || mse < current.mse) {
        bestByMethod.set(method, { method, mse });
      }
    });

    fallbackRanking.push(...Array.from(bestByMethod.values()).sort((left, right) => left.mse - right.mse));
  }

  const rows = ranking.length > 0 ? ranking : fallbackRanking;

  if (rows.length === 0) {
    elements.imputationRanking.innerHTML = "<div class='summary-item'><span>Ranking appears after training</span></div>";
    return;
  }

  elements.imputationRanking.innerHTML = "";
  rows.slice(0, 4).forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "summary-item";
    row.innerHTML = `
      <strong>#${idx + 1}: ${item.method || "unknown"}</strong>
      <span class="badge">MSE: ${formatNumber(item.mse, 3)}</span>
    `;
    elements.imputationRanking.appendChild(row);
  });
}

function renderMissingChart(data) {
  if (!elements.missingChart) {
    return;
  }

  const columns = data?.analysis?.column_summary || [];
  const filtered = columns.filter((item) => item.column !== "target");
  const labels = filtered.map((item) => item.column);
  const values = filtered.map((item) => item.missing_percentage ?? 0);

  if (state.missingChart) {
    state.missingChart.destroy();
  }

  state.missingChart = new Chart(elements.missingChart, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Missing %",
          data: values,
          borderWidth: 0,
          backgroundColor: "rgba(31, 143, 95, 0.86)",
          borderRadius: 10,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
      },
      scales: {
        x: { ticks: { color: "#2f3d2d" }, grid: { color: "rgba(47,61,45,0.12)" } },
        y: {
          beginAtZero: true,
          ticks: { color: "#2f3d2d" },
          grid: { color: "rgba(47,61,45,0.12)" },
        },
      },
    },
  });
}

function renderPerformanceChart(data) {
  if (!elements.performanceChart) {
    return;
  }

  const rows = data?.results_table || [];
  const sorted = [...rows].sort((left, right) => left.mse - right.mse);
  const labels = sorted.map((row) => `${row.imputation_method} | ${row.model_name} | ${row.optimized ? "opt" : "base"}`);
  const values = sorted.map((row) => row.mse);

  if (state.performanceChart) {
    state.performanceChart.destroy();
  }

  state.performanceChart = new Chart(elements.performanceChart, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "MSE",
          data: values,
          borderWidth: 0,
          backgroundColor: "rgba(221, 107, 54, 0.86)",
          borderRadius: 10,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
      },
      scales: {
        x: { ticks: { color: "#2f3d2d" }, grid: { color: "rgba(47,61,45,0.12)" } },
        y: {
          beginAtZero: true,
          ticks: { color: "#2f3d2d" },
          grid: { color: "rgba(47,61,45,0.12)" },
        },
      },
    },
  });
}

function renderTrendChart(trendPayload) {
  if (!elements.trendChart) {
    return;
  }

  const points = Array.isArray(trendPayload?.points) ? trendPayload.points : [];
  state.liveTrend = points;

  if (state.trendChart) {
    state.trendChart.destroy();
  }

  const labels = points.map((point, index) => {
    const createdAt = point.created_at ? new Date(point.created_at) : null;
    if (createdAt && !Number.isNaN(createdAt.getTime())) {
      return createdAt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    }
    return `Run ${index + 1}`;
  });

  const values = points.map((point) => Number(point.mse ?? null));
  const borderColors = points.map((point) => point.optimized ? "#1f8f5f" : "#dd6b36");

  state.trendChart = new Chart(elements.trendChart, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Best MSE over time",
          data: values,
          borderColor: "#1f8f5f",
          backgroundColor: "rgba(31, 143, 95, 0.16)",
          pointBackgroundColor: borderColors,
          pointBorderColor: borderColors,
          pointRadius: 4,
          pointHoverRadius: 5,
          tension: 0.25,
          fill: true,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
      },
      scales: {
        x: { ticks: { color: "#2f3d2d" }, grid: { color: "rgba(47,61,45,0.12)" } },
        y: {
          beginAtZero: true,
          ticks: { color: "#2f3d2d" },
          grid: { color: "rgba(47,61,45,0.12)" },
        },
      },
    },
  });
}

function renderArtifactImages(data) {
  const artifacts = data?.artifacts || {};
  const cacheKey = state.lastUpdatedAt || Date.now();

  if (artifacts.missingness_heatmap && elements.heatmapImage) {
    elements.heatmapImage.src = appendCacheBuster(artifacts.missingness_heatmap, cacheKey);
  }
  if (artifacts.actual_vs_predicted && elements.predictionImage) {
    elements.predictionImage.src = appendCacheBuster(artifacts.actual_vs_predicted, cacheKey);
  }
  if (artifacts.residuals_vs_predicted && elements.residualsVsPredictedImage) {
    elements.residualsVsPredictedImage.src = appendCacheBuster(artifacts.residuals_vs_predicted, cacheKey);
  }
  if (artifacts.qq_plot && elements.qqPlotImage) {
    elements.qqPlotImage.src = appendCacheBuster(artifacts.qq_plot, cacheKey);
  }
}

function renderResultsTable(data) {
  const rows = Array.isArray(data?.results_table)
    ? [...data.results_table].sort((left, right) => Number(left.mse ?? Infinity) - Number(right.mse ?? Infinity))
    : [];
  if (!elements.resultsTable) {
    return;
  }

  elements.resultsTable.innerHTML = "";
  rows.forEach((row, index) => {
    const tr = document.createElement("tr");
    if (index === 0) {
      tr.classList.add("results-row-best");
    }
    tr.innerHTML = `
      <td>${row.imputation_method || "-"}</td>
      <td>${row.model_name || "-"}</td>
      <td>${row.optimized ? "Optimized" : "Baseline"}</td>
      <td>${formatNumber(row.mse, 5)}</td>
      <td>${formatNumber(row.rmse, 5)}</td>
      <td>${formatNumber(row.r2, 5)}</td>
      <td>${row.train_rows || "-"} / ${row.test_rows || "-"}</td>
    `;
    elements.resultsTable.appendChild(tr);
  });
}

function downloadPredictionsCsv() {
  const triggerDownload = (content, filename, mimeType) => {
    const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
    const link = document.createElement("a");
    const url = URL.createObjectURL(blob);
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  if (state.predictions.length) {
    const header = ["Actual", "Predicted", "AbsError"];
    const rows = state.predictions.map((row) => [
      Number(row.Actual ?? row.actual ?? 0).toFixed(4),
      Number(row.Predicted ?? row.predicted ?? 0).toFixed(4),
      Number(row.AbsError ?? row.abs_error ?? Math.abs(row.Error ?? row.error ?? 0)).toFixed(4),
    ]);
    const csvLines = [header, ...rows].map((row) => row.map(escapeCsvValue).join(",")).join("\n");
    triggerDownload(csvLines, "predictions_output.csv", "text/csv;charset=utf-8;");
    return;
  }

  const artifactUrl = state.latestData?.artifacts?.predictions_csv;
  if (artifactUrl) {
    fetchWithFallback(artifactUrl)
      .then((response) => {
        if (!response.ok) {
          throw new Error("Unable to download predictions CSV.");
        }
        return response.blob();
      })
      .then((blob) => triggerDownload(blob, "predictions_output.csv", "text/csv;charset=utf-8;"))
      .catch((error) => {
        alert(error.message);
      });
    return;
  }

  alert("No predictions are available yet.");
}

function updateDashboard(data, extras = {}) {
  state.latestData = data || null;
  if (data?.dataset_id) {
    state.datasetId = data.dataset_id;
  }
  state.lastUpdatedAt = new Date().toISOString();

  renderHeroMetrics(data);
  renderDatasetSummary(data);
  renderMissingSummary(data);
  renderMechanismSummary(data);
  renderBestRun(data);
  renderValidationSummary(data);
  renderLiveSummary(data);
  renderPredictions(data);
  renderInsights(data);
  renderFeatureImportance(data);
  renderImputationRanking(data);
  renderMissingChart(data);
  renderPerformanceChart(data);
  renderTrendChart(extras.trendData || { points: state.liveTrend });
  renderArtifactImages(data);
  renderResultsTable(data);
  renderLiveStatus(
    state.autoRefreshTimer ? "Live sync active" : "Manual sync mode",
    formatTimestamp(state.lastUpdatedAt),
    false,
  );
}

function resolveSelectedFile() {
  const experimentFile = elements.datasetFile?.files?.[0];
  const quickFile = elements.quickDatasetFile?.files?.[0];
  return experimentFile || quickFile || null;
}

function buildFormData() {
  const formData = new FormData();
  const file = resolveSelectedFile();

  if (file) {
    formData.append("file", file);
  }
  if (state.datasetId) {
    formData.append("dataset_id", state.datasetId);
  }

  const summaryTarget = state.uploadSummary?.target;
  const inputTarget = elements.targetColumn?.value || "target";
  const selectedTarget = summaryTarget && summaryTarget !== "target" ? summaryTarget : inputTarget;
  formData.append("target_column", selectedTarget);
  formData.append("missing_rate", elements.missingRate?.value || "0.15");
  formData.append("random_state", elements.randomState?.value || "42");
  formData.append("sample_size", "600");
  formData.append("feature_count", "8");
  formData.append("structured_missingness", elements.structuredMissingness?.checked ? "true" : "false");
  formData.append("introduce_missing", elements.introduceMissing?.checked ? "true" : "false");
  formData.append("imputation_method", elements.imputationMethod?.value || "mean");
  formData.append("model_name", elements.modelName?.value || "ridge");
  formData.append("optimize", elements.optimizeModel?.checked ? "true" : "false");
  formData.append("n_trials", elements.modelName?.value === "random_forest" ? "20" : "30");
  return formData;
}

function buildDataSummaryFormData() {
  const formData = new FormData();
  const file = resolveSelectedFile();

  if (!file) {
    return null;
  }

  formData.append("file", file);
  return formData;
}

async function callEndpoint(endpoint) {
  const response = await fetchWithFallback(endpoint, {
    method: "POST",
    body: buildFormData(),
  });

  if (!response.ok) {
    const raw = await response.text();
    let detail = "Unexpected request failure";

    if (raw) {
      try {
        const error = JSON.parse(raw);
        detail = error?.detail || detail;
      } catch (_) {
        detail = raw.slice(0, 200);
      }
    }

    throw new Error(detail);
  }

  return response.json();
}

async function runSelectedExperiment() {
  const endpoint = elements.optimizeModel?.checked ? "/optimize" : "/train";
  const data = await callEndpoint(endpoint);
  const trendData = await fetchTrendData();
  updateDashboard(data, { trendData });
  setPage("insights");
}

async function loadDefaultResults() {
  const response = await fetchWithFallback("/results");
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: "Unable to load default benchmark" }));
    throw new Error(error.detail || "Unable to load default benchmark");
  }

  const data = await response.json();
  const trendData = await fetchTrendData();
  updateDashboard(data, { trendData });
}

async function fetchTrendData() {
  try {
    const response = await fetchWithFallback("/performance-trend?limit=25");
    if (!response.ok) {
      return { points: [] };
    }
    return response.json();
  } catch (_) {
    return { points: [] };
  }
}

async function pollLatestResults() {
  if (!state.isAuthenticated) {
    return;
  }

  try {
    const [resultsResponse, trendData] = await Promise.all([
      fetchWithFallback("/results"),
      fetchTrendData(),
    ]);

    if (resultsResponse.status === 401) {
      setUserState(null);
      return;
    }

    if (!resultsResponse.ok) {
      throw new Error("Live refresh failed");
    }

    const data = await resultsResponse.json();
    updateDashboard(data, { trendData });
  } catch (error) {
    renderLiveStatus("Live sync paused", error.message || "Unable to reach API", true);
  }
}

function startAutoRefresh() {
  if (!state.isAuthenticated || state.autoRefreshTimer) {
    return;
  }

  state.autoRefreshTimer = window.setInterval(() => {
    pollLatestResults();
  }, 10000);
  renderLiveStatus("Live sync active", formatTimestamp(state.lastUpdatedAt), false);
}

function stopAutoRefresh() {
  if (!state.autoRefreshTimer) {
    return;
  }

  window.clearInterval(state.autoRefreshTimer);
  state.autoRefreshTimer = null;
}

async function loadDatasetSummary() {
  const formData = buildDataSummaryFormData();
  if (!formData) {
    renderDatasetSummary(null);
    return;
  }

  const response = await fetchWithFallback("/upload", {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: "Unexpected request failure" }));
    throw new Error(error.detail || "Unexpected request failure");
  }

  const summary = await response.json();
  state.uploadSummary = summary || null;
  if (summary?.dataset_id) {
    state.datasetId = summary.dataset_id;
  }
  if (summary?.target && elements.targetColumn) {
    elements.targetColumn.value = summary.target;
  }
  renderDatasetSummary(summary);
}

function bindEvents() {
  if (elements.pageNav) {
    elements.pageNav.addEventListener("click", (event) => {
      const button = event.target.closest(".nav-item");
      if (!button) {
        return;
      }
      setPage(button.dataset.page);
    });
  }

  if (elements.userMenuTrigger && elements.userMenuDropdown) {
    elements.userMenuTrigger.addEventListener("click", () => {
      elements.userMenuDropdown.classList.toggle("open");
    });

    document.addEventListener("click", (event) => {
      if (!elements.userMenu.contains(event.target)) {
        elements.userMenuDropdown.classList.remove("open");
      }
    });
  }

  if (elements.missingRate && elements.missingRateLabel) {
    elements.missingRate.addEventListener("input", () => {
      elements.missingRateLabel.textContent = Number(elements.missingRate.value).toFixed(2);
    });
  }

  if (elements.datasetFile) {
    elements.datasetFile.addEventListener("change", async () => {
      if (!elements.datasetFile.files.length) {
        renderDatasetSummary(null);
        return;
      }

      try {
        if (elements.datasetSummaryText) {
          elements.datasetSummaryText.textContent = "Generating dataset summary...";
        }
        await loadDatasetSummary();
        try {
          await runSelectedExperiment();
        } catch (error) {
          alert(`Upload succeeded, but training failed: ${error.message}`);
          setPage("overview");
        }
      } catch (error) {
        alert(`Upload failed: ${error.message}`);
        renderDatasetSummary(null);
      }
    });
  }

  if (elements.quickDatasetFile) {
    elements.quickDatasetFile.addEventListener("change", async () => {
      if (!elements.quickDatasetFile.files.length) {
        return;
      }

      try {
        if (elements.datasetSummaryText) {
          elements.datasetSummaryText.textContent = "Generating dataset summary...";
        }
        await loadDatasetSummary();
        try {
          await runSelectedExperiment();
        } catch (error) {
          alert(`Upload succeeded, but training failed: ${error.message}`);
          setPage("overview");
        }
      } catch (error) {
        alert(`Upload failed: ${error.message}`);
        renderDatasetSummary(null);
      }
    });
  }

  if (elements.analyzeButton) {
    elements.analyzeButton.addEventListener("click", async () => {
      elements.analyzeButton.disabled = true;
      elements.analyzeButton.textContent = "Analyzing... (this may take ~10s)";
      try {
        const data = await callEndpoint("/analyze");
        updateDashboard(data);
        setPage("insights");
      } catch (error) {
        alert(`Analysis failed: ${error.message}`);
      } finally {
        elements.analyzeButton.disabled = false;
        elements.analyzeButton.textContent = "Analyze Missingness";
      }
    });
  }

  if (elements.trainButton) {
    elements.trainButton.addEventListener("click", async () => {
      elements.trainButton.disabled = true;
      elements.trainButton.textContent = elements.optimizeModel?.checked
        ? "Optimizing... (this may take ~30s)"
        : "Training...";
      try {
        await runSelectedExperiment();
        setPage("results");
      } catch (error) {
        alert(`Training failed: ${error.message}`);
      } finally {
        elements.trainButton.disabled = false;
        elements.trainButton.textContent = "Train / Optimize";
      }
    });
  }

  if (elements.refreshButton) {
    elements.refreshButton.addEventListener("click", async () => {
      elements.refreshButton.disabled = true;
      elements.refreshButton.textContent = "Refreshing... (first load ~20s)";
      try {
        await loadDefaultResults();
        startAutoRefresh();
        setPage("overview");
      } catch (error) {
        alert(`Refresh failed: ${error.message}`);
      } finally {
        elements.refreshButton.disabled = false;
        elements.refreshButton.textContent = "Refresh Default Benchmark";
      }
    });
  }

  if (elements.downloadPredictionsButton) {
    elements.downloadPredictionsButton.addEventListener("click", downloadPredictionsCsv);
  }
}

(async function init() {
  if (elements.missingRateLabel && elements.missingRate) {
    elements.missingRateLabel.textContent = Number(elements.missingRate.value).toFixed(2);
  }

  const initialPage = window.location.hash.replace("#", "");
  setPage(initialPage || "overview");
  bindEvents();
  await loadCurrentUser();

  try {
    await loadDefaultResults();
    startAutoRefresh();
  } catch (error) {
    const message = error?.message === "Failed to fetch"
      ? "Could not connect to API. Ensure backend is running at http://127.0.0.1:8000 and refresh this page."
      : error.message;
    document.body.insertAdjacentHTML("afterbegin", `<div style="padding: 16px; color: #b24a28; text-align: center;">${message}</div>`);
  }
})();
