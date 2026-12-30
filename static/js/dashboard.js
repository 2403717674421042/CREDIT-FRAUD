/* CREDITGUARD – Dynamic Chart.js Dashboard Connected to Flask Backend API */

document.addEventListener('DOMContentLoaded', () => {
  const dashboardRoot = document.getElementById('dashboardApp');
  if (!dashboardRoot) return;

  Chart.defaults.color = '#9fb0c9';
  Chart.defaults.font.family = "'Inter', -apple-system, BlinkMacSystemFont, sans-serif";
  Chart.defaults.borderColor = 'rgba(30, 45, 74, 0.7)';

  const PALETTE = {
    blue: '#3b82f6',
    cyan: '#06b6d4',
    indigo: '#6366f1',
    emerald: '#10b981',
    amber: '#f59e0b',
    rose: '#ef4444',
    slate: '#64748b',
  };

  fetch('/api/dashboard')
    .then((res) => {
      if (!res.ok) throw new Error('Unable to load dashboard analytics data.');
      return res.json();
    })
    .then((data) => {
      renderDefaultChart(data.dataset_analytics);
      renderRiskChart(data.dataset_analytics.risk_distribution);
      renderLoanAmountChart(data.dataset_analytics.loan_amount_dist);
      renderIncomeChart(data.dataset_analytics.income_dist);
      renderIntentChart(data.dataset_analytics.loan_intent_dist);
      renderModelComparisonChart(data.models);
      renderFeatureImportanceChart(data.feature_importance_grouped);
    })
    .catch((err) => {
      console.error('Dashboard fetch failed:', err);
      const alertEl = document.getElementById('dashboardJsError');
      if (alertEl) {
        alertEl.textContent = err.message;
        alertEl.classList.remove('d-none');
      }
    });

  function renderDefaultChart(analytics) {
    const ctx = document.getElementById('defaultChart');
    if (!ctx) return;
    new Chart(ctx, {
      type: 'doughnut',
      data: {
        labels: ['Non-Default (0)', 'Default (1)'],
        datasets: [
          {
            data: [analytics.non_default_customers, analytics.default_customers],
            backgroundColor: [PALETTE.emerald, PALETTE.rose],
            borderColor: '#111b2e',
            borderWidth: 3,
            hoverOffset: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '64%',
        plugins: {
          legend: { position: 'bottom', labels: { padding: 16 } },
          tooltip: {
            callbacks: {
              label: (c) => {
                const total = analytics.total_customers || 1;
                const pct = ((c.raw / total) * 100).toFixed(1);
                return ` ${c.label}: ${c.raw.toLocaleString()} (${pct}%)`;
              },
            },
          },
        },
      },
    });
  }

  function renderRiskChart(riskDist) {
    const ctx = document.getElementById('riskChart');
    if (!ctx || !riskDist) return;
    const total = riskDist.counts.reduce((a, b) => a + b, 0) || 1;
    new Chart(ctx, {
      type: 'doughnut',
      data: {
        labels: riskDist.labels,
        datasets: [
          {
            data: riskDist.counts,
            backgroundColor: [PALETTE.emerald, PALETTE.amber, PALETTE.rose],
            borderColor: '#111b2e',
            borderWidth: 3,
            hoverOffset: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '64%',
        plugins: {
          legend: { position: 'bottom', labels: { padding: 16 } },
          tooltip: {
            callbacks: {
              label: (c) => {
                const pct = ((c.raw / total) * 100).toFixed(1);
                return ` ${c.label}: ${c.raw.toLocaleString()} (${pct}%)`;
              },
            },
          },
        },
      },
    });
  }

  function renderLoanAmountChart(dist) {
    const ctx = document.getElementById('loanAmountChart');
    if (!ctx) return;
    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: dist.labels,
        datasets: [
          {
            label: 'Borrowers',
            data: dist.counts,
            backgroundColor: 'rgba(59, 130, 246, 0.78)',
            borderColor: PALETTE.blue,
            borderWidth: 1,
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false }, ticks: { maxRotation: 35, font: { size: 10.5 } } },
          y: { beginAtZero: true },
        },
      },
    });
  }

  function renderIncomeChart(dist) {
    const ctx = document.getElementById('incomeChart');
    if (!ctx) return;
    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: dist.labels,
        datasets: [
          {
            label: 'Customers',
            data: dist.counts,
            backgroundColor: 'rgba(6, 182, 212, 0.75)',
            borderColor: PALETTE.cyan,
            borderWidth: 1,
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false }, ticks: { maxRotation: 35, font: { size: 10.5 } } },
          y: { beginAtZero: true },
        },
      },
    });
  }

  function renderIntentChart(dist) {
    const ctx = document.getElementById('intentChart');
    if (!ctx) return;
    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: dist.labels,
        datasets: [
          {
            label: 'Loan Count',
            data: dist.counts,
            backgroundColor: 'rgba(99, 102, 241, 0.78)',
            borderRadius: 6,
            yAxisID: 'y',
          },
          {
            label: 'Default Rate (%)',
            data: dist.default_rates,
            type: 'line',
            borderColor: PALETTE.amber,
            backgroundColor: PALETTE.amber,
            tension: 0.3,
            pointRadius: 4,
            yAxisID: 'y1',
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: 'bottom' } },
        scales: {
          x: { grid: { display: false }, ticks: { font: { size: 11 } } },
          y: { beginAtZero: true, position: 'left', title: { display: true, text: 'Loans' } },
          y1: {
            beginAtZero: true,
            position: 'right',
            grid: { drawOnChartArea: false },
            title: { display: true, text: 'Default Rate %' },
          },
        },
      },
    });
  }

  function renderModelComparisonChart(models) {
    const ctx = document.getElementById('modelComparisonChart');
    if (!ctx) return;
    const keys = Object.keys(models);
    const metricKeys = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc'];
    const labels = ['Accuracy', 'Precision', 'Recall (Default)', 'F1-Score', 'ROC-AUC'];
    const colors = [PALETTE.cyan, PALETTE.blue];

    new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: keys.map((k, idx) => ({
          label: models[k].name,
          data: metricKeys.map((m) => +(models[k][m] * 100).toFixed(2)),
          backgroundColor: colors[idx % colors.length],
          borderRadius: 6,
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: 'bottom' },
          tooltip: {
            callbacks: { label: (c) => ` ${c.dataset.label}: ${c.raw}%` },
          },
        },
        scales: {
          x: { grid: { display: false } },
          y: { beginAtZero: true, max: 100, ticks: { callback: (v) => `${v}%` } },
        },
      },
    });
  }

  function renderFeatureImportanceChart(items) {
    const ctx = document.getElementById('featureImportanceChart');
    if (!ctx || !items) return;
    const topItems = items.slice(0, 10);
    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: topItems.map((i) => i.label),
        datasets: [
          {
            label: 'Grouped Importance',
            data: topItems.map((i) => +(i.importance * 100).toFixed(2)),
            backgroundColor: 'rgba(59, 130, 246, 0.8)',
            borderColor: PALETTE.cyan,
            borderWidth: 1,
            borderRadius: 6,
          },
        ],
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: { label: (c) => ` Relative influence: ${c.raw}%` },
          },
        },
        scales: {
          x: { beginAtZero: true, ticks: { callback: (v) => `${v}%` } },
          y: { grid: { display: false } },
        },
      },
    });
  }
});
