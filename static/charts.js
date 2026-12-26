// Shared chart settings, so every page looks the same.
const COLORS = { main: "#3fc7a8", other: "#f09a56", limit: "#ff8a7a", quiet: "#4a6670" };
const HOURS = Array.from({ length: 24 }, (_, hour) => `${String(hour).padStart(2, "0")}:00`);
const percent = (value) => `${Math.round(value * 100)}%`;

if (window.Chart) {
  Chart.defaults.color = "#a9bcc1";
  Chart.defaults.borderColor = "#24404a";
  Chart.defaults.font.family = "Segoe UI, system-ui, sans-serif";
  Chart.defaults.font.size = 13;
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.interaction = { mode: "index", intersect: false };
  Chart.defaults.elements.point.radius = 0;
  Chart.defaults.elements.line.borderWidth = 2;
  Chart.defaults.plugins.legend.align = "start";
  Chart.defaults.plugins.legend.labels.boxHeight = 2;
}

const line = (label, data, color, extra = {}) =>
  ({ label, data, borderColor: color, backgroundColor: color, ...extra });

const capacityLine = (count) =>
  line("Capacity", Array(count).fill(1), COLORS.limit, { borderDash: [6, 5], borderWidth: 1.5 });

function loadChart(id, labels, datasets, y = {}) {
  return new Chart(document.getElementById(id), {
    type: "line",
    data: { labels, datasets },
    options: {
      scales: {
        x: { grid: { display: false }, ticks: { maxTicksLimit: 12, maxRotation: 0 } },
        y: { ticks: { callback: percent }, title: { display: true, text: "Share of transformer capacity" }, ...y },
      },
      plugins: { tooltip: { callbacks: { label: (item) => `${item.dataset.label}: ${percent(item.parsed.y)}` } } },
    },
  });
}

function barChart(id, labels, data, colors, format, horizontal = false) {
  const value = { beginAtZero: true, ticks: { callback: format } };
  const category = { grid: { display: false } };
  return new Chart(document.getElementById(id), {
    type: "bar",
    data: { labels, datasets: [{ data, backgroundColor: colors, borderRadius: 4, maxBarThickness: 34 }] },
    options: {
      indexAxis: horizontal ? "y" : "x",
      scales: horizontal ? { x: value, y: category } : { x: category, y: value },
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (item) => format(horizontal ? item.parsed.x : item.parsed.y) } },
      },
    },
  });
}
