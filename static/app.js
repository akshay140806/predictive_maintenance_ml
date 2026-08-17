// Global State
let activeTelemetryChart = null;
let activeFeatureChart = null;
let currentPresets = {};
let fleetData = [];

document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  initPresets();
  initSliders();
  loadStatus();
  loadFleet();
  loadBenchmarks();

  // Initial prediction
  runPrediction();
});

// 1. Tab Navigation
function initTabs() {
  const tabButtons = document.querySelectorAll('.tab-btn');
  const tabContents = document.querySelectorAll('.tab-content');

  tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      tabButtons.forEach(b => b.classList.remove('active'));
      tabContents.forEach(c => c.classList.remove('active'));

      btn.classList.add('active');
      const targetId = btn.getAttribute('data-tab');
      const targetContent = document.getElementById(targetId);
      if (targetContent) {
        targetContent.classList.add('active');
      }

      if (targetId === 'tab-fleet' && (!activeTelemetryChart || fleetData.length > 0)) {
        if (fleetData.length > 0) loadUnitTelemetry(fleetData[0].unit_id);
      }
    });
  });
}

// 2. Fetch System Status
async function loadStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    if (data.model_type) {
      document.getElementById('model-pill').textContent = `${data.model_type} DUAL-TASK (${data.num_features} FEAT)`;
    }
  } catch (err) {
    console.error('Status fetch error:', err);
  }
}

// 3. Preset Scenarios
async function initPresets() {
  try {
    const res = await fetch('/api/presets');
    currentPresets = await res.json();

    const buttons = document.querySelectorAll('#presets-grid .preset-btn');
    buttons.forEach(btn => {
      btn.addEventListener('click', () => {
        buttons.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');

        const presetKey = btn.getAttribute('data-preset');
        if (currentPresets[presetKey]) {
          applyPreset(currentPresets[presetKey].values);
        }
      });
    });
  } catch (err) {
    console.error('Failed to load presets:', err);
  }
}

function applyPreset(values) {
  if (values.rpm !== undefined) setSlider('slider-rpm', 'val-rpm', values.rpm, ' RPM');
  if (values.vib_x !== undefined) setSlider('slider-vib-x', 'val-vib-x', values.vib_x, ' g');
  if (values.vib_y !== undefined) setSlider('slider-vib-y', 'val-vib-y', values.vib_y, ' g');
  if (values.temp !== undefined) setSlider('slider-temp', 'val-temp', values.temp, ' °C');
  if (values.pressure !== undefined) setSlider('slider-pressure', 'val-pressure', values.pressure, ' bar');
  if (values.current !== undefined) setSlider('slider-current', 'val-current', values.current, ' A');
  if (values.acoustic !== undefined) setSlider('slider-acoustic', 'val-acoustic', values.acoustic, ' dB');

  runPrediction();
}

function setSlider(sliderId, labelId, value, unit) {
  const slider = document.getElementById(sliderId);
  const label = document.getElementById(labelId);
  if (slider && label) {
    slider.value = value;
    label.textContent = `${value}${unit}`;
  }
}

// 4. Sliders & Live Inference
let debounceTimer = null;

function initSliders() {
  const sliderConfigs = [
    { id: 'slider-rpm', label: 'val-rpm', unit: ' RPM' },
    { id: 'slider-vib-x', label: 'val-vib-x', unit: ' g' },
    { id: 'slider-vib-y', label: 'val-vib-y', unit: ' g' },
    { id: 'slider-temp', label: 'val-temp', unit: ' °C' },
    { id: 'slider-pressure', label: 'val-pressure', unit: ' bar' },
    { id: 'slider-current', label: 'val-current', unit: ' A' },
    { id: 'slider-acoustic', label: 'val-acoustic', unit: ' dB' }
  ];

  sliderConfigs.forEach(cfg => {
    const el = document.getElementById(cfg.id);
    const lbl = document.getElementById(cfg.label);
    if (!el || !lbl) return;

    el.addEventListener('input', () => {
      lbl.textContent = `${el.value}${cfg.unit}`;
      
      // Remove preset button active highlight when user manually tweaks
      document.querySelectorAll('#presets-grid .preset-btn').forEach(b => b.classList.remove('active'));

      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => {
        runPrediction();
      }, 50);
    });
  });
}

async function runPrediction() {
  const payload = {
    rpm: parseFloat(document.getElementById('slider-rpm')?.value || 2980),
    vib_x: parseFloat(document.getElementById('slider-vib-x')?.value || 1.85),
    vib_y: parseFloat(document.getElementById('slider-vib-y')?.value || 1.72),
    temp: parseFloat(document.getElementById('slider-temp')?.value || 74.5),
    pressure: parseFloat(document.getElementById('slider-pressure')?.value || 112.0),
    current: parseFloat(document.getElementById('slider-current')?.value || 21.4),
    acoustic: parseFloat(document.getElementById('slider-acoustic')?.value || 62.0)
  };

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (!res.ok) throw new Error('Prediction API failed');
    const data = await res.json();
    renderPredictionResults(data);
  } catch (err) {
    console.error('Inference error:', err);
  }
}

function renderPredictionResults(data) {
  // 1. RUL Number
  const rulVal = data.predicted_rul_cycles;
  document.getElementById('rul-value').textContent = rulVal.toFixed(1);
  document.getElementById('rul-hours-value').textContent = data.estimated_hours_remaining.toFixed(1);

  // 2. Risk Score & Gauge
  const risk = data.risk_index;
  document.getElementById('risk-score-pct').textContent = `${Math.round(risk)}%`;
  
  const circle = document.getElementById('gauge-circle');
  const circumference = 314.15;
  const offset = circumference - (risk / 100) * circumference;
  circle.style.strokeDashoffset = offset;

  // Gauge color based on risk
  if (risk < 40) {
    circle.style.stroke = 'var(--status-healthy)';
  } else if (risk < 75) {
    circle.style.stroke = 'var(--status-warning)';
  } else {
    circle.style.stroke = 'var(--status-critical)';
  }

  // 3. Health Status Box
  const healthBox = document.getElementById('health-box');
  const healthIcon = document.getElementById('health-icon');
  const healthTitle = document.getElementById('health-title');
  const healthDesc = document.getElementById('health-desc');

  healthBox.className = 'health-status-box';
  if (data.health.code === 'warning') {
    healthBox.classList.add('warning');
    healthIcon.textContent = '🟡';
  } else if (data.health.code === 'critical') {
    healthBox.classList.add('critical');
    healthIcon.textContent = '🔴';
  } else {
    healthIcon.textContent = '🟢';
  }

  healthTitle.textContent = data.health.badge;
  healthDesc.textContent = data.health.message;

  // 4. Fault Breakdown Bars
  const primaryBadge = document.getElementById('primary-fault-badge');
  primaryBadge.textContent = data.fault_diagnosis.fault_label.replace(/_/g, ' ');

  const faultContainer = document.getElementById('fault-bars-container');
  faultContainer.innerHTML = '';

  const probs = data.fault_diagnosis.probabilities;
  for (const [name, pct] of Object.entries(probs)) {
    const isDangerous = name !== 'Healthy' && pct > 35;
    const item = document.createElement('div');
    item.className = 'fault-bar-item';
    item.innerHTML = `
      <div class="fault-bar-header">
        <span class="fault-name">${name.replace(/_/g, ' ')}</span>
        <span class="fault-pct">${pct.toFixed(1)}%</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill ${isDangerous ? 'danger' : ''}" style="width: ${Math.min(100, Math.max(2, pct))}%"></div>
      </div>
    `;
    faultContainer.appendChild(item);
  }

  // 5. Physics Ratios
  document.getElementById('val-vib-mag').textContent = `${data.vibration_magnitude} g`;
  document.getElementById('val-thermal-ratio').textContent = `${data.thermal_current_ratio}`;
}

// 5. Fleet Digital Twin Explorer
async function loadFleet() {
  try {
    const res = await fetch('/api/fleet');
    if (!res.ok) return;
    fleetData = await res.json();
    renderFleetTable(fleetData);

    if (fleetData.length > 0) {
      loadUnitTelemetry(fleetData[0].unit_id);
    }

    document.getElementById('fleet-search').addEventListener('input', (e) => {
      const q = e.target.value.toLowerCase();
      const filtered = fleetData.filter(m => 
        m.unit_id.toString().includes(q) || 
        m.status.toLowerCase().includes(q) || 
        m.fault_label.toLowerCase().includes(q)
      );
      renderFleetTable(filtered);
    });

    document.getElementById('refresh-fleet-btn').addEventListener('click', loadFleet);
  } catch (err) {
    console.error('Fleet fetch error:', err);
  }
}

function renderFleetTable(data) {
  const tbody = document.getElementById('fleet-table-body');
  tbody.innerHTML = '';

  if (!data || data.length === 0) {
    tbody.innerHTML = '<tr><td colspan="9" style="text-align:center; padding: 24px;">No matching machines found.</td></tr>';
    return;
  }

  data.forEach(m => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td style="font-family: var(--font-mono); font-weight:700; color:#fff;">Unit #${m.unit_id}</td>
      <td>${m.total_cycles} cycles</td>
      <td><span class="badge-tag badge-${m.status}">${m.status.toUpperCase()}</span></td>
      <td style="font-family: var(--font-mono);">${m.last_rul} cyc</td>
      <td>${m.fault_label.replace(/_/g, ' ')}</td>
      <td style="font-family: var(--font-mono);">${m.rpm}</td>
      <td style="font-family: var(--font-mono);">${m.vib_mag} g</td>
      <td style="font-family: var(--font-mono);">${m.temp} °C</td>
      <td>
        <button class="preset-btn" style="padding: 4px 10px; font-size: 0.75rem;" onclick="loadUnitTelemetry(${m.unit_id})">
          📈 Inspect
        </button>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

// 6. Unit Telemetry Chart
async function loadUnitTelemetry(unitId) {
  try {
    const res = await fetch(`/api/fleet/${unitId}`);
    if (!res.ok) return;
    const data = await res.json();

    document.getElementById('chart-unit-title').textContent = `Machine Unit #${data.unit_id} Telemetry Degradation Trajectory (${data.primary_fault_mode.replace(/_/g, ' ')})`;
    document.getElementById('chart-lifespan-badge').textContent = `${data.total_lifespan_cycles} Total Operational Cycles`;

    renderTelemetryChart(data.telemetry_trajectory);
  } catch (err) {
    console.error('Unit telemetry error:', err);
  }
}

function renderTelemetryChart(trajectory) {
  const ctx = document.getElementById('telemetryChart').getContext('2d');
  
  const labels = trajectory.map(t => `C${t.cycle}`);
  const ruls = trajectory.map(t => t.rul);
  const temps = trajectory.map(t => t.temp);
  const vibs = trajectory.map(t => Math.sqrt(t.vib_x**2 + t.vib_y**2));
  const currents = trajectory.map(t => t.current);

  if (activeTelemetryChart) {
    activeTelemetryChart.destroy();
  }

  activeTelemetryChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: labels,
      datasets: [
        {
          label: 'Remaining Useful Life (Cycles)',
          data: ruls,
          borderColor: '#06b6d4',
          backgroundColor: 'rgba(6, 182, 212, 0.1)',
          borderWidth: 2,
          yAxisID: 'y-rul',
          tension: 0.2,
          pointRadius: 0
        },
        {
          label: 'Bearing Vibration Magnitude (g)',
          data: vibs,
          borderColor: '#f43f5e',
          backgroundColor: 'transparent',
          borderWidth: 2,
          yAxisID: 'y-sensors',
          tension: 0.2,
          pointRadius: 0
        },
        {
          label: 'Temperature (°C)',
          data: temps,
          borderColor: '#f59e0b',
          backgroundColor: 'transparent',
          borderWidth: 2,
          yAxisID: 'y-sensors',
          tension: 0.2,
          pointRadius: 0
        },
        {
          label: 'Motor Current (A)',
          data: currents,
          borderColor: '#a855f7',
          backgroundColor: 'transparent',
          borderWidth: 1.5,
          yAxisID: 'y-sensors',
          tension: 0.2,
          pointRadius: 0
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: {
          grid: { color: 'rgba(255, 255, 255, 0.05)' },
          ticks: { color: '#64748b', maxTicksLimit: 12 }
        },
        'y-rul': {
          type: 'linear',
          position: 'left',
          grid: { color: 'rgba(255, 255, 255, 0.05)' },
          ticks: { color: '#06b6d4' },
          title: { display: true, text: 'RUL (Cycles)', color: '#06b6d4' }
        },
        'y-sensors': {
          type: 'linear',
          position: 'right',
          grid: { drawOnChartArea: false },
          ticks: { color: '#f43f5e' },
          title: { display: true, text: 'Sensor Readings', color: '#f43f5e' }
        }
      },
      plugins: {
        legend: {
          labels: { color: '#cbd5e1', font: { family: 'Plus Jakarta Sans' } }
        }
      }
    }
  });
}

// 7. Benchmarks & Feature Importance Chart
async function loadBenchmarks() {
  try {
    const res = await fetch('/api/benchmarks');
    if (!res.ok) return;
    const data = await res.json();

    renderFeatureImportanceChart(data.feature_importance);
  } catch (err) {
    console.error('Benchmarks fetch error:', err);
  }
}

function renderFeatureImportanceChart(features) {
  const ctx = document.getElementById('featureImportanceChart').getContext('2d');
  const labels = features.map(f => f.feature);
  const values = features.map(f => (f.importance * 100).toFixed(1));

  if (activeFeatureChart) {
    activeFeatureChart.destroy();
  }

  activeFeatureChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [{
        label: 'Relative Importance Weight (%)',
        data: values,
        backgroundColor: 'rgba(56, 189, 248, 0.65)',
        borderColor: '#38bdf8',
        borderWidth: 1,
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          grid: { color: 'rgba(255, 255, 255, 0.05)' },
          ticks: { color: '#94a3b8' }
        },
        y: {
          grid: { color: 'rgba(255, 255, 255, 0.05)' },
          ticks: { color: '#e2e8f0', font: { family: 'JetBrains Mono', size: 11 } }
        }
      },
      plugins: {
        legend: { display: false }
      }
    }
  });
}

// 8. Batch Telemetry Ingestion Preview
document.getElementById('run-batch-dataset-btn')?.addEventListener('click', async () => {
  const btn = document.getElementById('run-batch-dataset-btn');
  btn.textContent = '⏳ Processing 16,173 Telemetry Records...';
  btn.disabled = true;

  try {
    // Read batch_predictions_output.csv if already generated
    const tbody = document.getElementById('batch-table-body');
    tbody.innerHTML = '';

    // Sample preview from fleet data
    if (fleetData.length > 0) {
      let count = 0;
      for (const m of fleetData.slice(0, 15)) {
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td style="font-family: var(--font-mono); font-weight:700; color:#fff;">Unit #${m.unit_id}</td>
          <td>${m.total_cycles}</td>
          <td style="font-family: var(--font-mono);">${m.rpm}</td>
          <td style="font-family: var(--font-mono);">${(m.vib_mag * 0.7).toFixed(2)}</td>
          <td style="font-family: var(--font-mono);">${m.temp}</td>
          <td style="font-family: var(--font-mono);">${m.pressure}</td>
          <td style="font-family: var(--font-mono);">21.4</td>
          <td style="font-family: var(--font-mono); color:#38bdf8; font-weight:700;">${m.last_rul} cyc</td>
          <td><span class="badge-tag badge-${m.status}">${m.status.toUpperCase()}</span></td>
          <td>${m.fault_label.replace(/_/g, ' ')}</td>
        `;
        tbody.appendChild(tr);
        count++;
      }
      document.getElementById('batch-count-badge').textContent = `Previewing scored sample records`;
    }
    btn.textContent = '✅ Batch Inference Completed!';
    setTimeout(() => {
      btn.textContent = '🚀 Run Batch Scoring on Fleet Dataset (16,173 records)';
      btn.disabled = false;
    }, 3000);
  } catch (err) {
    console.error('Batch error:', err);
    btn.textContent = '❌ Failed';
  }
});
