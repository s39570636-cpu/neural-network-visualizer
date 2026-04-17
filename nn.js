// ============================================================
// NEURAL NETWORK VISUALIZER - Advanced AI Lab
// ============================================================

// ---- Particle Background ----
function initParticles() {
  const container = document.getElementById('particles');
  const colors = ['#63b3ed', '#9f7aea', '#48bb78', '#f6ad55'];
  for (let i = 0; i < 30; i++) {
    const p = document.createElement('div');
    p.className = 'particle';
    const size = Math.random() * 6 + 2;
    const color = colors[Math.floor(Math.random() * colors.length)];
    p.style.cssText = `
      width:${size}px; height:${size}px;
      left:${Math.random() * 100}%;
      background:${color};
      animation-duration:${Math.random() * 15 + 8}s;
      animation-delay:${Math.random() * 10}s;
      box-shadow: 0 0 ${size * 2}px ${color};
    `;
    container.appendChild(p);
  }
}

// ---- Neural Network Core ----
const ARCHITECTURES = {
  xor: [2, 4, 1],
  classify: [2, 6, 6, 1],
  deep: [2, 8, 8, 4, 1]
};

const TRAINING_DATA = {
  xor: [
    { x: [0, 0], y: [0] },
    { x: [1, 0], y: [1] },
    { x: [0, 1], y: [1] },
    { x: [1, 1], y: [0] }
  ],
  classify: [
    { x: [0.2, 0.8], y: [1] }, { x: [0.8, 0.2], y: [0] },
    { x: [0.1, 0.9], y: [1] }, { x: [0.9, 0.1], y: [0] },
    { x: [0.3, 0.7], y: [1] }, { x: [0.7, 0.3], y: [0] },
    { x: [0.4, 0.6], y: [1] }, { x: [0.6, 0.4], y: [0] },
  ],
  deep: [
    { x: [0, 0], y: [0] }, { x: [1, 0], y: [1] },
    { x: [0, 1], y: [1] }, { x: [1, 1], y: [0] },
    { x: [0.5, 0.5], y: [0] }, { x: [0.3, 0.7], y: [1] },
  ]
};

class NeuralNetwork {
  constructor(layers) {
    this.layers = layers;
    this.weights = [];
    this.biases = [];
    this.activations = [];
    this.preActivations = [];
    this.deltas = [];
    this._init();
  }

  _init() {
    this.weights = [];
    this.biases = [];
    for (let i = 0; i < this.layers.length - 1; i++) {
      const rows = this.layers[i + 1];
      const cols = this.layers[i];
      // Xavier initialization
      const scale = Math.sqrt(2.0 / (rows + cols));
      this.weights.push(
        Array.from({ length: rows }, () =>
          Array.from({ length: cols }, () => (Math.random() * 2 - 1) * scale)
        )
      );
      this.biases.push(Array(rows).fill(0).map(() => (Math.random() - 0.5) * 0.1));
    }
  }

  activate(x, fn) {
    switch (fn) {
      case 'relu':   return Math.max(0, x);
      case 'tanh':   return Math.tanh(x);
      default:       return 1 / (1 + Math.exp(-x));
    }
  }

  activateDerivative(x, fn) {
    switch (fn) {
      case 'relu':   return x > 0 ? 1 : 0;
      case 'tanh':   { const t = Math.tanh(x); return 1 - t * t; }
      default:       { const s = 1 / (1 + Math.exp(-x)); return s * (1 - s); }
    }
  }

  forward(input, fn = 'sigmoid') {
    this.activations = [input.slice()];
    this.preActivations = [input.slice()];

    for (let l = 0; l < this.weights.length; l++) {
      const prev = this.activations[l];
      const z = this.weights[l].map((row, i) =>
        row.reduce((sum, w, j) => sum + w * prev[j], 0) + this.biases[l][i]
      );
      this.preActivations.push(z);
      this.activations.push(z.map(v => this.activate(v, fn)));
    }
    return this.activations[this.activations.length - 1];
  }

  backward(target, lr, fn = 'sigmoid') {
    const L = this.activations.length - 1;
    this.deltas = Array(L + 1).fill(null).map(() => []);

    // Output deltas
    const out = this.activations[L];
    this.deltas[L] = out.map((o, i) =>
      (o - target[i]) * this.activateDerivative(this.preActivations[L][i], fn)
    );

    // Hidden deltas
    for (let l = L - 1; l >= 1; l--) {
      this.deltas[l] = this.activations[l].map((_, j) => {
        const err = this.weights[l].reduce((sum, row, i) => sum + row[j] * this.deltas[l + 1][i], 0);
        return err * this.activateDerivative(this.preActivations[l][j], fn);
      });
    }

    // Update weights & biases
    for (let l = 0; l < this.weights.length; l++) {
      this.weights[l] = this.weights[l].map((row, i) =>
        row.map((w, j) => w - lr * this.deltas[l + 1][i] * this.activations[l][j])
      );
      this.biases[l] = this.biases[l].map((b, i) => b - lr * this.deltas[l + 1][i]);
    }
  }

  loss(target) {
    const out = this.activations[this.activations.length - 1];
    return out.reduce((sum, o, i) => sum + 0.5 * Math.pow(o - target[i], 2), 0);
  }

  get totalWeights() {
    return this.weights.reduce((s, w) => s + w.reduce((ss, row) => ss + row.length, 0), 0);
  }
}

// ---- State ----
let nn = null;
let training = false;
let epoch = 0;
let animFrame = null;
let lossHistory = [];
let accHistory = [];
let currentArch = 'xor';
let currentActivation = 'sigmoid';
let currentLR = 0.1;
let currentSpeed = 5;
let activeLayer = -1;
let activeNeuron = -1;
let signalAnimProgress = 0;
let startTime = null;
let lossChart = null;

// ---- Canvas ----
const canvas = document.getElementById('network-canvas');
const ctx = canvas.getContext('2d');

function resizeCanvas() {
  const wrapper = canvas.parentElement;
  canvas.width = wrapper.clientWidth;
  canvas.height = wrapper.clientHeight;
  if (nn) drawNetwork();
}

// ---- Layout Helper ----
function getNodePositions() {
  const margin = { x: 80, y: 60 };
  const w = canvas.width - margin.x * 2;
  const h = canvas.height - margin.y * 2;
  const positions = [];

  nn.layers.forEach((count, li) => {
    const x = margin.x + (w / (nn.layers.length - 1)) * li;
    const layerPositions = [];
    for (let ni = 0; ni < count; ni++) {
      const y = margin.y + (h / (count - 1 || 1)) * ni + (count === 1 ? h / 2 : 0);
      layerPositions.push({ x, y });
    }
    positions.push(layerPositions);
  });
  return positions;
}

// ---- Drawing ----
function drawNetwork() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const positions = getNodePositions();

  // Draw connections
  for (let l = 0; l < positions.length - 1; l++) {
    for (let i = 0; i < positions[l + 1].length; i++) {
      for (let j = 0; j < positions[l].length; j++) {
        const w = nn.weights[l] ? nn.weights[l][i][j] : 0;
        const from = positions[l][j];
        const to = positions[l + 1][i];

        const absW = Math.abs(w);
        const clampW = Math.min(absW, 1);
        const alpha = 0.05 + clampW * 0.4;
        const lineWidth = 0.5 + clampW * 2;

        let color;
        if (w > 0) color = `rgba(99,179,237,${alpha})`;
        else color = `rgba(252,129,129,${alpha})`;

        ctx.beginPath();
        ctx.moveTo(from.x, from.y);
        ctx.lineTo(to.x, to.y);
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.stroke();
      }
    }
  }

  // Draw signal animation
  if (nn.activations.length > 1 && training) {
    const t = (Date.now() % 800) / 800;
    for (let l = 0; l < positions.length - 1; l++) {
      if (l !== Math.floor(t * (positions.length - 1))) continue;
      for (let i = 0; i < positions[l + 1].length; i++) {
        for (let j = 0; j < positions[l].length; j++) {
          const from = positions[l][j];
          const to = positions[l + 1][i];
          const lt = (t * (positions.length - 1)) % 1;
          const px = from.x + (to.x - from.x) * lt;
          const py = from.y + (to.y - from.y) * lt;

          ctx.beginPath();
          ctx.arc(px, py, 3, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(159,122,234,0.9)`;
          ctx.fill();
          ctx.shadowBlur = 10;
          ctx.shadowColor = '#9f7aea';
          ctx.fill();
          ctx.shadowBlur = 0;
        }
      }
    }
  }

  // Draw neurons
  positions.forEach((layer, li) => {
    layer.forEach((pos, ni) => {
      const activation = nn.activations[li] ? nn.activations[li][ni] : 0.5;
      const r = Math.max(15, Math.min(26, 350 / Math.max(...nn.layers)));

      // Glow effect
      const gradient = ctx.createRadialGradient(pos.x, pos.y, 0, pos.x, pos.y, r * 2);
      let baseColor;
      if (li === 0) baseColor = '99,179,237';
      else if (li === positions.length - 1) baseColor = '72,187,120';
      else baseColor = '159,122,234';

      gradient.addColorStop(0, `rgba(${baseColor},${0.2 + activation * 0.5})`);
      gradient.addColorStop(1, `rgba(${baseColor},0)`);
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, r * 2, 0, Math.PI * 2);
      ctx.fillStyle = gradient;
      ctx.fill();

      // Node fill
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, r, 0, Math.PI * 2);
      const nodeGrad = ctx.createRadialGradient(pos.x - r * 0.3, pos.y - r * 0.3, 0, pos.x, pos.y, r);
      nodeGrad.addColorStop(0, `rgba(${baseColor},${0.6 + activation * 0.4})`);
      nodeGrad.addColorStop(1, `rgba(${baseColor},${0.2 + activation * 0.3})`);
      ctx.fillStyle = nodeGrad;
      ctx.fill();

      // Border
      ctx.strokeStyle = `rgba(${baseColor},0.8)`;
      ctx.lineWidth = 2;
      ctx.stroke();

      // Value text
      if (r > 16) {
        ctx.fillStyle = 'rgba(255,255,255,0.9)';
        ctx.font = `bold ${Math.max(9, r * 0.5)}px JetBrains Mono`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(activation.toFixed(2), pos.x, pos.y);
      }
    });
  });

  // Layer labels
  positions.forEach((layer, li) => {
    const x = layer[0].x;
    let label = li === 0 ? 'Input' : li === positions.length - 1 ? 'Output' : `Hidden ${li}`;
    ctx.fillStyle = 'rgba(160,174,192,0.6)';
    ctx.font = '11px Inter';
    ctx.textAlign = 'center';
    ctx.fillText(label, x, canvas.height - 16);
    ctx.fillText(`${nn.layers[li]} neurons`, x, canvas.height - 4);
  });
}

// ---- Loss Chart ----
function initLossChart() {
  if (lossChart) lossChart.destroy();
  const chartCtx = document.getElementById('loss-chart').getContext('2d');
  lossChart = new Chart(chartCtx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        {
          label: 'Loss',
          data: [],
          borderColor: '#fc8181',
          backgroundColor: 'rgba(252,129,129,0.1)',
          borderWidth: 2,
          pointRadius: 0,
          fill: true,
          tension: 0.4
        },
        {
          label: 'Accuracy',
          data: [],
          borderColor: '#48bb78',
          backgroundColor: 'rgba(72,187,120,0.1)',
          borderWidth: 2,
          pointRadius: 0,
          fill: true,
          tension: 0.4,
          yAxisID: 'y2'
        }
      ]
    },
    options: {
      responsive: true,
      animation: false,
      plugins: { legend: { labels: { color: '#a0aec0', font: { size: 10 } } } },
      scales: {
        x: {
          ticks: { color: '#718096', font: { size: 9 }, maxTicksLimit: 5 },
          grid: { color: 'rgba(99,179,237,0.05)' }
        },
        y: {
          ticks: { color: '#718096', font: { size: 9 } },
          grid: { color: 'rgba(99,179,237,0.05)' }
        },
        y2: {
          position: 'right', min: 0, max: 1,
          ticks: { color: '#718096', font: { size: 9 } },
          grid: { display: false }
        }
      }
    }
  });
}

function updateLossChart() {
  if (!lossChart) return;
  const maxPoints = 200;
  const labels = lossHistory.slice(-maxPoints).map((_, i) => i);
  lossChart.data.labels = labels;
  lossChart.data.datasets[0].data = lossHistory.slice(-maxPoints);
  lossChart.data.datasets[1].data = accHistory.slice(-maxPoints);
  lossChart.update('none');
}

// ---- Decision Boundary ----
function drawBoundary() {
  const bCanvas = document.getElementById('boundary-canvas');
  const bCtx = bCanvas.getContext('2d');
  const w = bCanvas.width, h = bCanvas.height;
  const res = 40;
  bCtx.clearRect(0, 0, w, h);

  for (let gx = 0; gx < res; gx++) {
    for (let gy = 0; gy < res; gy++) {
      const x1 = gx / (res - 1);
      const x2 = gy / (res - 1);
      nn.forward([x1, x2], currentActivation);
      const val = nn.activations[nn.activations.length - 1][0];
      const alpha = 0.6;
      if (val > 0.5) bCtx.fillStyle = `rgba(99,179,237,${alpha * val})`;
      else bCtx.fillStyle = `rgba(252,129,129,${alpha * (1 - val)})`;
      bCtx.fillRect(
        (gx / res) * w, (gy / res) * h,
        w / res + 1, h / res + 1
      );
    }
  }

  // Plot training points
  const data = TRAINING_DATA[currentArch];
  data.forEach(d => {
    nn.forward(d.x, currentActivation);
    const pred = nn.activations[nn.activations.length - 1][0];
    const px = d.x[0] * w, py = d.x[1] * h;
    bCtx.beginPath();
    bCtx.arc(px, py, 5, 0, Math.PI * 2);
    bCtx.fillStyle = d.y[0] > 0.5 ? '#63b3ed' : '#fc8181';
    bCtx.fill();
    bCtx.strokeStyle = '#fff';
    bCtx.lineWidth = 2;
    bCtx.stroke();
  });
}

// ---- Weight Heatmap ----
function drawWeightHeatmap() {
  const wCanvas = document.getElementById('weight-canvas');
  const wCtx = wCanvas.getContext('2d');
  const W = wCanvas.width, H = wCanvas.height;
  wCtx.clearRect(0, 0, W, H);

  if (!nn) return;
  const allWeights = nn.weights.flatMap(layer => layer.flatMap(row => row));
  const maxW = Math.max(...allWeights.map(Math.abs), 0.001);
  const cellSize = Math.floor(W / Math.max(allWeights.length, 1));
  const displayCount = Math.min(allWeights.length, Math.floor(W / 6));

  for (let i = 0; i < displayCount; i++) {
    const w = allWeights[i];
    const norm = w / maxW;
    const r = norm > 0 ? Math.round(norm * 99) : 252;
    const g = norm > 0 ? Math.round(norm * 179) : Math.round((1 + norm) * 129);
    const b = norm > 0 ? Math.round(norm * 237) : Math.round((1 + norm) * 129);
    wCtx.fillStyle = `rgb(${r},${g},${b})`;
    const cw = W / displayCount;
    wCtx.fillRect(i * cw, 0, cw - 1, H);
  }

  // Add label
  wCtx.fillStyle = 'rgba(160,174,192,0.7)';
  wCtx.font = '10px Inter';
  wCtx.textAlign = 'center';
  wCtx.fillText(`${allWeights.length} weights`, W / 2, H - 4);
}

// ---- Data Table ----
function updateDataTable() {
  const table = document.getElementById('data-table');
  // Keep header
  table.innerHTML = `<div class="data-row header"><span>X₁</span><span>X₂</span><span>Target</span><span>Pred</span></div>`;
  const data = TRAINING_DATA[currentArch];
  data.forEach(d => {
    nn.forward(d.x, currentActivation);
    const pred = nn.activations[nn.activations.length - 1][0];
    const correct = Math.abs(pred - d.y[0]) < 0.5;
    const row = document.createElement('div');
    row.className = 'data-row';
    row.innerHTML = `
      <span>${d.x[0].toFixed(1)}</span>
      <span>${d.x[1].toFixed(1)}</span>
      <span>${d.y[0]}</span>
      <span class="${correct ? 'correct' : 'wrong'}">${pred.toFixed(3)}</span>
    `;
    table.appendChild(row);
  });
}

// ---- Activation Canvas ----
function drawActivationChart() {
  const aCanvas = document.getElementById('activation-canvas');
  const aCtx = aCanvas.getContext('2d');
  const W = aCanvas.width, H = aCanvas.height;
  aCtx.clearRect(0, 0, W, H);

  // Axes
  aCtx.strokeStyle = 'rgba(160,174,192,0.2)';
  aCtx.lineWidth = 1;
  aCtx.beginPath();
  aCtx.moveTo(0, H / 2); aCtx.lineTo(W, H / 2);
  aCtx.moveTo(W / 2, 0); aCtx.lineTo(W / 2, H);
  aCtx.stroke();

  const colors = { sigmoid: '#63b3ed', relu: '#48bb78', tanh: '#9f7aea' };
  const fns = ['sigmoid', 'relu', 'tanh'];
  const dummy = new NeuralNetwork([2, 1]);

  fns.forEach(fn => {
    aCtx.beginPath();
    aCtx.strokeStyle = fn === currentActivation ? colors[fn] : `${colors[fn]}44`;
    aCtx.lineWidth = fn === currentActivation ? 2.5 : 1;

    for (let px = 0; px < W; px++) {
      const x = (px / W) * 6 - 3;
      const y = dummy.activate(x, fn);
      const py = H - (y + (fn === 'tanh' ? 1 : 0)) / (fn === 'tanh' ? 2 : 1) * H;
      if (px === 0) aCtx.moveTo(px, py);
      else aCtx.lineTo(px, py);
    }
    aCtx.stroke();
  });

  // Legend
  fns.forEach((fn, i) => {
    aCtx.fillStyle = colors[fn];
    aCtx.font = '9px Inter';
    aCtx.fillText(fn, 8 + i * 78, 12);
  });
}

// ---- Training Loop ----
function computeAccuracy() {
  const data = TRAINING_DATA[currentArch];
  let correct = 0;
  data.forEach(d => {
    nn.forward(d.x, currentActivation);
    const pred = nn.activations[nn.activations.length - 1][0];
    if (Math.abs(pred - d.y[0]) < 0.5) correct++;
  });
  return correct / data.length;
}

function trainStep() {
  if (!training) return;

  const data = TRAINING_DATA[currentArch];
  let totalLoss = 0;

  for (let step = 0; step < currentSpeed; step++) {
    const sample = data[Math.floor(Math.random() * data.length)];
    nn.forward(sample.x, currentActivation);
    totalLoss += nn.loss(sample.y);
    nn.backward(sample.y, currentLR, currentActivation);
    epoch++;
  }

  const avgLoss = totalLoss / currentSpeed;
  const acc = computeAccuracy();

  lossHistory.push(avgLoss);
  accHistory.push(acc);

  // Update UI
  document.getElementById('epoch-count').textContent = epoch;
  document.getElementById('loss-val').textContent = avgLoss.toFixed(4);
  document.getElementById('acc-val').textContent = (acc * 100).toFixed(1) + '%';

  if (startTime) {
    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    document.getElementById('train-time').textContent = elapsed + 's';
  }

  document.getElementById('forward-time').textContent = (currentSpeed * 0.1).toFixed(2) + 'ms';
  document.getElementById('backward-time').textContent = (currentSpeed * 0.15).toFixed(2) + 'ms';

  // Redraw every frame
  drawNetwork();
  if (epoch % (currentSpeed * 5) === 0) {
    updateLossChart();
    drawBoundary();
    drawWeightHeatmap();
    updateDataTable();
  }

  animFrame = requestAnimationFrame(trainStep);
}

function startTraining() {
  if (training) return;
  training = true;
  startTime = Date.now();
  document.getElementById('canvas-overlay').classList.add('hidden');
  document.getElementById('train-btn').disabled = true;
  document.getElementById('pause-btn').disabled = false;
  animFrame = requestAnimationFrame(trainStep);
}

function pauseTraining() {
  training = false;
  cancelAnimationFrame(animFrame);
  document.getElementById('train-btn').disabled = false;
  document.getElementById('pause-btn').disabled = true;
}

function resetNetwork() {
  pauseTraining();
  epoch = 0;
  lossHistory = [];
  accHistory = [];
  startTime = null;
  nn = new NeuralNetwork(ARCHITECTURES[currentArch]);

  document.getElementById('epoch-count').textContent = '0';
  document.getElementById('loss-val').textContent = '--';
  document.getElementById('acc-val').textContent = '--';
  document.getElementById('train-time').textContent = '--';
  document.getElementById('forward-time').textContent = '--';
  document.getElementById('backward-time').textContent = '--';
  document.getElementById('weight-count').textContent = nn.totalWeights;

  document.getElementById('canvas-overlay').classList.remove('hidden');

  updateLossChart();
  drawNetwork();
  drawBoundary();
  drawWeightHeatmap();
  updateDataTable();
  drawActivationChart();
}

// ---- Event Listeners ----
document.getElementById('train-btn').addEventListener('click', startTraining);
document.getElementById('pause-btn').addEventListener('click', pauseTraining);
document.getElementById('reset-btn').addEventListener('click', resetNetwork);

document.getElementById('arch-select').addEventListener('change', e => {
  currentArch = e.target.value;
  resetNetwork();
});

document.getElementById('lr-slider').addEventListener('input', e => {
  currentLR = parseFloat(e.target.value);
  document.getElementById('lr-display').textContent = currentLR.toFixed(3);
});

document.querySelectorAll('#activation-group .toggle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#activation-group .toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentActivation = btn.dataset.val;
    drawActivationChart();
  });
});

document.querySelectorAll('#speed-group .toggle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#speed-group .toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentSpeed = parseInt(btn.dataset.val);
  });
});

document.getElementById('predict-btn').addEventListener('click', () => {
  const x1 = parseFloat(document.getElementById('input-x1').value);
  const x2 = parseFloat(document.getElementById('input-x2').value);
  nn.forward([x1, x2], currentActivation);
  const pred = nn.activations[nn.activations.length - 1][0];
  const output = document.getElementById('prediction-output');
  output.textContent = pred.toFixed(4);
  output.style.color = pred > 0.5 ? '#48bb78' : '#fc8181';
  drawNetwork();
});

window.addEventListener('resize', resizeCanvas);

// ---- Init ----
initParticles();
nn = new NeuralNetwork(ARCHITECTURES[currentArch]);
document.getElementById('weight-count').textContent = nn.totalWeights;
initLossChart();
resizeCanvas();
drawActivationChart();
drawBoundary();
drawWeightHeatmap();
updateDataTable();

// Animate idle network
function idleAnimate() {
  if (!training) {
    drawNetwork();
  }
  requestAnimationFrame(idleAnimate);
}
idleAnimate();
