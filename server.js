// Zero-dependency HTTP server hosting the live Used-Car Resale Price Prediction
// simulation (Streamlit-style UI) backed by the real trained models in model_artifacts.json.
const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = Number(process.env.PORT) || 8501;
const ROOT = __dirname;
const artifacts = JSON.parse(fs.readFileSync(path.join(ROOT, 'model_artifacts.json'), 'utf8'));
const htmlContent = fs.readFileSync(path.join(ROOT, 'public', 'index.html'), 'utf8');

function encodeOHE(rec) {
  const { numCols, catCols, numMedians, numMeans, numStds, catModes, oheOffset, oheDim } = artifacts.preprocessing;
  const v = new Float64Array(oheDim);
  numCols.forEach((c, i) => {
    const raw = Number.isFinite(rec[c]) ? rec[c] : numMedians[c];
    v[i] = (raw - numMeans[c]) / numStds[c];
  });
  for (const c of catCols) {
    const val = rec[c] || catModes[c];
    const idx = oheOffset[c][val];
    if (idx !== undefined) v[idx] = 1;
  }
  return v;
}

function encodeTree(rec) {
  const { numCols, catCols, numMedians, catModes, catTargetEnc, globalMean } = artifacts.preprocessing;
  const arr = new Float64Array(numCols.length + catCols.length);
  numCols.forEach((c, i) => { arr[i] = Number.isFinite(rec[c]) ? rec[c] : numMedians[c]; });
  catCols.forEach((c, i) => {
    const k = rec[c] || catModes[c];
    arr[numCols.length + i] = catTargetEnc[c][k] !== undefined ? catTargetEnc[c][k] : globalMean;
  });
  return arr;
}

function predictLinear(model, x) {
  let s = model.intercept;
  const w = model.weights;
  for (let j = 0; j < w.length; j++) s += w[j] * x[j];
  return Math.max(25000, s);
}

function predictTree(node, x) {
  let cur = node;
  while (!cur.leaf) cur = x[cur.f] <= cur.t ? cur.l : cur.r;
  return Math.max(25000, cur.val);
}

function sendJson(res, status, data) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(data));
}

const server = http.createServer((req, res) => {
  const url = req.url.split('?')[0];
  if (req.method === 'GET' && url === '/') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(htmlContent);
    return;
  }
  if (req.method === 'GET' && url === '/api/meta') {
    sendJson(res, 200, {
      datasetInfo: artifacts.datasetInfo,
      comparison: artifacts.comparison,
      bestDtCfg: artifacts.bestDtCfg,
      rfCfg: artifacts.rfCfg,
      evalSamples: artifacts.evalSamples,
      catalog: artifacts.catalog,
      owners: artifacts.owners,
    });
    return;
  }
  if (req.method === 'POST' && url === '/api/predict') {
    let body = '';
    req.on('data', chunk => { body += chunk; });
    req.on('end', () => {
      try {
        const input = JSON.parse(body || '{}');
        const year = Number(input.Year) || 2019;
        const rec = {
          Brand: String(input.Brand || 'Hyundai'),
          model: String(input.model || 'Creta'),
          Year: year,
          Age: Number.isFinite(Number(input.Age)) ? Number(input.Age) : Math.max(1, 2024 - year),
          kmDriven: Number(input.kmDriven) || 42500,
          Transmission: String(input.Transmission || 'Manual'),
          Owner: String(input.Owner || 'first').toLowerCase(),
          FuelType: String(input.FuelType || 'Petrol'),
          PostedYear: 2024,
          PostedMonth: Number(input.PostedMonth) || 10,
        };
        const xOHE = encodeOHE(rec);
        const xT = encodeTree(rec);
        const lr = Math.round(predictLinear(artifacts.models.lr, xOHE));
        const dt = Math.round(predictTree(artifacts.models.dt, xT));
        const rf = Math.round(artifacts.models.rf.reduce((s, t) => s + predictTree(t, xT), 0) / artifacts.models.rf.length);

        const chosen = String(input.selectedModel || 'Tuned Random Forest');
        const preds = {
          'Tuned Random Forest': rf,
          'Tuned Decision Tree': dt,
          'Linear Regression': lr,
        };
        const compRow = artifacts.comparison.find(r => r.Model === chosen) || artifacts.comparison[2];
        const mainPred = preds[chosen] !== undefined ? preds[chosen] : rf;
        sendJson(res, 200, {
          input: rec,
          selectedModel: chosen,
          prediction: mainPred,
          low: Math.max(25000, mainPred - compRow.MAE),
          high: mainPred + compRow.MAE,
          metrics: compRow,
          allPredictions: preds,
        });
      } catch (err) {
        sendJson(res, 400, { error: err.message });
      }
    });
    return;
  }
  res.writeHead(404);
  res.end('Not found');
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`Used-Car Resale Price Predictor simulation running at http://localhost:${PORT}`);
});
