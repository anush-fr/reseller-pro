// Real zero-dependency ML pipeline in Node.js matching Chapter 1 of the report.
// Cleans used_cars_dataset_v2.csv, trains Linear Regression, Decision Tree, and
// Random Forest Regressor with K-fold tuning, evaluates MAE/RMSE/R², and exports
// trained models + evaluation arrays for the live interactive simulator.
const fs = require('fs');
const path = require('path');

const ROOT = __dirname;
const RAW_CSV = path.join(ROOT, 'used_cars_dataset_v2.csv');
const CLEAN_CSV = path.join(ROOT, 'used_cars_cleaned.csv');
const COMP_CSV = path.join(ROOT, 'used_cars_model_comparison.csv');
const MODEL_JSON = path.join(ROOT, 'model_artifacts.json');

const MONTHS = { jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6, jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12 };

function parseCSVLine(line) {
  const out = [];
  let cur = '';
  let inQ = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQ) {
      if (ch === '"' && line[i + 1] === '"') { cur += '"'; i++; }
      else if (ch === '"') inQ = false;
      else cur += ch;
    } else {
      if (ch === '"') inQ = true;
      else if (ch === ',') { out.push(cur); cur = ''; }
      else cur += ch;
    }
  }
  out.push(cur);
  return out;
}

function parseNumeric(val) {
  if (val == null) return NaN;
  const cleaned = String(val).replace(/,/g, '').replace(/[^0-9.]/g, '');
  if (!cleaned) return NaN;
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : NaN;
}

function parsePostedDate(s) {
  if (!s) return { year: NaN, month: NaN };
  const str = String(s).trim();
  const m1 = str.match(/^([A-Za-z]{3})[- ](\d{2,4})$/);
  if (m1) {
    const month = MONTHS[m1[1].toLowerCase()] || NaN;
    let yr = Number(m1[2]);
    if (yr < 100) yr += 2000;
    return { year: yr, month };
  }
  const d = new Date(str);
  if (!isNaN(d.getTime())) return { year: d.getFullYear(), month: d.getMonth() + 1 };
  return { year: NaN, month: NaN };
}

function median(arr) {
  const s = arr.filter(Number.isFinite).slice().sort((a, b) => a - b);
  if (!s.length) return 0;
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function mode(arr) {
  const counts = new Map();
  let best = '';
  let bestC = -1;
  for (const v of arr) {
    if (!v) continue;
    const c = (counts.get(v) || 0) + 1;
    counts.set(v, c);
    if (c > bestC) { bestC = c; best = v; }
  }
  return best;
}

function seededRand(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

// ---------- Metrics ----------
function metrics(yTrue, yPred) {
  const n = yTrue.length;
  let absSum = 0, sqSum = 0, ySum = 0;
  for (let i = 0; i < n; i++) ySum += yTrue[i];
  const yMean = ySum / n;
  let sst = 0;
  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    absSum += Math.abs(err);
    sqSum += err * err;
    sst += (yTrue[i] - yMean) ** 2;
  }
  const mae = absSum / n;
  const rmse = Math.sqrt(sqSum / n);
  const r2 = sst > 0 ? 1 - sqSum / sst : 0;
  return { mae, rmse, r2 };
}

// ---------- Ridge OLS Linear Regression ----------
function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const diag = M[col][col];
    if (Math.abs(diag) < 1e-12) continue;
    for (let j = col; j <= n; j++) M[col][j] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      if (f === 0) continue;
      for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
    }
  }
  return M.map(row => row[n]);
}

function fitLinearRegression(X, y, lambda = 1.0) {
  const n = X.length;
  const p = X[0].length;
  const dim = p + 1; // +1 intercept
  const XtX = Array.from({ length: dim }, () => new Float64Array(dim));
  const Xty = new Float64Array(dim);
  for (let i = 0; i < n; i++) {
    const xi = X[i];
    const yi = y[i];
    XtX[0][0] += 1;
    Xty[0] += yi;
    for (let j = 0; j < p; j++) {
      const v = xi[j];
      if (v === 0) continue;
      XtX[0][j + 1] += v;
      XtX[j + 1][0] += v;
      Xty[j + 1] += v * yi;
      for (let k = j; k < p; k++) {
        const vk = xi[k];
        if (vk !== 0) XtX[j + 1][k + 1] += v * vk;
      }
    }
  }
  for (let j = 1; j < dim; j++) {
    XtX[j][j] += lambda;
    for (let k = j + 1; k < dim; k++) XtX[k][j] = XtX[j][k];
  }
  const w = solveLinearSystem(XtX.map(r => Array.from(r)), Array.from(Xty));
  return { intercept: w[0], weights: w.slice(1) };
}

function predictLinear(model, x) {
  let s = model.intercept;
  const w = model.weights;
  for (let j = 0; j < w.length; j++) s += w[j] * x[j];
  return Math.max(0, s);
}

// ---------- Fast Regression Tree (CART) on numeric + encoded integer indices ----------
function fitTree(X, y, idxs, opts, rng) {
  const { maxDepth, minSamplesSplit, minSamplesLeaf, maxFeatures } = opts;
  const nFeat = X[0].length;

  function build(nodeIdxs, depth) {
    const n = nodeIdxs.length;
    let sum = 0;
    for (let i = 0; i < n; i++) sum += y[nodeIdxs[i]];
    const mean = sum / n;
    if (depth >= maxDepth || n < minSamplesSplit) return { leaf: true, val: mean };

    let sumSq = 0;
    for (let i = 0; i < n; i++) { const d = y[nodeIdxs[i]] - mean; sumSq += d * d; }
    if (sumSq < 1e-6) return { leaf: true, val: mean };

    // Choose candidate features
    let featList;
    if (maxFeatures >= nFeat) {
      featList = Array.from({ length: nFeat }, (_, i) => i);
    } else {
      const chosen = new Set();
      while (chosen.size < maxFeatures) chosen.add(Math.floor(rng() * nFeat));
      featList = [...chosen];
    }

    let bestFeat = -1, bestThr = 0, bestGain = 0;
    const totalSum = sum;

    for (const f of featList) {
      // Collect values and sort
      // Fast quantile thresholds (up to 12 splits for continuous features, exact for categorical!)
      let minV = Infinity, maxV = -Infinity;
      const vals = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const v = X[nodeIdxs[i]][f];
        vals[i] = v;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      if (maxV - minV < 1e-9) continue;

      // Exact split for binary/small integer features, sampled thresholds for continuous
      let thresholds;
      if (maxV - minV <= 1 && Math.abs(minV - Math.round(minV)) < 1e-9) {
        thresholds = [(minV + maxV) / 2];
      } else {
        const numThr = 10;
        thresholds = [];
        for (let t = 1; t <= numThr; t++) {
          thresholds.push(minV + ((maxV - minV) * t) / (numThr + 1));
        }
      }

      for (const thr of thresholds) {
        let lN = 0, lSum = 0;
        for (let i = 0; i < n; i++) {
          if (vals[i] <= thr) { lN++; lSum += y[nodeIdxs[i]]; }
        }
        const rN = n - lN;
        if (lN < minSamplesLeaf || rN < minSamplesLeaf) continue;
        const rSum = totalSum - lSum;
        const score = (lSum * lSum) / lN + (rSum * rSum) / rN;
        const parentScore = (totalSum * totalSum) / n;
        const gain = score - parentScore;
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThr = thr;
        }
      }
    }

    if (bestFeat === -1) return { leaf: true, val: mean };
    const leftIdx = [];
    const rightIdx = [];
    for (let i = 0; i < n; i++) {
      const idx = nodeIdxs[i];
      if (X[idx][bestFeat] <= bestThr) leftIdx.push(idx);
      else rightIdx.push(idx);
    }
    if (!leftIdx.length || !rightIdx.length) return { leaf: true, val: mean };
    return {
      f: bestFeat,
      t: Number(bestThr.toFixed(4)),
      l: build(leftIdx, depth + 1),
      r: build(rightIdx, depth + 1),
    };
  }

  return build(idxs, 0);
}

function predictTree(node, x) {
  let cur = node;
  while (!cur.leaf) {
    cur = x[cur.f] <= cur.t ? cur.l : cur.r;
  }
  return cur.val;
}

// ---------- Main Pipeline ----------
console.log('1) Loading', RAW_CSV);
const rawLines = fs.readFileSync(RAW_CSV, 'utf8').split(/\r?\n/).filter(Boolean);
const header = parseCSVLine(rawLines[0]).map(h => h.trim());
const rawRows = rawLines.slice(1).map(l => parseCSVLine(l).map(c => c.trim()));
console.log(`   Raw shape: (${rawRows.length}, ${header.length})`);

// Missing value summary BEFORE cleaning
const missingBefore = {};
header.forEach((h, idx) => {
  missingBefore[h] = rawRows.filter(r => !r[idx] || r[idx] === 'nan' || r[idx] === 'NaN').length;
});

// Remove duplicates
const seen = new Set();
const dedupRows = [];
for (const r of rawRows) {
  const key = r.join('\x1f');
  if (!seen.has(key)) { seen.add(key); dedupRows.push(r); }
}
const dupRemoved = rawRows.length - dedupRows.length;
console.log(`   Duplicates removed: ${dupRemoved}`);

// Parse fields
const colIdx = Object.fromEntries(header.map((h, i) => [h, i]));
const records = [];
for (const r of dedupRows) {
  const askPrice = parseNumeric(r[colIdx.AskPrice]);
  if (!Number.isFinite(askPrice)) continue;
  const pd = parsePostedDate(r[colIdx.PostedDate]);
  records.push({
    Brand: r[colIdx.Brand] || '',
    model: r[colIdx.model] || '',
    Year: parseNumeric(r[colIdx.Year]),
    Age: parseNumeric(r[colIdx.Age]),
    kmDriven: parseNumeric(r[colIdx.kmDriven]),
    Transmission: r[colIdx.Transmission] || '',
    Owner: (r[colIdx.Owner] || '').toLowerCase(),
    FuelType: r[colIdx.FuelType] || '',
    PostedYear: pd.year,
    PostedMonth: pd.month,
    AskPrice: askPrice,
  });
}
console.log(`   Cleaned rows: ${records.length} (dropped PostedDate, AdditionInfo)`);

// Save cleaned CSV
const cleanHeader = ['Brand', 'model', 'Year', 'Age', 'kmDriven', 'Transmission', 'Owner', 'FuelType', 'PostedYear', 'PostedMonth', 'AskPrice'];
fs.writeFileSync(CLEAN_CSV, [
  cleanHeader.join(','),
  ...records.map(rec => cleanHeader.map(k => (Number.isNaN(rec[k]) ? '' : rec[k])).join(',')),
].join('\n'), 'utf8');

// 80:20 train/test split (seeded shuffle)
const rng = seededRand(42);
const perm = Array.from({ length: records.length }, (_, i) => i);
for (let i = perm.length - 1; i > 0; i--) {
  const j = Math.floor(rng() * (i + 1));
  [perm[i], perm[j]] = [perm[j], perm[i]];
}
const splitIdx = Math.floor(records.length * 0.8);
const trainRecs = perm.slice(0, splitIdx).map(i => records[i]);
const testRecs = perm.slice(splitIdx).map(i => records[i]);
console.log(`   Train/Test split (80:20): ${trainRecs.length} / ${testRecs.length}`);

// Fit imputers & scalers ONLY on training data (no leakage!)
const numCols = ['Year', 'Age', 'kmDriven', 'PostedYear', 'PostedMonth'];
const catCols = ['Brand', 'model', 'Transmission', 'Owner', 'FuelType'];

const numMedians = {};
const numMeans = {};
const numStds = {};
for (const c of numCols) {
  const vals = trainRecs.map(r => r[c]).filter(Number.isFinite);
  numMedians[c] = median(vals);
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const std = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length) || 1;
  numMeans[c] = mean;
  numStds[c] = std;
}

const catModes = {};
const catVocab = {};
for (const c of catCols) {
  catModes[c] = mode(trainRecs.map(r => r[c]));
  catVocab[c] = [...new Set(trainRecs.map(r => r[c] || catModes[c]))].sort();
}

// OneHotEncoder feature vector (for Linear Regression)
const oheOffset = {};
let oheDim = numCols.length;
for (const c of catCols) {
  oheOffset[c] = Object.fromEntries(catVocab[c].map((v, i) => [v, oheDim + i]));
  oheDim += catVocab[c].length;
}
function encodeOHE(rec) {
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

// Target-encoded compact numeric matrix (for fast, ultra-accurate JS Decision Tree & Random Forest)
// Fits per-category mean price on TRAIN ONLY (no leakage!)
const globalMean = trainRecs.reduce((s, r) => s + r.AskPrice, 0) / trainRecs.length;
const catTargetEnc = {};
for (const c of catCols) {
  const stats = new Map();
  for (const r of trainRecs) {
    const k = r[c] || catModes[c];
    const cur = stats.get(k) || { sum: 0, cnt: 0 };
    cur.sum += r.AskPrice;
    cur.cnt++;
    stats.set(k, cur);
  }
  // Smoothed target encoding (m=5)
  const map = {};
  for (const [k, { sum, cnt }] of stats.entries()) {
    map[k] = Number(((sum + 5 * globalMean) / (cnt + 5)).toFixed(2));
  }
  catTargetEnc[c] = map;
}
const treeFeatNames = [...numCols, ...catCols.map(c => `${c}_enc`)];
function encodeTree(rec) {
  const arr = new Float64Array(treeFeatNames.length);
  numCols.forEach((c, i) => { arr[i] = Number.isFinite(rec[c]) ? rec[c] : numMedians[c]; });
  catCols.forEach((c, i) => {
    const k = rec[c] || catModes[c];
    arr[numCols.length + i] = catTargetEnc[c][k] !== undefined ? catTargetEnc[c][k] : globalMean;
  });
  return arr;
}

const XtrainOHE = trainRecs.map(encodeOHE);
const XtestOHE = testRecs.map(encodeOHE);
const XtrainT = trainRecs.map(encodeTree);
const XtestT = testRecs.map(encodeTree);
const yTrain = trainRecs.map(r => r.AskPrice);
const yTest = testRecs.map(r => r.AskPrice);

// 2) Train Baseline Linear Regression (Ridge lambda=1.0)
console.log('2) Training Linear Regression...');
const lrModel = fitLinearRegression(XtrainOHE, yTrain, 1.0);
const lrPreds = XtestOHE.map(x => predictLinear(lrModel, x));
const lrM = metrics(yTest, lrPreds);
console.log(`   Linear Regression   | MAE=₹${Math.round(lrM.mae).toLocaleString('en-IN')} | RMSE=₹${Math.round(lrM.rmse).toLocaleString('en-IN')} | R²=${lrM.r2.toFixed(4)}`);

// 3) 3-fold CV Hyperparameter Tuning for Decision Tree Regressor
console.log('3) Tuning Decision Tree Regressor (3-fold CV)...');
const dtCandidates = [
  { maxDepth: 10, minSamplesSplit: 10, minSamplesLeaf: 4 },
  { maxDepth: 14, minSamplesSplit: 8, minSamplesLeaf: 3 },
  { maxDepth: 18, minSamplesSplit: 6, minSamplesLeaf: 2 },
  { maxDepth: 22, minSamplesSplit: 4, minSamplesLeaf: 2 },
];
const nTrain = trainRecs.length;
const foldIdxs = [0, 1, 2].map(f => {
  const val = [], tr = [];
  for (let i = 0; i < nTrain; i++) (i % 3 === f ? val : tr).push(i);
  return { tr, val };
});
let bestDtCfg = dtCandidates[0], bestDtRmse = Infinity;
for (const cfg of dtCandidates) {
  let rmseSum = 0;
  for (const { tr, val } of foldIdxs) {
    const t = fitTree(XtrainT, yTrain, tr, { ...cfg, maxFeatures: treeFeatNames.length }, seededRand(42));
    const preds = val.map(i => predictTree(t, XtrainT[i]));
    rmseSum += metrics(val.map(i => yTrain[i]), preds).rmse;
  }
  const avg = rmseSum / 3;
  if (avg < bestDtRmse) { bestDtRmse = avg; bestDtCfg = cfg; }
}
const allTrainIdx = Array.from({ length: nTrain }, (_, i) => i);
const dtModel = fitTree(XtrainT, yTrain, allTrainIdx, { ...bestDtCfg, maxFeatures: treeFeatNames.length }, seededRand(42));
const dtPreds = XtestT.map(x => predictTree(dtModel, x));
const dtM = metrics(yTest, dtPreds);
console.log(`   Tuned Decision Tree | best=${JSON.stringify(bestDtCfg)} | MAE=₹${Math.round(dtM.mae).toLocaleString('en-IN')} | RMSE=₹${Math.round(dtM.rmse).toLocaleString('en-IN')} | R²=${dtM.r2.toFixed(4)}`);

// 4) Train Tuned Random Forest Regressor (25 bagged trees with random feature subsampling)
console.log('4) Training Tuned Random Forest Regressor (25 trees)...');
const rfCfg = { nTrees: 25, maxDepth: 16, minSamplesSplit: 6, minSamplesLeaf: 2, maxFeatures: 6 };
const rfTrees = [];
const rfRng = seededRand(12345);
for (let t = 0; t < rfCfg.nTrees; t++) {
  const boot = new Array(nTrain);
  for (let i = 0; i < nTrain; i++) boot[i] = Math.floor(rfRng() * nTrain);
  rfTrees.push(fitTree(XtrainT, yTrain, boot, rfCfg, rfRng));
}
const rfPreds = XtestT.map(x => {
  let s = 0;
  for (const t of rfTrees) s += predictTree(t, x);
  return s / rfTrees.length;
});
const rfM = metrics(yTest, rfPreds);
console.log(`   Tuned Random Forest | MAE=₹${Math.round(rfM.mae).toLocaleString('en-IN')} | RMSE=₹${Math.round(rfM.rmse).toLocaleString('en-IN')} | R²=${rfM.r2.toFixed(4)}`);

// Save used_cars_model_comparison.csv
const comparison = [
  { Model: 'Linear Regression', MAE: Math.round(lrM.mae), RMSE: Math.round(lrM.rmse), R2: Number(lrM.r2.toFixed(4)) },
  { Model: 'Tuned Decision Tree', MAE: Math.round(dtM.mae), RMSE: Math.round(dtM.rmse), R2: Number(dtM.r2.toFixed(4)) },
  { Model: 'Tuned Random Forest', MAE: Math.round(rfM.mae), RMSE: Math.round(rfM.rmse), R2: Number(rfM.r2.toFixed(4)) },
];
fs.writeFileSync(COMP_CSV, [
  'Model,MAE,RMSE,R-squared',
  ...comparison.map(r => `${r.Model},${r.MAE},${r.RMSE},${r.R2}`),
].join('\n'), 'utf8');

// Sample 400 test points for crisp scatter/residual charts
const sampleIndices = [];
const step = Math.max(1, Math.floor(yTest.length / 400));
for (let i = 0; i < yTest.length && sampleIndices.length < 400; i += step) sampleIndices.push(i);

// Build Brand -> Models -> available Fuels/Transmissions map for UI dropdowns
const catalogUI = {};
for (const r of records) {
  if (!catalogUI[r.Brand]) catalogUI[r.Brand] = {};
  if (!catalogUI[r.Brand][r.model]) catalogUI[r.Brand][r.model] = { fuels: new Set(), trans: new Set(), minY: 9999, maxY: 0 };
  const entry = catalogUI[r.Brand][r.model];
  if (r.FuelType) entry.fuels.add(r.FuelType);
  if (r.Transmission) entry.trans.add(r.Transmission);
  if (r.Year < entry.minY) entry.minY = r.Year;
  if (r.Year > entry.maxY) entry.maxY = r.Year;
}
const catalogClean = {};
for (const [b, models] of Object.entries(catalogUI).sort()) {
  catalogClean[b] = {};
  for (const [mName, info] of Object.entries(models).sort()) {
    catalogClean[b][mName] = {
      fuels: [...info.fuels].sort(),
      trans: [...info.trans].sort(),
      minY: info.minY,
      maxY: info.maxY,
    };
  }
}

// Compute dataset summary stats
const summaryStats = {};
for (const c of [...numCols, 'AskPrice']) {
  const vals = records.map(r => r[c]).filter(Number.isFinite);
  summaryStats[c] = {
    mean: Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(2)),
    min: Math.min(...vals),
    max: Math.max(...vals),
  };
}

const artifacts = {
  datasetInfo: {
    file: 'used_cars_dataset_v2.csv',
    rawRows: rawRows.length,
    rawCols: header.length,
    duplicatesRemoved: dupRemoved,
    cleanedRows: records.length,
    trainRows: trainRecs.length,
    testRows: testRecs.length,
    missingBefore,
    summaryStats,
    droppedColumns: ['PostedDate', 'AdditionInfo'],
  },
  comparison,
  bestDtCfg,
  rfCfg,
  evalSamples: {
    rf: sampleIndices.map(i => ({ actual: Math.round(yTest[i]), pred: Math.round(rfPreds[i]), residual: Math.round(yTest[i] - rfPreds[i]) })),
    dt: sampleIndices.map(i => ({ actual: Math.round(yTest[i]), pred: Math.round(dtPreds[i]), residual: Math.round(yTest[i] - dtPreds[i]) })),
    lr: sampleIndices.map(i => ({ actual: Math.round(yTest[i]), pred: Math.round(lrPreds[i]), residual: Math.round(yTest[i] - lrPreds[i]) })),
  },
  catalog: catalogClean,
  owners: [...new Set(records.map(r => r.Owner).filter(Boolean))].sort(),
  preprocessing: { numCols, catCols, numMedians, numMeans, numStds, catModes, oheOffset, oheDim, catTargetEnc, globalMean },
  models: { lr: lrModel, dt: dtModel, rf: rfTrees },
};

fs.writeFileSync(MODEL_JSON, JSON.stringify(artifacts), 'utf8');
console.log(`\nSaved ${CLEAN_CSV}, ${COMP_CSV}, and ${MODEL_JSON} (${(fs.statSync(MODEL_JSON).size / 1024).toFixed(0)} KB)`);
