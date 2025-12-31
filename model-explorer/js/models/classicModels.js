import { accuracyFromPreds, uniqueClasses } from "../utils.js";

export function trainKNN(rows, getHP) {
	const classes = uniqueClasses(rows);
	const k = Math.floor(getHP("k", 5));
	const weighted = getHP("weighted", "on") === "on";

	const data = rows.map((r) => ({ x: [r.x1, r.x2], y: r.class }));

	function predict(pt) {
		const dists = data
			.map((p) => {
				const dx = p.x[0] - pt[0];
				const dy = p.x[1] - pt[1];
				const d = Math.sqrt(dx * dx + dy * dy);
				return { y: p.y, d };
			})
			.sort((a, b) => a.d - b.d);

		const top = dists.slice(0, Math.min(k, dists.length));
		const scores = new Map();
		for (const c of classes) scores.set(c, 0);

		for (const n of top) {
			const w = weighted ? 1 / (n.d + 1e-9) : 1;
			scores.set(n.y, scores.get(n.y) + w);
		}

		let best = classes[0];
		for (const c of classes) if (scores.get(c) > scores.get(best)) best = c;
		return best;
	}

	const yTrue = rows.map((r) => r.class);
	const yPred = rows.map((r, i) => {
		const tmp = data[i];
		data.splice(i, 1);
		const p = predict([tmp.x[0], tmp.x[1]]);
		data.splice(i, 0, tmp);
		return p;
	});

	const acc = accuracyFromPreds(yTrue, yPred);
	return { classes, metrics: { accuracy: acc }, predict };
}

export function trainGaussianNB(rows, getHP) {
	const classes = uniqueClasses(rows);
	const varSmoothing = getHP("varSmoothing", 1e-6);

	const byClass = new Map();
	for (const c of classes) byClass.set(c, []);
	for (const r of rows) byClass.get(r.class).push([r.x1, r.x2]);

	const stats = new Map();
	const total = rows.length;

	for (const c of classes) {
		const pts = byClass.get(c);
		const n = pts.length;

		const mean = [0, 0];
		for (const p of pts) {
			mean[0] += p[0];
			mean[1] += p[1];
		}
		mean[0] /= n;
		mean[1] /= n;

		const variance = [0, 0];
		for (const p of pts) {
			variance[0] += (p[0] - mean[0]) ** 2;
			variance[1] += (p[1] - mean[1]) ** 2;
		}
		variance[0] = variance[0] / n + varSmoothing;
		variance[1] = variance[1] / n + varSmoothing;

		stats.set(c, { prior: n / total, mean, variance });
	}

	function logGaussian(x, mean, variance) {
		const log2pi = Math.log(2 * Math.PI);
		let s = 0;
		for (let i = 0; i < x.length; i++) {
			const v = variance[i];
			s += -0.5 * (log2pi + Math.log(v)) - (x[i] - mean[i]) ** 2 / (2 * v);
		}
		return s;
	}

	function predict(pt) {
		let bestC = classes[0];
		let bestScore = -Infinity;

		for (const c of classes) {
			const st = stats.get(c);
			const score = Math.log(st.prior) + logGaussian(pt, st.mean, st.variance);
			if (score > bestScore) {
				bestScore = score;
				bestC = c;
			}
		}

		return bestC;
	}

	const yTrue = rows.map((r) => r.class);
	const yPred = rows.map((r) => predict([r.x1, r.x2]));
	const acc = accuracyFromPreds(yTrue, yPred);

	return { classes, metrics: { accuracy: acc }, predict };
}

function giniImpurity(labels) {
	const counts = new Map();
	for (const y of labels) counts.set(y, (counts.get(y) || 0) + 1);
	const n = labels.length;
	let sum = 0;
	for (const c of counts.values()) {
		const p = c / n;
		sum += p * p;
	}
	return 1 - sum;
}

function entropy(labels) {
	const counts = new Map();
	for (const y of labels) counts.set(y, (counts.get(y) || 0) + 1);
	const n = labels.length;
	let h = 0;
	for (const c of counts.values()) {
		const p = c / n;
		h -= p * Math.log2(p + 1e-12);
	}
	return h;
}

export function trainDecisionStump(rows, getHP) {
	const classes = uniqueClasses(rows);
	const criterion = getHP("criterion", "gini");
	const impurity = criterion === "entropy" ? entropy : giniImpurity;

	const xs = rows.map((r) => [r.x1, r.x2]);
	const ys = rows.map((r) => r.class);

	let best = null;

	for (let feature = 0; feature < 2; feature++) {
		const vals = xs.map((x) => x[feature]);
		const uniq = [...new Set(vals)].sort((a, b) => a - b);

		for (let i = 0; i < uniq.length; i++) {
			const t = uniq[i];
			const left = [];
			const right = [];

			for (let j = 0; j < xs.length; j++) {
				if (xs[j][feature] <= t) left.push(ys[j]);
				else right.push(ys[j]);
			}

			if (left.length === 0 || right.length === 0) continue;

			const score = (left.length / ys.length) * impurity(left) + (right.length / ys.length) * impurity(right);

			if (!best || score < best.score) {
				best = { feature, threshold: t, score, left, right };
			}
		}
	}

	if (!best) throw new Error("Could not find a split. Try more diverse points.");

	function majority(labels) {
		const counts = new Map();
		for (const y of labels) counts.set(y, (counts.get(y) || 0) + 1);
		let bestY = labels[0];
		for (const [y, c] of counts.entries()) if (c > (counts.get(bestY) || 0)) bestY = y;
		return bestY;
	}

	const leftLabel = majority(best.left);
	const rightLabel = majority(best.right);

	function predict(pt) {
		const v = pt[best.feature];
		return v <= best.threshold ? leftLabel : rightLabel;
	}

	const yTrue = ys;
	const yPred = xs.map((x) => predict(x));
	const acc = accuracyFromPreds(yTrue, yPred);

	return { classes, metrics: { accuracy: acc, splitScore: best.score }, stump: best, predict };
}

export function trainRandomForestStumps(rows, getHP) {
	const trees = Math.floor(getHP("trees", 25));
	const sampleRate = getHP("sampleRate", 0.8);
	const criterion = getHP("criterion", "gini");

	const models = [];
	for (let t = 0; t < trees; t++) {
		const n = Math.max(2, Math.floor(rows.length * sampleRate));
		const sample = [];
		for (let i = 0; i < n; i++) sample.push(rows[Math.floor(Math.random() * rows.length)]);

		const stump = trainDecisionStump(sample, (id, fallback) => {
			if (id === "criterion") return criterion;
			return getHP(id, fallback);
		});

		models.push(stump);
	}

	const classes = uniqueClasses(rows);

	function predict(pt) {
		const votes = new Map();
		for (const c of classes) votes.set(c, 0);

		for (const m of models) {
			const y = m.predict(pt);
			votes.set(y, votes.get(y) + 1);
		}

		let best = classes[0];
		for (const c of classes) if (votes.get(c) > votes.get(best)) best = c;
		return best;
	}

	const yTrue = rows.map((r) => r.class);
	const yPred = rows.map((r) => predict([r.x1, r.x2]));
	const acc = accuracyFromPreds(yTrue, yPred);

	return { classes, metrics: { accuracy: acc, trees }, predict };
}

export function kmeans(points, k, iters) {
	const centroids = [];
	const used = new Set();
	while (centroids.length < k) {
		const idx = Math.floor(Math.random() * points.length);
		if (used.has(idx)) continue;
		used.add(idx);
		centroids.push([points[idx][0], points[idx][1]]);
	}

	let assignments = new Array(points.length).fill(0);

	for (let it = 0; it < iters; it++) {
		for (let i = 0; i < points.length; i++) {
			let bestK = 0;
			let bestD = Infinity;
			for (let c = 0; c < k; c++) {
				const dx = points[i][0] - centroids[c][0];
				const dy = points[i][1] - centroids[c][1];
				const d = dx * dx + dy * dy;
				if (d < bestD) {
					bestD = d;
					bestK = c;
				}
			}
			assignments[i] = bestK;
		}

		const sums = new Array(k).fill(0).map(() => [0, 0, 0]);
		for (let i = 0; i < points.length; i++) {
			const c = assignments[i];
			sums[c][0] += points[i][0];
			sums[c][1] += points[i][1];
			sums[c][2] += 1;
		}

		for (let c = 0; c < k; c++) {
			if (sums[c][2] === 0) continue;
			centroids[c][0] = sums[c][0] / sums[c][2];
			centroids[c][1] = sums[c][1] / sums[c][2];
		}
	}

	let inertia = 0;
	for (let i = 0; i < points.length; i++) {
		const c = assignments[i];
		const dx = points[i][0] - centroids[c][0];
		const dy = points[i][1] - centroids[c][1];
		inertia += dx * dx + dy * dy;
	}

	function predict(pt) {
		let bestK = 0;
		let bestD = Infinity;
		for (let c = 0; c < centroids.length; c++) {
			const dx = pt[0] - centroids[c][0];
			const dy = pt[1] - centroids[c][1];
			const d = dx * dx + dy * dy;
			if (d < bestD) {
				bestD = d;
				bestK = c;
			}
		}
		return bestK;
	}

	return { centroids, assignments, inertia, predict };
}
