export function fmt(num) {
	if (!Number.isFinite(num)) return "—";
	if (Math.abs(num) >= 1000) return num.toFixed(0);
	if (Math.abs(num) >= 10) return num.toFixed(3);
	return num.toFixed(4);
}

export function argMax(arr) {
	let best = 0;
	for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
	return best;
}

export function uniqueClasses(rows) {
	const set = new Set(rows.map((r) => r.class));
	return [...set].sort((a, b) => a - b);
}

export function oneHot(labels, classes) {
	const idx = new Map(classes.map((c, i) => [c, i]));
	return labels.map((y) => {
		const arr = new Array(classes.length).fill(0);
		arr[idx.get(y)] = 1;
		return arr;
	});
}

export function accuracyFromPreds(yTrue, yPred) {
	let ok = 0;
	for (let i = 0; i < yTrue.length; i++) if (yTrue[i] === yPred[i]) ok++;
	return ok / yTrue.length;
}

export function mse(yTrue, yPred) {
	let s = 0;
	for (let i = 0; i < yTrue.length; i++) {
		const d = yTrue[i] - yPred[i];
		s += d * d;
	}
	return s / yTrue.length;
}

export function r2(yTrue, yPred) {
	const mean = yTrue.reduce((a, b) => a + b, 0) / yTrue.length;
	let ssTot = 0;
	let ssRes = 0;
	for (let i = 0; i < yTrue.length; i++) {
		ssTot += (yTrue[i] - mean) ** 2;
		ssRes += (yTrue[i] - yPred[i]) ** 2;
	}
	return 1 - ssRes / (ssTot || 1e-12);
}

export function normalize2D(points) {
	const xs = points.map((p) => p[0]);
	const ys = points.map((p) => p[1]);
	const minX = Math.min(...xs),
		maxX = Math.max(...xs);
	const minY = Math.min(...ys),
		maxY = Math.max(...ys);

	const padX = (maxX - minX) * 0.15 || 1;
	const padY = (maxY - minY) * 0.15 || 1;

	return {
		minX: minX - padX,
		maxX: maxX + padX,
		minY: minY - padY,
		maxY: maxY + padY,
	};
}

export function makeBoundaryGrid(bounds, n) {
	const xs = [];
	const ys = [];

	for (let i = 0; i < n; i++) {
		xs.push(bounds.minX + (bounds.maxX - bounds.minX) * (i / (n - 1)));
		ys.push(bounds.minY + (bounds.maxY - bounds.minY) * (i / (n - 1)));
	}

	const grid = [];
	for (let j = 0; j < n; j++) {
		for (let i = 0; i < n; i++) {
			grid.push([xs[i], ys[j]]);
		}
	}

	return { xs, ys, grid };
}

export function predictDecisionBoundaryJS(modelPredict, bounds, gridN) {
	const grid = makeBoundaryGrid(bounds, gridN);
	const preds = grid.grid.map((pt) => modelPredict(pt));
	return { grid, preds };
}
