export function presetRegressionLine() {
	const rows = [];
	for (let i = 0; i < 18; i++) {
		const x = -5 + (10 * i) / 17;
		const y = 2.3 * x + 1.1 + (Math.random() - 0.5) * 1.4;
		rows.push({ x: x.toFixed(3), y: y.toFixed(3) });
	}
	return rows;
}

export function presetRegressionCurve() {
	const rows = [];
	for (let i = 0; i < 22; i++) {
		const x = -3 + (6 * i) / 21;
		const y = x * x - 1.5 + (Math.random() - 0.5) * 0.9;
		rows.push({ x: x.toFixed(3), y: y.toFixed(3) });
	}
	return rows;
}

export function presetClfBlobs() {
	const rows = [];
	for (let i = 0; i < 24; i++) {
		const c = i < 12 ? 0 : 1;
		const cx = c === 0 ? -1.5 : 1.7;
		const cy = c === 0 ? -1.0 : 1.4;
		const x1 = cx + (Math.random() - 0.5) * 1.2;
		const x2 = cy + (Math.random() - 0.5) * 1.2;
		rows.push({ x1: x1.toFixed(3), x2: x2.toFixed(3), class: String(c) });
	}
	return rows;
}

export function presetClfXor() {
	const rows = [];
	for (let i = 0; i < 28; i++) {
		const x1 = (Math.random() - 0.5) * 4;
		const x2 = (Math.random() - 0.5) * 4;
		const c = x1 * x2 >= 0 ? 0 : 1;
		rows.push({ x1: x1.toFixed(3), x2: x2.toFixed(3), class: String(c) });
	}
	return rows;
}

export function presetClf3Class() {
	const centers = [
		[-2.2, 0.0],
		[2.2, 0.0],
		[0.0, 2.5],
	];
	const rows = [];
	for (let i = 0; i < 36; i++) {
		const c = i % 3;
		const [cx, cy] = centers[c];
		const x1 = cx + (Math.random() - 0.5) * 1.4;
		const x2 = cy + (Math.random() - 0.5) * 1.4;
		rows.push({ x1: x1.toFixed(3), x2: x2.toFixed(3), class: String(c) });
	}
	return rows;
}

export function presetClusterBlobs() {
	const centers = [
		[-2.0, -1.5],
		[2.2, -1.0],
		[0.0, 2.4],
	];
	const rows = [];
	for (let i = 0; i < 45; i++) {
		const c = i % 3;
		const [cx, cy] = centers[c];
		const x1 = cx + (Math.random() - 0.5) * 1.5;
		const x2 = cy + (Math.random() - 0.5) * 1.5;
		rows.push({ x1: x1.toFixed(3), x2: x2.toFixed(3) });
	}
	return rows;
}
