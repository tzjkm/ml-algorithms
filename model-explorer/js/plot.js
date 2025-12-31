import { fmt } from "./utils.js";

export function initPlots(ui) {
	Plotly.newPlot(
		ui.plot,
		[],
		{
			paper_bgcolor: "rgba(0,0,0,0)",
			plot_bgcolor: "rgba(0,0,0,0)",
			margin: { l: 50, r: 10, t: 10, b: 45 },
			font: { color: "rgba(231,238,252,0.92)" },
		},
		{ displayModeBar: false, responsive: true }
	);

	Plotly.newPlot(
		ui.history,
		[],
		{
			paper_bgcolor: "rgba(0,0,0,0)",
			plot_bgcolor: "rgba(0,0,0,0)",
			margin: { l: 42, r: 10, t: 10, b: 35 },
			font: { color: "rgba(231,238,252,0.92)" },
		},
		{ displayModeBar: false, responsive: true }
	);
}

export function plotHistory(ui, history) {
	const trace = {
		x: history.x,
		y: history.y,
		type: "scatter",
		mode: "lines",
		line: { width: 2, color: "rgba(94,160,255,0.95)" },
	};

	const layout = {
		paper_bgcolor: "rgba(0,0,0,0)",
		plot_bgcolor: "rgba(0,0,0,0)",
		margin: { l: 42, r: 10, t: 10, b: 35 },
		xaxis: { title: "step", gridcolor: "rgba(255,255,255,0.08)", zerolinecolor: "rgba(255,255,255,0.08)" },
		yaxis: { title: "loss", gridcolor: "rgba(255,255,255,0.08)", zerolinecolor: "rgba(255,255,255,0.08)" },
		font: { color: "rgba(231,238,252,0.92)" },
	};

	Plotly.react(ui.history, [trace], layout, { displayModeBar: false, responsive: true });
}

export function clearHistory(ui) {
	Plotly.react(
		ui.history,
		[],
		{ paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)" },
		{ displayModeBar: false, responsive: true }
	);
}

export function plotRegression(ui, rows, lineFn) {
	const xs = rows.map((r) => r.x);
	const ys = rows.map((r) => r.y);

	const minX = Math.min(...xs);
	const maxX = Math.max(...xs);
	const pad = (maxX - minX) * 0.2 || 1;

	const gridX = [];
	const gridY = [];
	for (let i = 0; i < 120; i++) {
		const x = minX - pad + (maxX - minX + 2 * pad) * (i / 119);
		gridX.push(x);
		gridY.push(lineFn(x));
	}

	const traces = [
		{
			x: xs,
			y: ys,
			type: "scatter",
			mode: "markers",
			marker: { size: 9, color: "rgba(114,241,184,0.95)" },
			name: "data",
		},
		{
			x: gridX,
			y: gridY,
			type: "scatter",
			mode: "lines",
			line: { width: 3, color: "rgba(94,160,255,0.95)" },
			name: "prediction",
		},
	];

	const layout = {
		paper_bgcolor: "rgba(0,0,0,0)",
		plot_bgcolor: "rgba(0,0,0,0)",
		margin: { l: 50, r: 10, t: 10, b: 45 },
		xaxis: { title: "x", gridcolor: "rgba(255,255,255,0.08)", zerolinecolor: "rgba(255,255,255,0.08)" },
		yaxis: { title: "y", gridcolor: "rgba(255,255,255,0.08)", zerolinecolor: "rgba(255,255,255,0.08)" },
		font: { color: "rgba(231,238,252,0.92)" },
		legend: { orientation: "h" },
	};

	Plotly.react(ui.plot, traces, layout, { displayModeBar: false, responsive: true });
}

export function plot2DPoints(rows, classes, colorBy = "class") {
	const traces = [];

	if (colorBy === "class") {
		for (const c of classes) {
			const pts = rows.filter((r) => r.class === c);
			traces.push({
				x: pts.map((p) => p.x1),
				y: pts.map((p) => p.x2),
				type: "scatter",
				mode: "markers",
				name: `class ${c}`,
				marker: { size: 9 },
			});
		}
	} else if (colorBy === "cluster") {
		const maxK = Math.max(...rows.map((r) => r.cluster));
		for (let k = 0; k <= maxK; k++) {
			const pts = rows.filter((r) => r.cluster === k);
			traces.push({
				x: pts.map((p) => p.x1),
				y: pts.map((p) => p.x2),
				type: "scatter",
				mode: "markers",
				name: `cluster ${k}`,
				marker: { size: 9 },
			});
		}
	}

	return traces;
}

export function plotDecisionBoundary(ui, bounds, grid, predGrid, pointTraces) {
	const n = grid.xs.length;
	const z = [];
	for (let j = 0; j < n; j++) {
		const row = [];
		for (let i = 0; i < n; i++) row.push(predGrid[j * n + i]);
		z.push(row);
	}

	const heat = {
		x: grid.xs,
		y: grid.ys,
		z,
		type: "heatmap",
		opacity: 0.4,
		showscale: false,
		hoverinfo: "skip",
		colorscale: "Viridis",
	};

	const traces = [heat, ...pointTraces];

	const layout = {
		paper_bgcolor: "rgba(0,0,0,0)",
		plot_bgcolor: "rgba(0,0,0,0)",
		margin: { l: 52, r: 10, t: 10, b: 45 },
		xaxis: {
			title: "x1",
			range: [bounds.minX, bounds.maxX],
			gridcolor: "rgba(255,255,255,0.08)",
			zerolinecolor: "rgba(255,255,255,0.08)",
		},
		yaxis: {
			title: "x2",
			range: [bounds.minY, bounds.maxY],
			gridcolor: "rgba(255,255,255,0.08)",
			zerolinecolor: "rgba(255,255,255,0.08)",
		},
		font: { color: "rgba(231,238,252,0.92)" },
		legend: { orientation: "h" },
	};

	Plotly.react(ui.plot, traces, layout, { displayModeBar: false, responsive: true });
}

export function plotClusters(ui, bounds, grid, clusterGrid, pointTraces, centroids) {
	const n = grid.xs.length;
	const z = [];
	for (let j = 0; j < n; j++) {
		const row = [];
		for (let i = 0; i < n; i++) row.push(clusterGrid[j * n + i]);
		z.push(row);
	}

	const heat = {
		x: grid.xs,
		y: grid.ys,
		z,
		type: "heatmap",
		opacity: 0.35,
		showscale: false,
		hoverinfo: "skip",
		colorscale: "Portland",
	};

	const centroidTrace = {
		x: centroids.map((c) => c[0]),
		y: centroids.map((c) => c[1]),
		type: "scatter",
		mode: "markers",
		name: "centroids",
		marker: { size: 14, symbol: "x", color: "rgba(255,255,255,0.95)" },
	};

	const traces = [heat, ...pointTraces, centroidTrace];

	const layout = {
		paper_bgcolor: "rgba(0,0,0,0)",
		plot_bgcolor: "rgba(0,0,0,0)",
		margin: { l: 52, r: 10, t: 10, b: 45 },
		xaxis: {
			title: "x1",
			range: [bounds.minX, bounds.maxX],
			gridcolor: "rgba(255,255,255,0.08)",
			zerolinecolor: "rgba(255,255,255,0.08)",
		},
		yaxis: {
			title: "x2",
			range: [bounds.minY, bounds.maxY],
			gridcolor: "rgba(255,255,255,0.08)",
			zerolinecolor: "rgba(255,255,255,0.08)",
		},
		font: { color: "rgba(231,238,252,0.92)" },
		legend: { orientation: "h" },
	};

	Plotly.react(ui.plot, traces, layout, { displayModeBar: false, responsive: true });
}

export function statusText(epoch, epochs, loss) {
	return `Training… epoch ${epoch}/${epochs} | loss ${fmt(loss)}`;
}
