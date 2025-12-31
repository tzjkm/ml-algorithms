import { getUI } from "./uiElements.js";
import { ALGORITHMS, requiredColumns } from "./constants.js";
import { createState } from "./state.js";
import { parseData } from "./data.js";
import { fmt, normalize2D, predictDecisionBoundaryJS, uniqueClasses, makeBoundaryGrid, argMax } from "./utils.js";
import {
	initPlots,
	plotRegression,
	plot2DPoints,
	plotDecisionBoundary,
	plotClusters,
	plotHistory,
	clearHistory,
} from "./plot.js";
import {
	trainKNN,
	trainGaussianNB,
	trainDecisionStump,
	trainRandomForestStumps,
	kmeans,
} from "./models/classicModels.js";
import {
	trainLinearRegressionTF,
	trainLogisticRegressionTF,
	trainLinearSVMTF,
	trainNeuralNetTF,
} from "./models/tfjsModels.js";
import {
	presetRegressionLine,
	presetRegressionCurve,
	presetClfBlobs,
	presetClfXor,
	presetClf3Class,
	presetClusterBlobs,
} from "./presets.js";
import { mountHelpCard } from "./helpUI.js";

const ui = getUI();
const state = createState();

function setStatus(text) {
	ui.statusText.textContent = text;
}

function setError(text) {
	ui.errorText.textContent = text || "";
}

function setMetrics(items) {
	ui.metricsGrid.innerHTML = "";
	for (const { k, v } of items) {
		const card = document.createElement("div");
		card.className = "metric";

		const kEl = document.createElement("div");
		kEl.className = "metric__k";
		kEl.textContent = k;

		const vEl = document.createElement("div");
		vEl.className = "metric__v";
		vEl.textContent = v;

		card.appendChild(kEl);
		card.appendChild(vEl);
		ui.metricsGrid.appendChild(card);
	}
}

function showError(e) {
	console.error(e);
	setStatus("Error.");
	setError(String(e?.message || e));
}

function algorithmSpec() {
	return ALGORITHMS[ui.algorithm.value] || ALGORITHMS.linear_regression;
}

function updateNotes() {
	const spec = algorithmSpec();
	const cols = requiredColumns(spec);
	const readable = cols.join(", ");
	const hint =
		spec.kind === "regression"
			? "Regression expects numeric y."
			: spec.kind === "classification"
			? "Classification expects integer class labels (e.g., 0/1/2)."
			: "Clustering ignores labels; only x1,x2 are used.";

	ui.notes.textContent = `${spec.label}. Required columns: ${readable}. ${hint}`;
}

function addEmptyRow() {
	const row = {};
	for (const col of state.columns) row[col] = "";
	state.rows.push(row);
}

function renderTable() {
	ui.dataHeaderRow.innerHTML = "";

	for (const col of state.columns) {
		const th = document.createElement("th");
		th.textContent = col;
		ui.dataHeaderRow.appendChild(th);
	}

	const th = document.createElement("th");
	th.textContent = "remove";
	ui.dataHeaderRow.appendChild(th);

	ui.dataBody.innerHTML = "";

	for (let r = 0; r < state.rows.length; r++) {
		const tr = document.createElement("tr");

		for (const col of state.columns) {
			const td = document.createElement("td");
			const input = document.createElement("input");
			input.className = "cellInput";
			input.value = state.rows[r][col] ?? "";
			input.placeholder = col;
			input.addEventListener("input", () => {
				state.rows[r][col] = input.value;
				debounceTrain();
			});
			td.appendChild(input);
			tr.appendChild(td);
		}

		const tdRemove = document.createElement("td");
		const btn = document.createElement("button");
		btn.className = "iconBtn";
		btn.textContent = "✕";
		btn.title = "Remove row";
		btn.addEventListener("click", () => {
			state.rows.splice(r, 1);
			renderTable();
			debounceTrain();
		});
		tdRemove.appendChild(btn);
		tr.appendChild(tdRemove);

		ui.dataBody.appendChild(tr);
	}
}

function renderHyperparams() {
	const spec = algorithmSpec();
	ui.hyperparams.innerHTML = "";

	const fields = [];

	if (ui.algorithm.value === "linear_regression") {
		fields.push({ id: "epochs", label: "Epochs", type: "number", value: 200, min: 10, max: 2000, step: 10 });
		fields.push({
			id: "lr",
			label: "Learning rate",
			type: "number",
			value: 0.05,
			min: 0.0001,
			max: 1,
			step: 0.0001,
		});
	}

	if (ui.algorithm.value === "logistic_regression") {
		fields.push({ id: "epochs", label: "Epochs", type: "number", value: 200, min: 10, max: 2000, step: 10 });
		fields.push({
			id: "lr",
			label: "Learning rate",
			type: "number",
			value: 0.15,
			min: 0.0001,
			max: 1,
			step: 0.0001,
		});
	}

	if (ui.algorithm.value === "svm_linear") {
		fields.push({ id: "epochs", label: "Epochs", type: "number", value: 250, min: 10, max: 2000, step: 10 });
		fields.push({
			id: "lr",
			label: "Learning rate",
			type: "number",
			value: 0.05,
			min: 0.0001,
			max: 1,
			step: 0.0001,
		});
		fields.push({
			id: "C",
			label: "C (regularization)",
			type: "number",
			value: 1.0,
			min: 0.01,
			max: 50,
			step: 0.01,
		});
	}

	if (ui.algorithm.value === "neural_net") {
		fields.push({ id: "epochs", label: "Epochs", type: "number", value: 200, min: 10, max: 3000, step: 10 });
		fields.push({
			id: "lr",
			label: "Learning rate",
			type: "number",
			value: 0.03,
			min: 0.0001,
			max: 1,
			step: 0.0001,
		});
		fields.push({ id: "hidden", label: "Hidden units", type: "number", value: 16, min: 2, max: 128, step: 1 });
	}

	if (ui.algorithm.value === "knn") {
		fields.push({ id: "k", label: "k", type: "number", value: 5, min: 1, max: 50, step: 1 });
		fields.push({
			id: "weighted",
			label: "Weighted",
			type: "select",
			value: "on",
			options: [
				["on", "On"],
				["off", "Off"],
			],
		});
	}

	if (ui.algorithm.value === "kmeans") {
		fields.push({ id: "k", label: "k (clusters)", type: "number", value: 3, min: 2, max: 10, step: 1 });
		fields.push({ id: "iters", label: "Iterations", type: "number", value: 20, min: 1, max: 200, step: 1 });
	}

	if (ui.algorithm.value === "naive_bayes") {
		fields.push({
			id: "varSmoothing",
			label: "Var smoothing",
			type: "number",
			value: 1e-6,
			min: 1e-12,
			max: 1e-1,
			step: 1e-6,
		});
	}

	if (ui.algorithm.value === "decision_stump") {
		fields.push({
			id: "criterion",
			label: "Criterion",
			type: "select",
			value: "gini",
			options: [
				["gini", "Gini"],
				["entropy", "Entropy"],
			],
		});
	}

	if (ui.algorithm.value === "random_forest_stumps") {
		fields.push({ id: "trees", label: "Trees", type: "number", value: 25, min: 3, max: 200, step: 1 });
		fields.push({
			id: "criterion",
			label: "Criterion",
			type: "select",
			value: "gini",
			options: [
				["gini", "Gini"],
				["entropy", "Entropy"],
			],
		});
		fields.push({
			id: "sampleRate",
			label: "Sample rate",
			type: "number",
			value: 0.8,
			min: 0.2,
			max: 1.0,
			step: 0.05,
		});
	}

	if (spec.kind === "classification" || spec.kind === "clustering") {
		fields.push({ id: "grid", label: "Boundary grid", type: "number", value: 70, min: 30, max: 180, step: 5 });
	}

	if (fields.length === 0) {
		ui.hyperparams.innerHTML =
			'<div class="note" style="grid-column: 1 / -1;">No hyperparameters for this model.</div>';
		return;
	}

	for (const f of fields) {
		const wrapper = document.createElement("div");
		wrapper.className = "field";

		const label = document.createElement("label");
		label.className = "label";
		label.setAttribute("for", `hp_${f.id}`);
		label.textContent = f.label;

		let input;
		if (f.type === "select") {
			input = document.createElement("select");
			input.className = "select";
			for (const [val, name] of f.options) {
				const opt = document.createElement("option");
				opt.value = val;
				opt.textContent = name;
				if (String(val) === String(f.value)) opt.selected = true;
				input.appendChild(opt);
			}
		} else {
			input = document.createElement("input");
			input.className = "cellInput";
			input.type = f.type;
			input.value = f.value;
			if (f.min !== undefined) input.min = f.min;
			if (f.max !== undefined) input.max = f.max;
			if (f.step !== undefined) input.step = f.step;
		}

		input.id = `hp_${f.id}`;
		input.addEventListener("input", debounceTrain);
		input.addEventListener("change", debounceTrain);

		wrapper.appendChild(label);
		wrapper.appendChild(input);
		ui.hyperparams.appendChild(wrapper);
	}
}

function getHP(id, fallback) {
	const hp = document.getElementById(`hp_${id}`);
	if (!hp) return fallback;
	if (hp.tagName.toLowerCase() === "select") return hp.value;
	const num = Number(hp.value);
	return Number.isFinite(num) ? num : fallback;
}

function resetDataForAlgorithm() {
	const spec = algorithmSpec();
	state.columns = requiredColumns(spec);
	if (state.rows.length === 0) {
		for (let i = 0; i < 8; i++) addEmptyRow();
	} else {
		state.rows = state.rows.map((row) => {
			const next = {};
			for (const c of state.columns) next[c] = row[c] ?? "";
			return next;
		});
	}
	renderTable();
	updateNotes();
	renderHyperparams();
	debounceTrain();
}

function clearDataUI() {
	state.rows = [];
	for (let i = 0; i < 8; i++) addEmptyRow();
	renderTable();
	debounceTrain();
}

function debounceTrain() {
	if (ui.autoTrain.value !== "on") return;
	clearTimeout(state.debounce);
	state.debounce = setTimeout(() => trainAndRender().catch((e) => showError(e)), 250);
}

async function trainAndRender() {
	setError("");
	setStatus("Validating data…");

	const spec = algorithmSpec();
	const parsed = parseData(state, spec);
	const rows = parsed.rows;

	setMetrics([]);

	if (spec.kind === "regression") {
		setStatus("Training Linear Regression…");
		const out = await trainLinearRegressionTF(ui, state, rows, getHP);

		setStatus("Trained. Rendering…");
		plotRegression(ui, rows, out.lineFn);
		plotHistory(ui, out.history);
		setMetrics([
			{ k: "MSE", v: fmt(out.metrics.mse) },
			{ k: "R²", v: fmt(out.metrics.r2) },
		]);
		setStatus("Ready.");
		return;
	}

	if (spec.kind === "classification") {
		const points = rows.map((r) => [r.x1, r.x2]);
		const bounds = normalize2D(points);
		const gridN = Math.floor(getHP("grid", 70));
		const classes = uniqueClasses(rows);

		if (ui.algorithm.value === "logistic_regression") {
			setStatus("Training Logistic Regression…");
			const modelOut = await trainLogisticRegressionTF(ui, state, rows, getHP);
			const grid = makeBoundaryGrid(bounds, gridN);
			const predGrid = await tf.tidy(async () => {
				const x = tf.tensor2d(grid.grid, [grid.grid.length, 2]);
				const probs = modelOut.model.predict(x);
				const p = await probs.data();
				x.dispose();
				probs.dispose();
				return Array.from(p).map((v) => (v >= 0.5 ? 1 : 0));
			});

			plotDecisionBoundary(ui, bounds, grid, predGrid, plot2DPoints(rows, classes, "class"));
			plotHistory(ui, modelOut.history);
			setMetrics([
				{ k: "Accuracy (train)", v: fmt(modelOut.metrics.accuracy) },
				{ k: "Loss", v: fmt(modelOut.metrics.loss) },
			]);
			setStatus("Ready.");
			return;
		}

		if (ui.algorithm.value === "svm_linear") {
			setStatus("Training Linear SVM…");
			const modelOut = await trainLinearSVMTF(ui, state, rows, getHP);
			const { grid, preds } = predictDecisionBoundaryJS((pt) => modelOut.predict(pt), bounds, gridN);
			const classToIndex = new Map(classes.map((c, i) => [c, i]));
			const predIdx = preds.map((c) => classToIndex.get(c));

			plotDecisionBoundary(ui, bounds, grid, predIdx, plot2DPoints(rows, classes, "class"));
			plotHistory(ui, modelOut.history);
			setMetrics([
				{ k: "Accuracy (train)", v: fmt(modelOut.metrics.accuracy) },
				{ k: "Loss", v: fmt(modelOut.metrics.loss) },
			]);
			setStatus("Ready.");
			return;
		}

		if (ui.algorithm.value === "neural_net") {
			setStatus("Training Neural Network…");
			const modelOut = await trainNeuralNetTF(ui, state, rows, getHP);
			const grid = makeBoundaryGrid(bounds, gridN);
			const predGrid = await tf.tidy(async () => {
				const x = tf.tensor2d(grid.grid, [grid.grid.length, 2]);
				const probs = modelOut.model.predict(x);
				const p = await probs.array();
				x.dispose();
				probs.dispose();
				return p.map((row) => argMax(row));
			});

			plotDecisionBoundary(ui, bounds, grid, predGrid, plot2DPoints(rows, classes, "class"));
			plotHistory(ui, modelOut.history);
			setMetrics([
				{ k: "Accuracy (train)", v: fmt(modelOut.metrics.accuracy) },
				{ k: "Loss", v: fmt(modelOut.metrics.loss) },
			]);
			setStatus("Ready.");
			return;
		}

		if (ui.algorithm.value === "knn") {
			setStatus("Training KNN…");
			const modelOut = trainKNN(rows, getHP);
			const { grid, preds } = predictDecisionBoundaryJS(modelOut.predict, bounds, gridN);
			const classToIndex = new Map(classes.map((c, i) => [c, i]));
			const predIdx = preds.map((c) => classToIndex.get(c));

			plotDecisionBoundary(ui, bounds, grid, predIdx, plot2DPoints(rows, classes, "class"));
			clearHistory(ui);
			setMetrics([
				{ k: "Accuracy (LOO)", v: fmt(modelOut.metrics.accuracy) },
				{ k: "k", v: String(Math.floor(getHP("k", 5))) },
			]);
			setStatus("Ready.");
			return;
		}

		if (ui.algorithm.value === "naive_bayes") {
			setStatus("Training Naive Bayes…");
			const modelOut = trainGaussianNB(rows, getHP);
			const { grid, preds } = predictDecisionBoundaryJS(modelOut.predict, bounds, gridN);
			const classToIndex = new Map(classes.map((c, i) => [c, i]));
			const predIdx = preds.map((c) => classToIndex.get(c));

			plotDecisionBoundary(ui, bounds, grid, predIdx, plot2DPoints(rows, classes, "class"));
			clearHistory(ui);
			setMetrics([
				{ k: "Accuracy (train)", v: fmt(modelOut.metrics.accuracy) },
				{ k: "Var smoothing", v: fmt(getHP("varSmoothing", 1e-6)) },
			]);
			setStatus("Ready.");
			return;
		}

		if (ui.algorithm.value === "decision_stump") {
			setStatus("Training Decision Stump…");
			const modelOut = trainDecisionStump(rows, getHP);
			const { grid, preds } = predictDecisionBoundaryJS(modelOut.predict, bounds, gridN);
			const classToIndex = new Map(classes.map((c, i) => [c, i]));
			const predIdx = preds.map((c) => classToIndex.get(c));

			plotDecisionBoundary(ui, bounds, grid, predIdx, plot2DPoints(rows, classes, "class"));
			clearHistory(ui);
			setMetrics([
				{ k: "Accuracy (train)", v: fmt(modelOut.metrics.accuracy) },
				{ k: "Split score", v: fmt(modelOut.metrics.splitScore) },
			]);
			setStatus("Ready.");
			return;
		}

		if (ui.algorithm.value === "random_forest_stumps") {
			setStatus("Training Random Forest…");
			const modelOut = trainRandomForestStumps(rows, getHP);
			const { grid, preds } = predictDecisionBoundaryJS(modelOut.predict, bounds, gridN);
			const classToIndex = new Map(classes.map((c, i) => [c, i]));
			const predIdx = preds.map((c) => classToIndex.get(c));

			plotDecisionBoundary(ui, bounds, grid, predIdx, plot2DPoints(rows, classes, "class"));
			clearHistory(ui);
			setMetrics([
				{ k: "Accuracy (train)", v: fmt(modelOut.metrics.accuracy) },
				{ k: "Trees", v: String(modelOut.metrics.trees) },
			]);
			setStatus("Ready.");
			return;
		}

		throw new Error("Unsupported classification algorithm.");
	}

	if (spec.kind === "clustering") {
		const points = rows.map((r) => [r.x1, r.x2]);
		const bounds = normalize2D(points);
		const gridN = Math.floor(getHP("grid", 70));

		setStatus("Training K-Means…");

		const k = Math.floor(getHP("k", 3));
		const iters = Math.floor(getHP("iters", 20));
		const out = kmeans(points, k, iters);

		const rowsWithCluster = rows.map((r, i) => ({ ...r, cluster: out.assignments[i] }));
		const grid = makeBoundaryGrid(bounds, gridN);
		const clusterGrid = grid.grid.map((pt) => out.predict(pt));

		plotClusters(ui, bounds, grid, clusterGrid, plot2DPoints(rowsWithCluster, [], "cluster"), out.centroids);
		clearHistory(ui);
		setMetrics([
			{ k: "Inertia", v: fmt(out.inertia) },
			{ k: "k", v: String(k) },
		]);
		setStatus("Ready.");
		return;
	}
}

function loadPreset() {
	const preset = ui.datasetPreset.value;
	if (!preset) return;

	let rows;
	if (preset === "reg_line") {
		ui.algorithm.value = "linear_regression";
		resetDataForAlgorithm();
		rows = presetRegressionLine();
	} else if (preset === "reg_curve") {
		ui.algorithm.value = "linear_regression";
		resetDataForAlgorithm();
		rows = presetRegressionCurve();
	} else if (preset === "clf_blobs") {
		ui.algorithm.value = "logistic_regression";
		resetDataForAlgorithm();
		rows = presetClfBlobs();
	} else if (preset === "clf_xor") {
		ui.algorithm.value = "neural_net";
		resetDataForAlgorithm();
		rows = presetClfXor();
	} else if (preset === "clf_3class") {
		ui.algorithm.value = "neural_net";
		resetDataForAlgorithm();
		rows = presetClf3Class();
	} else if (preset === "clu_blobs") {
		ui.algorithm.value = "kmeans";
		resetDataForAlgorithm();
		rows = presetClusterBlobs();
	}

	if (!rows) return;

	state.rows = rows;
	renderTable();
	debounceTrain();
}

function setStopHandlers() {
	ui.stop.addEventListener("click", () => {
		state.training.stopRequested = true;
		setStatus("Stop requested…");
	});
}

function wireEvents() {
	ui.algorithm.addEventListener("change", () => {
		setError("");
		setStatus("Ready.");
		resetDataForAlgorithm();
	});

	ui.addRow.addEventListener("click", () => {
		addEmptyRow();
		renderTable();
	});

	ui.clearData.addEventListener("click", () => clearDataUI());
	ui.usePreset.addEventListener("click", () => loadPreset());
	ui.train.addEventListener("click", () => trainAndRender().catch((e) => showError(e)));
}

function bootstrap() {
	initPlots(ui);
	mountHelpCard();
	setStopHandlers();
	ui.algorithm.value = "linear_regression";
	resetDataForAlgorithm();
	setMetrics([]);
	setStatus("Ready.");
}

bootstrap();
wireEvents();
