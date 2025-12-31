export const el = (id) => document.getElementById(id);

export function getUI() {
	return {
		datasetPreset: el("datasetPreset"),
		algorithm: el("algorithm"),
		autoTrain: el("autoTrain"),
		hyperparams: el("hyperparams"),
		addRow: el("addRow"),
		clearData: el("clearData"),
		usePreset: el("usePreset"),
		train: el("train"),
		stop: el("stop"),
		statusText: el("statusText"),
		errorText: el("errorText"),
		notes: el("notes"),
		dataHeaderRow: el("dataHeaderRow"),
		dataBody: el("dataBody"),
		metricsGrid: el("metricsGrid"),
		plot: el("plot"),
		history: el("history"),
	};
}
