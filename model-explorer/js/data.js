import { requiredColumns } from "./constants.js";

export function parseData(state, spec) {
	const cols = requiredColumns(spec);

	const rows = [];
	for (const row of state.rows) {
		const parsed = {};
		let hasAny = false;

		for (const c of cols) {
			const raw = String(row[c] ?? "").trim();
			if (raw !== "") hasAny = true;

			if (raw === "") {
				parsed[c] = null;
				continue;
			}

			const val = Number(raw);
			if (!Number.isFinite(val)) {
				throw new Error(`Invalid value in column "${c}": "${raw}" is not a number.`);
			}

			parsed[c] = val;
		}

		if (!hasAny) continue;

		for (const c of cols) {
			if (parsed[c] === null) throw new Error(`Missing value in column "${c}".`);
		}

		if (spec.kind === "classification") {
			if (!Number.isInteger(parsed.class))
				throw new Error("Classification requires integer class labels (e.g., 0/1/2).");
		}

		rows.push(parsed);
	}

	if (rows.length === 0) throw new Error("Please enter at least one complete row.");

	if (spec.kind === "regression" && rows.length < 2) throw new Error("Regression needs at least 2 points.");
	if (spec.kind === "classification" && rows.length < 4)
		throw new Error("Classification works best with at least 4 points.");
	if (spec.kind === "clustering" && rows.length < 3) throw new Error("Clustering needs at least 3 points.");

	return { rows };
}
