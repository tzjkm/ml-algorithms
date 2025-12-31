export function createState() {
	return {
		columns: [],
		rows: [],
		training: {
			inProgress: false,
			stopRequested: false,
		},
		debounce: null,
		lastHistory: { x: [], y: [] },
		lastBoundary: null,
	};
}
