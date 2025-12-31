export const HELP_SECTIONS = [
	{
		key: "data",
		title: "1) Data",
		body: [
			"Enter your dataset in the table. Fully-empty rows are ignored.",
			"All values must be numeric; for classification, class labels must be integers (0/1/2…).",
			"Preset → Load preset fills the table with a ready-to-train dataset.",
			"Regression uses x,y. Classification uses x1,x2,class. Clustering uses x1,x2.",
			"After edits, Auto-train retrains automatically (with a short debounce).",
		],
	},
	{
		key: "model",
		title: "2) Model",
		body: [
			"Pick an algorithm to switch the learning task (regression / classification / clustering).",
			"Hyperparameters appear below the selector and immediately affect training behavior.",
			"Auto-train ON: trains after you change data or hyperparameters. OFF: use Train & Update.",
			"Stop Training requests early stop for TensorFlow.js gradient-based models (epochs/loss).",
			"Classic models (KNN / Naive Bayes / Trees / K-Means) train instantly and ignore Stop.",
		],
	},
	{
		key: "viz",
		title: "Visualization",
		body: [
			"Regression: plots points (x,y) and the learned prediction line.",
			"Classification: plots points by class and a colored decision region (boundary heatmap).",
			"Clustering: colors regions by nearest centroid; centroids are drawn as × markers.",
			"Boundary grid controls how smooth the background looks (higher = smoother but slower).",
			"If your data range is tiny/flat, the plot auto-expands slightly for readability.",
		],
	},
	{
		key: "metrics",
		title: "Performance",
		body: [
			"Metrics are computed on the points you entered (no train/test split in this demo).",
			"Regression: MSE and R² on your entered points.",
			"Classification: accuracy on your entered points (KNN uses leave-one-out accuracy).",
			"Clustering: inertia = sum of squared distances to assigned centroids (lower is tighter).",
			"Use metrics to compare algorithms + hyperparameters on the same dataset.",
		],
	},
	{
		key: "history",
		title: "Training History",
		body: [
			"Shows loss vs. step for TensorFlow.js models (updated during training).",
			"A decreasing loss usually means the model is fitting your data better.",
			"If loss becomes unstable, try lowering learning rate or reducing epochs.",
			"Classic models (KNN, Naive Bayes, stumps, K-Means) do not produce a loss curve.",
		],
	},
];
