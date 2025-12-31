export const ALGORITHMS = {
	linear_regression: { kind: "regression", dims: 1, target: "y", label: "Linear Regression (TF.js)" },
	logistic_regression: { kind: "classification", dims: 2, target: "class", label: "Logistic Regression (TF.js)" },
	knn: { kind: "classification", dims: 2, target: "class", label: "KNN (JS)" },
	naive_bayes: { kind: "classification", dims: 2, target: "class", label: "Gaussian Naive Bayes (JS)" },
	svm_linear: { kind: "classification", dims: 2, target: "class", label: "Linear SVM (TF.js)" },
	decision_stump: { kind: "classification", dims: 2, target: "class", label: "Decision Tree (stump, JS)" },
	random_forest_stumps: { kind: "classification", dims: 2, target: "class", label: "Random Forest (stumps, JS)" },
	neural_net: { kind: "classification", dims: 2, target: "class", label: "Neural Network (TF.js)" },
	kmeans: { kind: "clustering", dims: 2, target: null, label: "K-Means (JS)" },
};

export function requiredColumns(spec) {
	if (spec.kind === "regression") return ["x", "y"];
	if (spec.kind === "classification") return ["x1", "x2", "class"];
	if (spec.kind === "clustering") return ["x1", "x2"];
	return ["x", "y"];
}
