import { accuracyFromPreds, argMax, fmt, mse, oneHot, r2, uniqueClasses } from "../utils.js";
import { plotHistory, statusText } from "../plot.js";

export async function trainLinearRegressionTF(ui, state, rows, getHP) {
	const xs = rows.map((r) => r.x);
	const ys = rows.map((r) => r.y);

	const x = tf.tensor2d(xs, [xs.length, 1]);
	const y = tf.tensor2d(ys, [ys.length, 1]);

	const model = tf.sequential();
	model.add(tf.layers.dense({ units: 1, inputShape: [1] }));

	const lr = getHP("lr", 0.05);
	const epochs = Math.floor(getHP("epochs", 200));

	model.compile({ optimizer: tf.train.adam(lr), loss: "meanSquaredError" });

	const history = { x: [], y: [] };
	state.training.stopRequested = false;
	ui.stop.disabled = false;

	await model.fit(x, y, {
		epochs,
		shuffle: true,
		callbacks: {
			onEpochEnd: async (epoch, logs) => {
				history.x.push(epoch + 1);
				history.y.push(logs.loss);
				if ((epoch + 1) % 5 === 0 || epoch + 1 === epochs) {
					plotHistory(ui, history);
					ui.statusText.textContent = statusText(epoch + 1, epochs, logs.loss);
					await tf.nextFrame();
				}
				if (state.training.stopRequested) model.stopTraining = true;
			},
		},
	});

	ui.stop.disabled = true;

	const pred = model.predict(x);
	const yPred = (await pred.array()).map((v) => v[0]);

	const metrics = { mse: mse(ys, yPred), r2: r2(ys, yPred) };

	x.dispose();
	y.dispose();
	pred.dispose();

	const lineFn = (xVal) => tf.tidy(() => model.predict(tf.tensor2d([xVal], [1, 1])).dataSync()[0]);

	return { model, metrics, history, lineFn };
}

export async function trainLogisticRegressionTF(ui, state, rows, getHP) {
	const classes = uniqueClasses(rows);
	if (classes.length !== 2)
		throw new Error("Logistic Regression currently supports binary classes only (exactly 2 unique labels).");

	const xArr = rows.map((r) => [r.x1, r.x2]);
	const yArr = rows.map((r) => (r.class === classes[1] ? 1 : 0));

	const x = tf.tensor2d(xArr, [xArr.length, 2]);
	const y = tf.tensor2d(yArr, [yArr.length, 1]);

	const model = tf.sequential();
	model.add(tf.layers.dense({ units: 1, inputShape: [2], activation: "sigmoid" }));

	const lr = getHP("lr", 0.15);
	const epochs = Math.floor(getHP("epochs", 200));
	model.compile({ optimizer: tf.train.adam(lr), loss: "binaryCrossentropy" });

	const history = { x: [], y: [] };
	state.training.stopRequested = false;
	ui.stop.disabled = false;

	await model.fit(x, y, {
		epochs,
		shuffle: true,
		callbacks: {
			onEpochEnd: async (epoch, logs) => {
				history.x.push(epoch + 1);
				history.y.push(logs.loss);
				if ((epoch + 1) % 5 === 0 || epoch + 1 === epochs) {
					plotHistory(ui, history);
					ui.statusText.textContent = statusText(epoch + 1, epochs, logs.loss);
					await tf.nextFrame();
				}
				if (state.training.stopRequested) model.stopTraining = true;
			},
		},
	});

	ui.stop.disabled = true;

	const probs = model.predict(x);
	const yProb = (await probs.array()).map((v) => v[0]);
	const yPred = yProb.map((p) => (p >= 0.5 ? 1 : 0));
	const acc = accuracyFromPreds(yArr, yPred);

	x.dispose();
	y.dispose();
	probs.dispose();

	return { model, classes, metrics: { accuracy: acc, loss: history.y.at(-1) }, history };
}

export async function trainLinearSVMTF(ui, state, rows, getHP) {
	const classes = uniqueClasses(rows);
	if (classes.length !== 2)
		throw new Error("Linear SVM currently supports binary classes only (exactly 2 unique labels).");

	const xArr = rows.map((r) => [r.x1, r.x2]);
	const yArr = rows.map((r) => (r.class === classes[1] ? 1 : -1));

	const x = tf.tensor2d(xArr, [xArr.length, 2]);
	const y = tf.tensor2d(yArr, [yArr.length, 1]);

	const w = tf.variable(tf.zeros([2, 1]));
	const b = tf.variable(tf.scalar(0));

	const lr = getHP("lr", 0.05);
	const epochs = Math.floor(getHP("epochs", 250));
	const C = getHP("C", 1.0);

	const opt = tf.train.adam(lr);
	const history = { x: [], y: [] };

	state.training.stopRequested = false;
	ui.stop.disabled = false;

	for (let epoch = 0; epoch < epochs; epoch++) {
		const loss = opt.minimize(() => {
			return tf.tidy(() => {
				const scores = x.matMul(w).add(b);
				const margins = tf.sub(1, tf.mul(y, scores));
				const hinge = tf.maximum(0, margins).mean();
				const reg = w
					.square()
					.sum()
					.mul(0.5 / (C || 1e-12));
				return hinge.add(reg);
			});
		}, true);

		const l = (await loss.data())[0];
		history.x.push(epoch + 1);
		history.y.push(l);
		loss.dispose();

		if ((epoch + 1) % 5 === 0 || epoch + 1 === epochs) {
			plotHistory(ui, history);
			ui.statusText.textContent = statusText(epoch + 1, epochs, l);
			await tf.nextFrame();
		}

		if (state.training.stopRequested) break;
	}

	ui.stop.disabled = true;

	const scores = x.matMul(w).add(b);
	const yScore = (await scores.array()).map((v) => v[0]);
	const yPred = yScore.map((s) => (s >= 0 ? 1 : -1));
	const acc = accuracyFromPreds(yArr, yPred);

	scores.dispose();
	x.dispose();
	y.dispose();

	return {
		classes,
		metrics: { accuracy: acc, loss: history.y.at(-1) },
		history,
		predict: (pt) => {
			const wv = w.dataSync();
			const bv = b.dataSync()[0];
			const s = pt[0] * wv[0] + pt[1] * wv[1] + bv;
			return s >= 0 ? classes[1] : classes[0];
		},
	};
}

export async function trainNeuralNetTF(ui, state, rows, getHP) {
	const classes = uniqueClasses(rows);
	if (classes.length < 2) throw new Error("Neural Net needs at least 2 classes.");

	const xArr = rows.map((r) => [r.x1, r.x2]);
	const yArr = oneHot(
		rows.map((r) => r.class),
		classes
	);

	const x = tf.tensor2d(xArr, [xArr.length, 2]);
	const y = tf.tensor2d(yArr, [yArr.length, classes.length]);

	const hidden = Math.floor(getHP("hidden", 16));
	const lr = getHP("lr", 0.03);
	const epochs = Math.floor(getHP("epochs", 200));

	const model = tf.sequential();
	model.add(tf.layers.dense({ units: hidden, inputShape: [2], activation: "tanh" }));
	model.add(tf.layers.dense({ units: hidden, activation: "tanh" }));
	model.add(tf.layers.dense({ units: classes.length, activation: "softmax" }));

	model.compile({ optimizer: tf.train.adam(lr), loss: "categoricalCrossentropy" });

	const history = { x: [], y: [] };
	state.training.stopRequested = false;
	ui.stop.disabled = false;

	await model.fit(x, y, {
		epochs,
		shuffle: true,
		callbacks: {
			onEpochEnd: async (epoch, logs) => {
				history.x.push(epoch + 1);
				history.y.push(logs.loss);
				if ((epoch + 1) % 5 === 0 || epoch + 1 === epochs) {
					plotHistory(ui, history);
					ui.statusText.textContent = statusText(epoch + 1, epochs, logs.loss);
					await tf.nextFrame();
				}
				if (state.training.stopRequested) model.stopTraining = true;
			},
		},
	});

	ui.stop.disabled = true;

	const probs = model.predict(x);
	const yProb = await probs.array();
	const yPred = yProb.map((p) => classes[argMax(p)]);
	const acc = accuracyFromPreds(
		rows.map((r) => r.class),
		yPred
	);

	x.dispose();
	y.dispose();
	probs.dispose();

	return { model, classes, metrics: { accuracy: acc, loss: history.y.at(-1) }, history };
}
