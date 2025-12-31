# Interactive ML Model Explorer (Browser)

A static, in-browser machine learning playground:

-   Enter data points
-   Pick an algorithm
-   Train in real time
-   Visualize predictions/decision boundaries/clusters
-   See performance metrics and training history

This app uses CDN-hosted **TensorFlow.js** and **Plotly**, so you can deploy it to **GitHub Pages** with zero backend.

## Run locally (no PowerShell)

Because browsers block some features when opening HTML directly from disk, run a local static server.

### Option A: Python (CMD)

From the folder that contains `index.html`:

```bat
cd "c:\Users\progr\Desktop\Projects\machine learning projects\ml algorithms\model-explorer"
python -m http.server 8000
```

Then open:

-   http://localhost:8000

### Option B: Node (CMD)

If you have Node installed:

```bat
cd "c:\Users\progr\Desktop\Projects\machine learning projects\ml algorithms\model-explorer"
npx serve .
```

## Deploy to GitHub Pages

1. Create a GitHub repo.
2. Put the contents of this folder in the repo root (or keep it in `model-explorer/`, but then configure Pages for that folder via a build step).
3. In GitHub: **Settings → Pages**
    - Source: `Deploy from a branch`
    - Branch: `main` / `(root)`
4. Wait for the Pages URL to go live.

## Algorithms included

-   Linear Regression (TF.js)
-   Logistic Regression (TF.js)
-   Neural Network (TF.js)
-   KNN (JS)
-   K-Means (JS)
-   Gaussian Naive Bayes (JS)
-   Linear SVM (TF.js, hinge loss)
-   Decision Tree (stump, JS)
-   Random Forest (bagged stumps, JS)

> Note: These implementations are educational and optimized for interactivity, not for large datasets.
