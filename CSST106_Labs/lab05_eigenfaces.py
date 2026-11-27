"""LFW eigenfaces and held-out recognition with an RBF SVM."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

if __package__:
    from .common import plt, save_gallery
else:
    from common import plt, save_gallery


def run(out=Path("outputs/lab05"), data_home=None):
    out.mkdir(parents=True, exist_ok=True)
    faces = fetch_lfw_people(min_faces_per_person=70, resize=0.4, data_home=data_home)
    _, height, width = faces.images.shape
    train, test, y_train, y_test = train_test_split(
        faces.data, faces.target, test_size=0.2, random_state=42)
    pca = PCA(n_components=150, svd_solver="randomized", whiten=True, random_state=42)
    train_pca = pca.fit_transform(train)
    test_pca = pca.transform(test)
    classifier = SVC(kernel="rbf", class_weight="balanced").fit(train_pca, y_train)
    prediction = classifier.predict(test_pca)

    # An exact, full training-only spectrum gives the minimum count for 90%.
    full = PCA(svd_solver="full").fit(train)
    cumulative = full.explained_variance_ratio_.cumsum()
    count90 = np.searchsorted(cumulative, 0.90) + 1
    labels = np.arange(len(faces.target_names))
    report = (
        f"Samples: {len(faces.data)}. Dimensions: {height} x {width}. Classes: {len(labels)}.\n"
        f"Train/test: {len(train)}/{len(test)}. Model components: 150.\n"
        f"Exact full-spectrum components for 90%: {count90}.\n"
        f"Variance retained by the randomized 150-component model: "
        f"{pca.explained_variance_ratio_.sum():.2%}.\n"
        f"Test accuracy: {accuracy_score(y_test, prediction):.2%}.\n\n"
        + classification_report(y_test, prediction, labels=labels,
                                target_names=faces.target_names, zero_division=0)
    )
    (out / "metrics.txt").write_text(report, encoding="utf-8")
    print(report)
    eig = pca.components_.reshape(-1, height, width)
    save_gallery(out / "eigenfaces.png", [(f"Eigenface {i + 1}", eig[i]) for i in range(12)], 4)
    save_gallery(out / "first_and_last.png", [(f"Eigenface {i+1}", eig[i])
                 for i in [0, 1, 2, 147, 148, 149]], 3)
    wrong = np.flatnonzero(prediction != y_test)
    if len(wrong):
        save_gallery(out / "errors.png", [
            (f"True {faces.target_names[y_test[i]]}\nPredicted {faces.target_names[prediction[i]]}",
             test[i].reshape(height, width)) for i in wrong[:6]])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, len(cumulative)+1), cumulative, label="Full training spectrum")
    ax.plot(np.arange(1, 151), pca.explained_variance_ratio_.cumsum(), label="150-component model")
    ax.axhline(0.9, color="gray", linestyle="--")
    ax.axvline(count90, color="gray", linestyle=":")
    ax.set(xlabel="Number of components", ylabel="Cumulative explained variance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "variance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/lab05"))
    parser.add_argument("--data-home", type=Path)
    args = parser.parse_args()
    run(args.output, args.data_home)
