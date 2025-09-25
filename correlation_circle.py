import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def correlation_circle(pca, feats, pc1, pc2):
    """
    Display the correlation circle for the specified principal components.

    Parameters
    ----------
    pca : PCA object
        The fitted PCA object.
    feats : list of str
        The feature names.
    pc1 : int
        The index of the first principal component (1-based).
    pc2 : int
        The index of the second principal component (1-based).

    Returns
    -------
    None. Displays the correlation circle plot.
    """
    # data extraction
    loadings = pd.DataFrame(
        pca.components_.T,
        index=feats,
        columns=[f"PC{i+1}" for i in range(pca.components_.shape[0])]
    )
    eigvals = pca.explained_variance_
    coords = loadings[[f"PC{pc1}", f"PC{pc2}"]].values * np.sqrt(eigvals[:2])

    # plotting
    fig, ax = plt.subplots(figsize=(6, 6))
    circ = plt.Circle((0, 0), 1.0, fill=False, linewidth=1.0)
    ax.add_artist(circ)
    ax.axhline(0, linewidth=0.5)
    ax.axvline(0, linewidth=0.5)
    for (x, y), name in zip(coords, feats):
        ax.arrow(0, 0, x, y, head_width=0.03, head_length=0.04, length_includes_head=True, linewidth=0.8)
        ax.text(x * 1.08, y * 1.08, name, fontsize=9)

    # labelling
    ax.set_xlabel(f"PC{pc1}")
    ax.set_ylabel(f"PC{pc2}")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_title(f"PCA Correlation Circle (PC{pc1}–PC{pc2})")
    plt.tight_layout()
    plt.show()