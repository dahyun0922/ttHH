from pathlib import Path

src = Path("scripts/train_allpairs.py").read_text()

def replace_once(old, new):
    global src
    if src.count(old) != 1:
        raise RuntimeError(
            f"Expected one occurrence, found {src.count(old)}: {old[:80]}"
        )
    src = src.replace(old, new, 1)

replace_once(
    'OUT = Path("results/dnn_allpairs")',
    'OUT = Path("results/dnn_pairing_comparison")'
)

replace_once(
    'ALL = BASE + BPAIR + JPAIR',
    '''PAIR_NAMES = {
    "mass": ["mass_bb", "mass_dr", "mass_pt"],
    "dr": ["dr_bb", "dr_dr", "dr_pt"],
    "pt": ["pt_bb", "pt_dr", "pt_pt"]
}
ALL = BASE + BPAIR + JPAIR + sum(PAIR_NAMES.values(), [])'''
)

replace_once(
    '''CONFIG = {
    "A_basic": BASE,
    "B_bb_pairs": BASE + BPAIR,
    "C_all_pairs": ALL
}''',
    '''REFERENCE = BASE + BPAIR + JPAIR
CONFIG = {
    "Reference_allpairs": REFERENCE,
    "Pair_closest_mass": REFERENCE + PAIR_NAMES["mass"],
    "Pair_min_deltaR": REFERENCE + PAIR_NAMES["dr"],
    "Pair_max_pt": REFERENCE + PAIR_NAMES["pt"]
}'''
)

candidate_code = '''
def candidate_features(bjets):
    """Three kinematic variables for each of three pairing rules."""
    pairs = ak.combinations(bjets, 2, fields=["a", "b"])
    a, b = pairs.a, pairs.b

    dr = delta_r(a.eta, a.phi, b.eta, b.phi)

    px = a.pt*np.cos(a.phi) + b.pt*np.cos(b.phi)
    py = a.pt*np.sin(a.phi) + b.pt*np.sin(b.phi)
    pz = a.pt*np.sinh(a.eta) + b.pt*np.sinh(b.eta)

    ea = np.sqrt((a.pt*np.cosh(a.eta))**2 + a.mass**2)
    eb = np.sqrt((b.pt*np.cosh(b.eta))**2 + b.mass**2)

    mass = np.sqrt(np.maximum(
        (ea + eb)**2 - px**2 - py**2 - pz**2, 0
    ))
    pair_pt = np.sqrt(px**2 + py**2)

    # The following three rules use reconstructed jets only.
    ranking = [
        abs(mass - 125.0),
        dr,
        -pair_pt
    ]

    columns = []
    for metric in ranking:
        order = ak.argsort(metric, axis=1, ascending=True)
        for variable in (mass, dr, pair_pt):
            best = ak.firsts(variable[order])
            values = np.asarray(
                ak.to_numpy(ak.fill_none(best, -1)),
                dtype=np.float32
            )
            columns.append(values)

    return np.column_stack(columns)


'''

replace_once(
    'def sample_one(sample, split, quota):',
    candidate_code + 'def sample_one(sample, split, quota):'
)

replace_once(
    '''            pair_stats(njets)
        ])''',
    '''            pair_stats(njets),
            candidate_features(bjets)
        ])'''
)

replace_once(
    '''    results[model_name] = result''',
    '''    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(
        Y["test"], pred, labels=[0, 1, 2]
    )
    result["confusion_matrix"] = cm.tolist()

    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(3), SAMPLES)
    ax.set_yticks(range(3), SAMPLES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(model_name.replace("_", " "))

    for i in range(3):
        for j in range(3):
            val = cm_pct[i, j]
            ax.text(
                j, i, f"{val:.1f}%",
                ha="center", va="center",
                color="white" if val > 50 else "black"
            )

    fig.colorbar(im, ax=ax, label="Row percentage (%)")
    fig.tight_layout()
    fig.savefig(
        OUT / f"{model_name}_confusion.png", dpi=300
    )
    fig.savefig(
        OUT / f"{model_name}_confusion.pdf"
    )
    plt.close(fig)

    print(f"\\\\n{model_name} confusion matrix (%):")
    print(np.round(cm_pct, 2))

    results[model_name] = result'''
)

out = Path("scripts/train_pairing_comparison.py")
out.write_text(src)

import ast
ast.parse(out.read_text())
print("Created and syntax-checked:", out)
