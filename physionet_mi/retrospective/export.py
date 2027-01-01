"""Build the plotting tables offline from committed predictions, without EEG access."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from ..experiment import sha
from ..preprocess import OUT, save
from ..rounds.bank import RESULTS
from ..rounds.programs import INCUMBENT
from .evaluate import FROZEN, verify
from .lineage import records
from .metrics import SPLITS, collect
from .recover import HERE

ROOT = HERE.parents[1]
DEST = ROOT / "results" / "visualization"
TEST = "retrospective test analysis"
FREEZE_COMMIT = "db4b6af2b4f8cefc629a9452ee3a70ccccb630ac"
FILE_NAMES = ["candidate_metrics.csv", "subject_metrics.csv", "candidate_lineage.csv"]


def path(p):
    return Path(p).relative_to(ROOT).as_posix()


def read(p):
    return json.loads(p.read_bytes())


def use_existing(row, reference):
    for k in row.keys() & reference.keys():
        np.testing.assert_allclose(row[k], reference[k], rtol=0, atol=1e-14)
        row[k] = (
            int(reference[k])
            if k in {"trials", "correct", "subjects"}
            else reference[k]
        )


def archive_metrics(overall, personal):
    # Keep exact published values after checking all common fields against predictions.
    test = pd.read_csv(OUT / "overall.csv").iloc[0].to_dict()
    use_existing(overall["test"][INCUMBENT], test)
    old = pd.read_csv(OUT / "subjects.csv").set_index("subject")
    for sub in personal["test"][INCUMBENT]:
        use_existing(sub, old.loc[sub["subject_id"]].to_dict())
    for row in pd.read_csv(RESULTS / "overall.csv").to_dict("records"):
        row.update(ba_ci95_low=row["ba_low"], ba_ci95_high=row["ba_high"])
        use_existing(overall["validation"][row["program"]], row)


def tables():
    frozen, graphs, params = verify()
    if (
        sha(HERE / "test.csv")
        != "d6d4a53506440624058efa5087d6abedfb785b9ff604fc767bcb579c124c9b9c"
    ):
        raise RuntimeError("Test decisions do not match f558c7c")
    lineage = records(frozen, graphs, params)
    overall, personal, source = collect(graphs)
    archive_metrics(overall, personal)
    validation = {
        "early": pd.read_csv(OUT / "validation.csv").set_index("name"),
        "continuation": pd.read_csv(RESULTS / "ranking.csv").set_index("program"),
    }
    original = read(OUT / "construction.json")
    fitted = read(RESULTS / "fitted.json")
    nested = read(RESULTS / "nested.json")
    main, subjects = [], []
    for item in lineage:
        k, menu = item["program_id"], item["menu"]
        early = menu == "early"
        common = {
            f: item[f]
            for f in ["candidate_id", "program_id", "menu", "stage", "is_carryover"]
        }
        row = dict(
            **common,
            branch=item["branch"],
            is_incumbent=item["is_incumbent"],
            n_views=item["n_views"],
            test_analysis=TEST,
        )
        base = validation[menu].loc[k]
        assert base["views"] == item["n_views"]
        use_existing(overall["validation"][k], base.to_dict())
        for split in SPLITS:
            ref = source[split][k]
            row.update(
                {split + "_" + field: val for field, val in overall[split][k].items()}
            )
            row[split + "_prediction_source"] = ref
            for t in personal[split][k]:
                subjects.append(
                    dict(
                        **common,
                        subject_id=t["subject_id"],
                        split=split,
                        outer_fold=(t["subject_id"] - 1) % 5
                        if split == "nested"
                        else None,
                        analysis=TEST
                        if split == "test"
                        else (
                            "nested cross-validation"
                            if split == "nested"
                            else "validation"
                        ),
                        **{
                            field: value
                            for field, value in t.items()
                            if field != "subject_id"
                        },
                        prediction_source=ref,
                    )
                )
        row.update(
            nested_ba_source=path(RESULTS / "nested.json") + "#" + k
            if k in nested
            else row["nested_prediction_source"],
            validation_ba_source=path(
                OUT / "validation.csv" if early else RESULTS / "ranking.csv"
            )
            + "#"
            + k,
            test_ba_source=path(OUT / "overall.csv") + "#EEG-HL"
            if k == INCUMBENT
            else row["test_prediction_source"],
            construction_balanced_accuracy=(original if early else fitted)[k]["ba"],
            construction_source=path(
                OUT / "construction.json" if early else RESULTS / "fitted.json"
            )
            + "#"
            + k,
        )
        # The earlier 'family' diagnostic uses a latent sign, the later one uses
        # predicted labels. Keep them distinct, separate from fold-held-out metrics.
        if early:
            for axis in ("hands", "bilateral", "family"):
                row["construction_" + axis + "_axis_ba"] = original[k][axis]
        else:
            row["construction_family_from_labels_ba"] = fitted[k]["family"]
            for name, info in [("construction", fitted), ("nested", nested)]:
                for field in ("recovered", "lost"):
                    row[name + "_" + field + "_vs_baseline"] = info[k][field]
        main.append(row)
    a, b, c = map(pd.DataFrame, (main, subjects, lineage))
    b["outer_fold"] = b["outer_fold"].astype("Int64")
    for k in a.columns:
        if k.endswith("_vs_baseline"):
            a[k] = a[k].astype("Int64")
    assert a.candidate_id.is_unique and list(a.candidate_id) == list(c.candidate_id)
    assert len(b) == 51 * 109 and not b.duplicated(["candidate_id", "subject_id"]).any()
    assert len(b[b.is_carryover == 0]) == 50 * 109
    return a, b, c


def metadata():
    audits = {
        split: read(OUT / (part + "_audit.json")) for split, part in SPLITS.items()
    }
    files = [
        FROZEN,
        HERE / "test.csv",
        OUT / "integrity.json",
        RESULTS / "overall.csv",
        RESULTS / "subjects.csv",
        RESULTS / "nested.json",
        RESULTS / "fitted.json",
        OUT / "validation.csv",
        RESULTS / "ranking.csv",
        RESULTS / "validation.csv",
        RESULTS / "nested.csv",
        *[OUT / (p + "_audit.json") for p in SPLITS.values()],
        *[HERE / (p + ".py") for p in ("metrics", "lineage", "export")],
    ]
    return dict(
        dataset=read(OUT / "integrity.json"),
        task="PhysioNet-MI, four-class motor imagery",
        analysis=TEST,
        untouched_test=False,
        test_used_for_selection=False,
        historical_selections={
            "early": INCUMBENT,
            "continuation": read(RESULTS / "selection.json")["winner"],
        },
        freeze_commit=FREEZE_COMMIT,
        prediction_commit="f558c7c5e3ed59c622f4c9a18a7f145ea6583daa",
        original_lock="8a1730b",
        continuation_seal="312398c",
        continuation_selection="ba91913",
        frozen_manifest=path(FROZEN),
        base_revision=read(FROZEN)["baseline_revision"],
        identity=dict(
            menu_entries=51,
            early=33,
            continuation=18,
            unique_programs=50,
            shared_program=INCUMBENT,
            unique_filter="is_carryover == 0",
            subject_rows=5559,
            unique_program_subject_rows=5450,
            key="candidate_id = menu:program_id",
            digest="SHA256 of compact sorted JSON graph followed by sorted view names, NUL and little-endian float64 coefficients",
            parent_id="Pipe-separated exact component IDs or same-program reference. Empty means no direct program input.",
            incumbent="Historical validation choice per menu only. No selection per branch or after testing.",
        ),
        splits={
            k: {
                f: a[f] for f in ("subjects", "shape", "counts", "native_hz", "dropped")
            }
            for k, a in audits.items()
        },
        classes=audits["nested"]["classes"],
        channels=audits["nested"]["channels"],
        preprocessing=dict(
            source="physionet_mi/preprocess.py",
            reference="average",
            highpass_hz=0.3,
            notch_hz=60,
            resampling_hz=[128, 200],
            method="MNE FFT",
            units="microvolt",
            window_seconds="[0,4)",
            start="T1/T2 cue onset",
            labels={"4,8,12": [0, 1], "6,10,14": [2, 3]},
            exclude="T0 and incomplete four-second windows only",
            separate_by="recording",
        ),
        protocol=dict(
            nested="Train only, (subject_id - 1) modulo 5. Hold out 14. Rebuild graphs on the other 56 using four inner folds of 42/14. Refit views on 56 and pool all 6300 outer predictions. Development diagnostic.",
            nested_adapter="Same compose.grow math using the outer-training participant count in reshape. Exact replay of 33 original full-data graphs and 6300 archived shared-program outer decisions.",
            validation="S071-089. Already used for two menu selections. Full training fits use S001-070.",
            test="S090-109, reused for retrospective reporting only. 49 missing prediction columns were scored after freezing. The original selected graph uses archived predictions.",
            inference="One 64 x 800 epoch. No subject ID, run, trial sequence or other trials supplied as features.",
            replacements="Six early view fits checked against training-only reconstruction. No HL method edits.",
            nested_predictions_added=32,
            validation_predictions_added=32,
            test_predictions_added=49,
        ),
        definitions=dict(
            rates="Fractions in [0,1]. Kappa is a signed coefficient. Counts are integers. Empty means unavailable or inapplicable.",
            pooled="Sum subject confusion matrices first. cm_ij counts true i predicted j. Same definitions per subject.",
            balanced_accuracy="Mean of four class recalls. Accuracy is diagonal sum / trials.",
            macro_f1="Unweighted mean of four per-class F1 values, zero for a class without correct predictions.",
            weighted_f1="Mean of class F1 weighted by true counts",
            cohen_kappa="Unweighted agreement adjusted for marginal chance",
            family_balanced_accuracy="Mean recall after grouping final class labels into {0,1} and {2,3}.",
            mean_subject_ba="Unweighted subject mean",
            subject_ba_sd="Sample standard deviation, ddof=1",
            ba_ci95="Percentiles 0.025 and 0.975 of pooled BA from 20000 participant resamples with replacement, seed 42 per split. Conditional descriptive intervals, no refitting or selection adjustment.",
            construction="Builder fit on cross-fitted primitives. Separate from nested. Early axis BAs use the sign of a latent axis. Late family BA uses the final class prediction.",
            delta_counts="Recovered/lost count corrections/regressions relative to integrated_24_contrast within the specified diagnostic.",
            source="Repository path#column or path#program. All missing derived metrics are computed from split prediction columns and checked against available summaries.",
        ),
        runtime=dict(
            python="3.13.2",
            os="Windows x86_64",
            numpy="2.2.6",
            scipy="1.15.2",
            pandas="3.0.1",
            scikit_learn="1.6.1",
            mne="1.9.0",
            edfio="0.4.8",
            threadpoolctl="3.6.0",
            threads={
                "OPENBLAS_NUM_THREADS": 1,
                "MKL_NUM_THREADS": 1,
                "OMP_NUM_THREADS": 1,
            },
            seed_bootstrap=42,
            seed_r9=42,
            requirements="physionet_mi/requirements.txt",
        ),
        source_sha256=read(FROZEN)["inputs"] | {path(f): sha(f) for f in files},
        csv_sha256={f: sha(DEST / f) for f in FILE_NAMES},
        offline_replay="python -m physionet_mi.retrospective.export",
    )


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(FILE_NAMES, tables(), strict=True):
        frame.to_csv(DEST / name, index=False, encoding="utf-8", lineterminator="\n")
        print(name, frame.shape)
    save(DEST / "experiment_metadata.json", metadata())


if __name__ == "__main__":
    main()
