# Single-case reconstruction scoring

From the installed package's repository root:

```bash
python examples/score_reconstruction.py --result demo/reconstruction/result.npz
python examples/score_reconstruction.py --reference label.npy --prediction mask.npy
```

Use the original preprocessed reference mask and a binary prediction with identical shape, crop, orientation and voxel lattice. Evaluation uses direct voxel correspondence, with no dilation, nearest-neighbor tolerance, spacing weighting, or component filtering of the prediction. Arrays carry no physical orientation metadata; the caller is responsible for registration. There is no 2 mm tolerance in these four measures. That tolerance belongs to the separate missing-centerline measure in the completion experiment.

| Output | Definition | Stored unit and precision |
|---|---|---|
| DSC | Twice the count of overlapping foreground voxels divided by the sum of the two foreground counts. | Percent, 2 decimals |
| clDice | Harmonic mean of the fraction of predicted skeleton inside reference foreground and the fraction of reference skeleton inside predicted foreground. | Fraction, 4 decimals; multiply by 100 to display as percent |
| TD | Fraction of reference skeleton voxels covered by the raw prediction. | Percent, 2 decimals |
| BD | Fraction of reference branches for which at least 80% of that branch’s skeleton voxels are covered by the raw prediction. | Percent, 2 decimals |

The scorer uses Lee thinning on three-dimensional masks. For BD, it removes skeleton locations with more than two neighbors in the 26-neighborhood, labels the surviving connected chains and drops chains shorter than five voxels. It then assigns the original skeleton locations to their nearest surviving chain by Euclidean distance in voxel indices. The neighborhood convolution uses SciPy's reflected boundary convention. The threshold is inclusive; covering four of five skeleton voxels counts as a detected branch. If there are no reference branches, BD is zero. For an empty prediction or empty reference, all four metrics are zero, including when both are empty.

The Python function `hibranch.metrics.score_pair` also accepts a frozen reference skeleton and an integer vector of branch IDs (zero denotes an unassigned voxel). The vector is in C-order over the foreground of that skeleton. For the CLI, supply these arrays with `--reference-skeleton` and `--branch-ids`. When the original per-case sidecars are available, this reproduces their branch assignment independently of changes in library versions. The study also computed TEASAR-based diagnostic measures under separate names; these are outside this four-metric entry point.

The branch-detection convention follows the [ATM'22 evaluation protocol](https://github.com/EndoluminalSurgicalVision-IMR/ATM-22-Related-Work). The standalone parser implements that convention using NumPy and SciPy. The package does not redistribute the challenge evaluation source. The equivalence target is the study scorer operating on raw predictions (`eval_masks.py --no-inner-kc`). The frozen study scoring environment used NumPy 2.2.5, SciPy 1.15.3 and scikit-image 0.25.2.

**Verification.** Per-voxel parsed branch IDs and all four returned metrics agreed with the original scorer on nine synthetic pairs, including empty masks, a short chain, a border-touching tree and a severed tree. On a ten-voxel line, coverage of eight voxels yielded BD 100% and seven yielded BD 0%. On one archived B16 Test reconstruction per anatomy (seven cases selected by smallest grid size), all 28 published-unit case values matched the stored evaluation rows at their original precision. This comparison exercised both fresh reference parsing and the cached-reference interface. No study images or subject identifiers are included.
