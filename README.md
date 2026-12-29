# Brain tumor MRI audit: patient leakage, dataset duplicates and tumor reliance

Code and duplicate lists for the paper "Auditing CNN-Based Brain Tumor MRI Classification: Patient Leakage, Cross-Dataset Duplicates, and Tumor Reliance" (under revision).

**No MRI images are stored here.** The lists hold file names, checksums and distances. Get the images from the original sources.

## Data used

| Dataset | Release |
|---|---|
| Figshare brain tumor dataset (Cheng), 10.6084/m9.figshare.1512427 | 3,064 slices, 233 patient IDs |
| Kaggle `masoudnickparvar/brain-tumor-mri-dataset` | **Version 2** (13 Feb 2026), 7,200 images; local copy made 17 Oct 2026 |
| BDNeuro-MRI | 5,941 labeled images |

SHA-256 of the sorted `path|md5` list of the Kaggle copy: `a0e712772f18d352942ac66b272df5c567b556958308bb58a6d707c31028abbe`

## Lists (`lists/`)

| File | Content |
|---|---|
| `bdneuro_hash_matches.csv` | 9,577 pairs: 4,543 BDNeuro images that match a Kaggle or Figshare image (pHash and dHash distance at most 6); 3,315 of them have a byte-identical partner |
| `bdneuro_external_set_check.csv` | The other 1,398 BDNeuro images, checked for mirrored, rotated and contrast-changed copies: 713 copy, 428 probable copy, 257 no match |
| `kaggle_internal_copies.csv` | 21,041 copy pairs inside the Kaggle release, including mirrored and upside-down copies |
| `visual_check_150_pairs_ai.csv` | Visual check of 150 random hash matches that are not byte-identical. **An AI model (Claude) made the labels; an author then viewed all 150 pairs and reported no error** |
| `figshare_plane_labels.csv` | Imaging plane of each Figshare slice. **Labeled by an AI model (1,136 slices viewed) and a classifier trained on those labels**, not by a radiologist |

Perceptual hashes do not match mirrored images, so `bdneuro_hash_matches.csv` alone undercounts the duplicates. "Copy" means an image correlation above 0.98; slices of different Figshare patients stayed below that value in our check. This is an image test, not proof of patient identity.

## Results (`results/`)

| File | Content |
|---|---|
| `repeat_gap.csv`, `repeat_gap_per_repeat.csv` | Leakage gap (slice split minus patient split) over five 5-fold partitions, six models |
| `p2_old_vs_flipaware.csv` | Kaggle accuracy on the hash-grouped split (`old`) and on the split that also groups mirrored copies (`new`) |
| `external_accuracy_clean_subset.csv` | External accuracy on all images and on images with no detected copy |
| `plane_stratified_reliance.csv` | Tumor-removal accuracy per class and imaging plane |

## Scripts (`scripts/`)

Run in numeric order. Main steps: `01` data, `02` hashing and splits, `02b`/`02c` cross-validation folds, `03` training, `04`-`09` audits and statistics, `11` leakage gap over repeated partitions, `12`/`13` duplicate sample, `16` flip-aware Kaggle split, `18` external-set copy check.

Environment: Python 3.12.10, PyTorch 2.14.1+xpu, torchvision 0.29.1+xpu, Windows 11, Intel Arc A750 (8 GB).

## License

Code: MIT (see `LICENSE`). The datasets keep their own licenses.
