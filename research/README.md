# Strand experiments

Run the commands below from the repository root with Python 3.10 or newer. The CPU tests used Python 3.12, NumPy 1.26.4, Pillow 10.4.0 and PyTorch 2.6. The original GPU fits used PyTorch 2.8 and CUDA 12.9.

## Three ways to check the results

```bash
python -m pip install -r research/requirements.txt
python research/verify.py
python research/smoke.py
python research/evaluate.py --all-stages
```

- **Verify** recomputes the main multi-strand results from the stored logits and labels for all 72 benchmark fits and nine placement runs. It also checks the timing study, the other six tasks and the fixed-coordinate photo comparisons. This command needs only NumPy and SciPy.
- **Smoke** renders a few examples, checks all 12 model implementations and tests where gradients from the auxiliary terms can flow. It makes no parameter updates.
- **Evaluate** runs the bundled Local ViT on the full multi-strand test and extra splits, compares all 6,528 decisions with the archived run, then measures clustering at each layer. The included checkpoint is seed 2115, with 87.63% accuracy on four crossings. The three-seed mean was 91.49%. CPU and GPU math can differ slightly.

## Fresh training

```bash
python research/train.py --model vit_abs_local --loss pairs --seed 2115 --device cuda
python research/evaluate.py --model vit_abs_local --weights research_runs/benchmark-vit_abs_local-pairs-2115/best.pt
python research/train.py --study depth --loss block3 --seed 2115 --device cuda
python research/evaluate.py --weights research_runs/depth-vit_abs_local-block3-2115/epoch-100.pt
```

Training generates the train and validation splits in `research_runs/data/`. Use `--output` to change the destination and `--epochs 1` for a short debugging run. The default training device is CPU. A GPU is useful for full training. Run `python research/train.py --help` for all model names and options. Use seeds 2115, 2116 and 2117 for the reported comparisons. Run one job at a time when first generating the splits.

- **Benchmark.** For each architecture compare `--loss binary` and `--loss pairs`. The latter adds cross-entropy on scaled, centered cosine similarities for extra points, six on each of two strands. All models predict the original binary questions at inference. AdamW uses a learning rate of 0.0005, weight decay of 0.01 and batches of 64 drawings. The validation loss determines checkpoint selection. After epoch 100, ten stagnant epochs halve the rate and thirty stop training. The cap is 160 epochs.
- **Depth.** Run `--study depth` with `binary`, `block3` and `readout` as the three loss settings. The last two add a centroid loss with weight 0.25 after block 3 or at the normalized output after block 4. All arms run for 100 epochs with the same initial weights and batches within a seed. Compare the final checkpoints. This experiment has its own binary control.
- **Timing.** Run `--study timing` with `constant`, `early` and `late`. This separate experiment applies the centroid loss at the output with weight 1 throughout, or weight 2 in just the first or last 50 epochs. The timing controls are the original benchmark's epoch-100 binary and pair checkpoints.

## Interpretation

`strands.py` generates two drawings per family. The positions of the four endpoint queries remain the same and a crossing changes all four answers. `batches.py` applies random poses, rearranges query order and adds two balanced interior questions. The baseline always uses the identical ordinary questions. The primary evaluation averages question accuracy within each geometry family before averaging families. Four crossings and five strands are separate shifts. The joint test changes both. The four-crossing paired score requires the model to get both the original and edited drawing right.

`geometry.py` samples 16 points per strand from 108 held-out familiar drawings. It compares same-strand and different-strand cosine similarity at matched distances and computes adjusted Rand index (ARI) after average-linkage clustering with the known strand count. `verify.py` uses model means across seeds. It leaves out both objectives for one architecture at a time when predicting four-crossing accuracy. Family bootstrap intervals condition on the three fitted seeds.

## Records

- `records/test.npz`, `extra.npz` and `geometry.npz` hold the evaluation inputs. `logits.npz` stores each multi-strand model's output on test followed by extra. `scene_metrics.npz` stores per-image cosine gaps and ARI. `timing_logits.npz` contains the separate schedule comparison.
- `decisions.npz` stores packed binary decisions and the labels needed to score the remaining tasks. The photo splits use COCO 2017. The archive contains no source photographs.
- `benchmark.csv` reports seed-level accuracies, means and intervals for the seven tasks. `checkpoints.csv` describes the 72 primary task checkpoints. `depth.csv`, `depth_differences.csv` and `timing.csv` hold independent follow-up results.
- `configurations.csv`, `stage_means.csv`, `correlations.csv`, `cross_validation.csv` and `supervision.csv` hold the representation analysis. Scores are fractions. For the multi-strand task, `id_all` uses all 432 familiar families, `id_acc` excludes the 108 families used for geometry, and `shift_acc` measures four crossings.

The recurrent modules adapt the [ConvGRU](https://arxiv.org/abs/1511.06432) and [hGRU](https://papers.nips.cc/paper_files/paper/2018/hash/ec8956637a99787bd197eacd77acce5e-Abstract.html) to the same point-query head. The transformer follows [ViT](https://arxiv.org/abs/2010.11929) with optional [two-dimensional rotary embeddings](https://arxiv.org/abs/2403.13298). The models use the same 128-pixel input resolution.

## Other tasks

The same training and evaluation commands accept `--task gap`, `separated`, `crossing`, `silhouette`, `masked` or `full`. The default is `multi`. The first three are additional synthetic controls. `controls.py` draws single curves with a gap, two separated curves and the four crossing layouts of the two-strand benchmark. Try a synthetic control with the following commands.

```bash
python research/train.py --task crossing --model cnn --loss binary --device cuda
python research/evaluate.py --task crossing --model cnn --weights research_runs/crossing-benchmark-cnn-binary-2115/best.pt
```

For the three photo tasks, get the official [COCO 2017 train/validation annotations](https://cocodataset.org/#download) and, for RGB, the original JPEG images. Leave the annotations in the official ZIP. The optional image root must contain extracted `train2017/` and `val2017/` folders. These commands read local inputs without initiating any downloads.

```bash
python research/people.py --annotations /path/to/annotations_trainval2017.zip --images /path/to/coco
python research/train.py --task full --model vit_abs_local --loss pairs --device cuda
python research/evaluate.py --task full --model vit_abs_local --weights research_runs/full-benchmark-vit_abs_local-pairs-2115/best.pt --device cuda
```

Omit `--images` for the silhouette task alone. The preparation step uses the 5,120 original source IDs in `records/coco_ids.json` and reconstructs the two-person crop, point questions and masks from the annotations. It checks the 249 fixed-coordinate test pairs against the archived labels. Training and validation use 4,096 and 384 images from train2017. Testing uses 640 from val2017. Data generation excludes crowd-person scenes and restricts queries to eroded, nonoverlapping interiors. In `masked`, the person union masks the RGB crop. In `full`, the network sees the whole crop. Both use three channels. Models train from scratch for 80 epochs, reducing the learning rate to 0.00015 after epoch 60. The ordinary photo evaluation uses random flips and shifts from a fixed device-specific generator. Use CUDA to match the original augmentation stream. The fixed-coordinate test uses canonical crops.

The included checkpoint and layer replay cover the multi-strand study. Training for other tasks requires a fresh checkpoint. The lightweight verification path works on the archived decisions without those checkpoints. Exact repeats can depend on the PyTorch, Pillow and CUDA versions and floating-point order. The supplemental permutation results are available as summary statistics only.
