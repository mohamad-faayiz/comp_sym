# SO(3)-Equivariant Networks for Rotation-Robust Point Cloud Segmentation

Course project comparing **PointNet** with **VN-PointNet** (Vector Neurons, Deng et al., ICCV 2021) on
ShapeNetPart part segmentation. It asks three questions:

1. **Rotational robustness**: what happens when test shapes are rotated?
2. **Data efficiency**: how do the models compare with 10, 25, 50 and 100% of the training data?
3. **Augmentation vs. equivariance**: can PointNet trained on random rotations match a network that is equivariant by design?

The full write-up is in [report/report.pdf](report/report.pdf).

![The same chair aligned, rotated about the vertical axis, and under a random 3D rotation](results/figures/chair_rotations.png)

## Results

Instance mIoU (%) on the ShapeNetPart test set, with class mIoU in brackets, using all of the training data:

| Model | Aligned | Rotated about vertical axis | Any rotation, SO(3) |
|---|---|---|---|
| PointNet | **82.4** (77.0) | 60.4 (56.4) | 30.7 (29.9) |
| PointNet + SO(3) augmentation | 70.5 (59.2) | 70.5 (59.1) | 70.0 (58.5) |
| VN-PointNet | 78.2 (70.4) | **78.2** (70.4) | **78.2** (70.4) |

Instance mIoU (%) by share of training data, trained on aligned shapes:

| Model | Test shapes | 10% | 25% | 50% | 100% |
|---|---|---|---|---|---|
| PointNet | aligned | 75.8 | 80.3 | 81.1 | 82.4 |
| PointNet | SO(3) | 29.4 | 28.5 | 30.4 | 30.7 |
| VN-PointNet | aligned and SO(3) | 60.5 | 69.2 | 75.6 | 78.2 |

VN-PointNet scores the same however the shapes are turned, and beats augmentation in every test condition.
Plain PointNet is better only when the test shapes are aligned. VN-PointNet has fewer parameters
(5.08 M vs. 8.34 M) but takes about ten times as long per training step. Per-category scores are in
[results/results.md](results/results.md).

## Layout

| Path | Contents |
|---|---|
| `vnn/` | Models, training and test code, based on [FlyingGiraffe/vnn](https://github.com/FlyingGiraffe/vnn) |
| `vnn/run_experiments.sh` | Runs all 9 trainings and 27 evaluations |
| `vnn/log/partseg/final/` | Logs and scores of the reported runs (no model weights) |
| `tools/` | Result tables, charts and a point cloud viewer |
| `results/` | Generated tables and charts |
| `report/` | Report source (IEEE format) and PDF |

## Setup

Run with Python 3.10, PyTorch 2.6 (CUDA 12.4) and an RTX 4090.

```bash
pip install -r requirements.txt
```

The dataset is not included. Download
[ShapeNetPart with normals](https://shapenet.cs.stanford.edu/media/shapenetcore_partanno_segmentation_benchmark_v0_normal.zip)
and unzip it so that this folder exists:

```
data/shapenetcore_partanno_segmentation_benchmark_v0_normal/
```

`vnn/data` is a symbolic link to `data/`.

## Running

Look at the data:

```bash
python tools/visualize.py Chair --rot so3
```

Train and test one model:

```bash
cd vnn
python train_partseg.py --model vn_pointnet_partseg --rot aligned --train_frac 1.0 \
    --npoint 1024 --batch_size 16 --optimizer Adam --learning_rate 0.001 \
    --epoch 60 --step_size 15 --eval_every 10 --log_dir my_run
python test_partseg.py --model vn_pointnet_partseg --rot so3 --num_point 1024 --log_dir my_run
```

Use `--model pointnet_partseg` for the baseline and `--rot so3` in training for augmentation.

Run every experiment, then rebuild the tables and charts. The script skips runs that already have results, and
the logs of the reported runs are in `final`, so give a new name to train again:

```bash
bash vnn/run_experiments.sh 60 rerun
python tools/summarize.py rerun      # overwrites results/; leave out "rerun" for the reported runs
```

A full run took about four hours on one GPU, because two models train at the same time.

## Notes

- The vertical axis in ShapeNetPart is **y**. The original code's `z` option therefore tips shapes over, so a `y` option was added.
- The reported scores come from the last training epoch, not from the epoch that scored best on the test set.
- 26 of the 2,874 test shapes (0.9%) also appear in the dataset's own training or validation lists. Testing again without
  them changed instance mIoU by at most 0.6 points and did not change the conclusions.
- Each configuration was trained once, with one seed.

## Changes to the original code

Based on commit `f3197e2` of [FlyingGiraffe/vnn](https://github.com/FlyingGiraffe/vnn):

- `rotations.py` (new) replaces PyTorch3D in the segmentation scripts and adds rotation about the vertical axis.
- `train_partseg.py` and `test_partseg.py` gain a seed, a training-data fraction, less frequent evaluation,
  last-epoch checkpoints and JSON scores, plus fixes for current NumPy and PyTorch.
- `ShapeNetDataLoader.py` can keep a fixed fraction of each category, and a bug in its caching is fixed.
- `run_experiments.sh` (new) runs the experiments.

The classification scripts (`train_cls.py`, `test_cls.py`) are unchanged and still need PyTorch3D.

## Credits

`vnn/` is by Congyue Deng and co-authors, under the MIT license in [vnn/LICENSE](vnn/LICENSE). Please cite their paper if you use it:

```bibtex
@article{deng2021vn,
  title={Vector Neurons: a general framework for SO(3)-equivariant networks},
  author={Deng, Congyue and Litany, Or and Duan, Yueqi and Poulenard, Adrien and Tagliasacchi, Andrea and Guibas, Leonidas},
  journal={arXiv preprint arXiv:2104.12229},
  year={2021}
}
```
