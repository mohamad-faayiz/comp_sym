# Results (final)

Instance mIoU (%) on the ShapeNetPart test set; class mIoU in brackets.

## Exp 1 & 3: rotational robustness (100% training data)

| Model (training) | Aligned | Y-rotated (vertical axis) | SO(3)-rotated | Drop aligned→SO(3) |
|---|---|---|---|---|
| PointNet | 82.4 (77.0) | 60.4 (56.4) | 30.7 (29.9) | 51.6 |
| PointNet + SO(3) aug | 70.5 (59.2) | 70.5 (59.1) | 70.0 (58.5) | 0.5 |
| VN-PointNet | 78.2 (70.4) | 78.2 (70.4) | 78.2 (70.4) | 0.0 |

## Exp 2: training-data efficiency (trained on aligned shapes)

| Model | Test | 10% | 25% | 50% | 100% |
|---|---|---|---|---|---|
| PointNet | aligned | 75.8 | 80.3 | 81.1 | 82.4 |
| PointNet | so3 | 29.4 | 28.5 | 30.4 | 30.7 |
| VN-PointNet | aligned | 60.5 | 69.2 | 75.6 | 78.2 |
| VN-PointNet | so3 | 60.5 | 69.2 | 75.6 | 78.2 |

## Compute cost

| Model | Parameters | Train time, 100% data (min) | Test time, 2874 shapes (s) |
|---|---|---|---|
| PointNet | 8.34 M | 31.7 | 3.8 |
| PointNet + SO(3) aug | 8.34 M | 31.7 | 4.0 |
| VN-PointNet | 5.08 M | 147.8 | 8.9 |

Train times were measured with the two queues sharing one RTX 4090, so they include contention; isolated benchmark at 1024 points, batch 16: VN-PointNet 127 ms/iter, PointNet 12 ms/iter.

## Per-category instance mIoU (100% data)

| Model | Test | Airplane | Bag | Cap | Car | Chair | Earphone | Guitar | Knife | Lamp | Laptop | Motorbike | Mug | Pistol | Rocket | Skateboard | Table |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PointNet | aligned | 80.2 | 67.3 | 78.3 | 70.0 | 88.1 | 69.5 | 89.3 | 83.5 | 77.0 | 95.2 | 60.0 | 90.8 | 79.7 | 50.8 | 70.3 | 82.4 |
| PointNet | so3 | 22.4 | 46.9 | 37.0 | 18.5 | 28.2 | 21.1 | 32.5 | 36.0 | 39.2 | 29.3 | 19.5 | 50.6 | 25.6 | 19.6 | 17.3 | 35.5 |
| PointNet + SO(3) aug | aligned | 70.7 | 51.3 | 62.3 | 48.1 | 77.9 | 50.0 | 84.4 | 75.1 | 64.5 | 40.9 | 34.3 | 52.2 | 61.3 | 42.9 | 56.6 | 75.3 |
| PointNet + SO(3) aug | so3 | 68.1 | 50.9 | 63.2 | 46.4 | 78.1 | 46.3 | 83.7 | 71.9 | 63.4 | 41.6 | 36.2 | 51.3 | 62.8 | 40.3 | 55.8 | 75.7 |
| VN-PointNet | aligned | 75.5 | 63.1 | 76.4 | 61.0 | 85.6 | 61.8 | 89.0 | 78.1 | 77.4 | 76.0 | 42.2 | 85.9 | 68.3 | 51.4 | 55.3 | 79.1 |
| VN-PointNet | so3 | 75.5 | 63.1 | 76.4 | 61.0 | 85.6 | 61.7 | 89.0 | 78.1 | 77.4 | 76.0 | 42.2 | 85.9 | 68.3 | 51.5 | 55.2 | 79.1 |
