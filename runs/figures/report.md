# Results

## Main comparison (4 moving robots, 20x20 m, held-out layouts)

| Controller | Success | Collision | Timeout | SPL | Time to goal (s, successes only) | Seeds | Episodes |
|---|---|---|---|---|---|---|---|
| Random policy | 1.0% (± 1.4 CI) | 31.5% (± 6.4 CI) | 67.5% (± 6.5 CI) | 0.00 | 32.50 | 1 | 200 |
| PPO, pixels (from scratch) | 77.2% ± 10.3 | 18.0% ± 7.8 | 4.8% ± 2.5 | 0.68 ± 0.10 | 7.82 ± 0.36 | 2 | 400 |
| BC + PPO, pixels (1 frame) | 86.0% ± 4.2 | 13.0% ± 5.7 | 1.0% ± 1.4 | 0.72 ± 0.05 | 6.28 ± 0.47 | 2 | 400 |
| BC + PPO, pixels (4 frames) | 75.7% ± 4.5 | 22.3% ± 2.4 | 2.0% ± 2.2 | 0.60 ± 0.06 | 6.61 ± 0.42 | 3 | 600 |
| BC + PPO, pixels, color-coded | 78.8% ± 1.1 | 19.8% ± 0.4 | 1.5% ± 0.7 | 0.65 ± 0.01 | 6.23 ± 0.03 | 2 | 400 |
| PPO, ray-cast sensor | 77.8% ± 1.2 | 14.7% ± 0.3 | 7.5% ± 1.3 | 0.69 ± 0.02 | 11.33 ± 0.85 | 3 | 600 |
| Privileged planner + ORCA | 83.8% (± 3.6 CI) | 10.0% (± 2.9 CI) | 6.2% (± 2.4 CI) | 0.79 | 8.03 | 1 | 400 |

### Collisions per 100 episodes, by personality of the robot hit

| config     |   Blocker |   Oblivious |   Polite |
|:-----------|----------:|------------:|---------:|
| pix        |       9.5 |         8   |      0.5 |
| pix1bc     |       8.2 |         4.5 |      0.2 |
| pixbc      |      12.2 |         7.8 |      2.3 |
| pixcolorbc |      10.8 |         7.2 |      1.8 |
| random     |      14.5 |        16.5 |      0.5 |
| rays       |       5.3 |         9   |      0.3 |
| teacher    |       4.5 |         5.5 |      0   |

## Density sweep (success rate)

| config     |    2 |    4 |    8 |   12 |
|:-----------|-----:|-----:|-----:|-----:|
| pix        | 78.4 | 71.6 | 62   | 55.3 |
| pix1bc     | 91.3 | 87.5 | 80.8 | 66.8 |
| pixbc      | 88.5 | 75   | 66.3 | 50.6 |
| pixcolorbc | 93.8 | 81.7 | 71.2 | 59.6 |
| random     |  0   |  1   |  0   |  0   |
| rays       | 75.3 | 74.7 | 56.7 | 40.4 |
| teacher    | 87   | 85.5 | 83.5 | 76   |

## Linear probe on policy features (nearest robot, when it is in view; 5-fold CV grouped by episode)

| Model features | Samples | Episodes | Personality from features | From true geometry only | Majority class | Relative-velocity R² |
|---|---|---|---|---|---|---|
| pix1bc_s1 | 8000 | 265 | 37.0% | 45.3% | 42.1% | 0.14 |
| pix1bc_s2 | 8000 | 241 | 37.3% | 40.3% | 36.5% | 0.06 |
| pix_s1 | 8000 | 231 | 31.9% | 36.8% | 39.3% | 0.19 |
| pix_s2 | 8000 | 245 | 36.5% | 41.9% | 41.9% | 0.20 |
| pixbc_s1 | 8000 | 222 | 35.6% | 44.0% | 40.3% | 0.05 |
| pixbc_s2 | 8000 | 268 | 32.9% | 34.6% | 35.8% | 0.15 |
| pixbc_s3 | 8000 | 253 | 36.9% | 44.0% | 39.7% | 0.09 |
| pixcolorbc_s1 | 8000 | 239 | 39.4% | 38.6% | 37.6% | 0.10 |
| pixcolorbc_s2 | 8000 | 223 | 38.9% | 39.3% | 39.7% | 0.11 |
| rays_s1 | 8000 | 205 | 36.1% | 40.5% | 41.7% | 0.09 |
| rays_s2 | 8000 | 250 | 37.7% | 45.6% | 45.6% | 0.06 |
| rays_s3 | 8000 | 234 | 37.1% | 45.3% | 45.3% | 0.10 |
