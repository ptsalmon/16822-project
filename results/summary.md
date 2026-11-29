| ckpt | sequence | raw rays | per-frame fit: mean (worst frame) | shared fit | param-avg | shared, true c | f per-frame range | f shared | f true | sd over subsets N=1 -> N=4 |
|---|---|---|---|---|---|---|---|---|---|---|
| dist | LibraryA | 4.11 | 4.11 (6.11) | 4.11 | 4.05 | 3.98 | 303-353 | 331 | 322 | 1.27 -> 0.52 |
| dist | LabRoomA | 3.61 | 3.59 (4.27) | 3.63 | 3.58 | 3.67 | 324-335 | 331 | 322 | 0.50 -> 0.19 |
| dist | ClutterA | 5.87 | 5.78 (6.37) | 5.84 | 5.79 | 6.10 | 350-380 | 370 | 322 | 0.57 -> 0.18 |
| dist | CarparkA | 6.04 | 6.01 (7.03) | 6.02 | 6.01 | 5.99 | 354-371 | 362 | 322 | 0.48 -> 0.17 |
| dist | LivingroomA | 2.19 | 2.04 (4.12) | 1.68 | 2.00 | 1.68 | 302-374 | 349 | 377 | 1.23 -> 0.76 |
| dist | LivingroomC | 2.01 | 2.06 (2.36) | 2.06 | 2.06 | 2.06 | 336-346 | 341 | 377 | 0.20 -> 0.08 |
| dist | HallwayD | 3.93 | 3.86 (5.19) | 3.98 | 3.84 | 3.98 | 400-436 | 425 | 377 | 1.05 -> 0.33 |
| dist | PoolA | 1.14 | 1.09 (2.09) | 0.45 | 0.36 | 0.45 | 355-399 | 375 | 377 | 0.52 -> 0.24 |
| dist | PoolB | 1.80 | 1.73 (2.74) | 1.73 | 1.73 | 1.73 | 396-417 | 408 | 377 | 0.58 -> 0.25 |
| gen | LibraryA | 3.85 | 3.80 (4.97) | 3.89 | 3.77 | 3.89 | 301-329 | 317 | 322 | 0.97 -> 0.42 |
| gen | LabRoomA | 4.68 | 4.53 (5.27) | 4.56 | 4.53 | 4.75 | 323-337 | 329 | 322 | 0.42 -> 0.16 |
| gen | ClutterA | 5.65 | 5.58 (6.14) | 5.61 | 5.57 | 5.76 | 341-358 | 351 | 322 | 0.44 -> 0.14 |
| gen | CarparkA | 4.94 | 4.85 (6.10) | 4.91 | 4.86 | 4.84 | 332-349 | 336 | 322 | 0.65 -> 0.24 |
| gen | LivingroomA | 1.86 | 1.89 (2.89) | 1.86 | 1.92 | 1.86 | 326-357 | 345 | 377 | 0.63 -> 0.23 |
| gen | LivingroomC | 2.35 | 2.49 (2.87) | 2.48 | 2.48 | 2.48 | 328-339 | 334 | 377 | 0.26 -> 0.11 |
| gen | HallwayD | 2.65 | 2.48 (3.84) | 2.49 | 2.49 | 2.49 | 380-411 | 399 | 377 | 0.98 -> 0.46 |
| gen | PoolA | 1.57 | 1.64 (3.62) | 1.48 | 1.66 | 1.48 | 319-375 | 355 | 377 | 0.89 -> 0.32 |
| gen | PoolB | 1.60 | 1.70 (2.73) | 1.73 | 1.72 | 1.73 | 339-371 | 355 | 377 | 0.66 -> 0.25 |

All errors: median angular error (deg) over valid pixels of the original image (every 4th pixel); principal point fixed
at the image centre unless stated. Floor (same fit on true rays): real lens 1.08 deg with
the image centre, 0.02 deg with the true centre; synthetic 0.00 deg.

- shared minus mean per-frame: [-0.0, 0.05, 0.07, 0.0, -0.36, 0.0, 0.12, -0.63, -0.0, 0.09, 0.03, 0.04, 0.06, -0.03, -0.01, 0.0, -0.16, 0.03]
  shared better by > 0.1 deg in 3/18, worse by > 0.1 deg in 1/18, mean change -0.04 deg
- shared vs WORST frame: better in 18/18, by 1.12 deg on average
- shared focal error vs truth: median 6.7 %, max 14.7 %
- shared r(theta) positive and increasing up to >= 120.0 deg in every case (needs 90 real / 92.5 synthetic)
- largest no-ray share over all fits: 0.0000
- fit runtime: median 2 ms, max 18 ms per fit (3000 px per frame, Huber, scipy)
