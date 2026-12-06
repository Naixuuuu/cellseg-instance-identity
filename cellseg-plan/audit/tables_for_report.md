<!-- GENERATED FILE - do not edit by hand.
     Produced by make_report_tables.py from instance_audit_summary.json
     and instance_audit.csv. Every number below is read from those files. -->

## Table A1 - Cohort-level instance-mask audit (all 1,044 tiles)

| Quantity | Value |
|---|---|
| Tiles audited | 1044 |
| Label dtypes observed | `uint16 x1044` |
| Minimum nonzero label value (all tiles) | 2 |
| Total instance labels | 107,936 |
| Instances per tile: min / median / max | 14 / 78 / 5500 |
| Tiles carrying any label > 255 | 39 |
| Largest label value observed | 5,501 |
| Tiles with diagonal contact between distinct instances | 232 |
| Tiles where 8-connectivity merges distinct instances | 232 |
| Total instances merged by 8-connectivity | 6,448 |
| Tiles with fragmented instances (one label, >1 component) | 0 |
| Total fragmented instances | 0 |
| Pixel foreground fraction: min / median / max | 0.0088 / 0.2055 / 0.9489 |
| Source groups (inferred from filenames) | 88 |

## Table A2 - Per-staining breakdown

| Staining | Tiles | Instances (median) | Foreground fraction (median) | Tiles with diagonal contact | Instances merged by 8-conn | Source groups |
|---|---|---|---|---|---|---|
| DAPI | 303 | 72.0 | 0.2376 | 57 | 148 | 16 |
| HE | 405 | 92.0 | 0.0712 | 112 | 6,087 | 39 |
| mIF | 60 | 66.5 | 0.9246 | 24 | 36 | 6 |
| ssDNA | 276 | 76.5 | 0.2295 | 39 | 177 | 27 |

## Table A3 - Source groups by tile count (distribution)

| Tiles in the group | Number of source groups |
|---|---|
| 1 | 3 |
| 2 | 7 |
| 3 | 3 |
| 4 | 25 |
| 5 | 3 |
| 6 | 1 |
| 7 | 1 |
| 8 | 10 |
| 9 | 3 |
| 12 | 6 |
| 13 | 3 |
| 15 | 5 |
| 16 | 5 |
| 17 | 1 |
| 19 | 1 |
| 20 | 1 |
| 21 | 1 |
| 30 | 1 |
| 33 | 2 |
| 34 | 1 |
| 45 | 1 |
| 50 | 2 |
| 57 | 1 |
| 108 | 1 |

Total source groups: 88; total tiles: 1044.

Largest groups:

| Source group | Tiles |
|---|---|
| `HH799999864GO_W8` | 108 |
| `Z97914W6` | 57 |
| `CytAssist_FFPE_Human_Skin_Melanoma_tissue` | 50 |
| `Visium_FFPE_Human_Prostate_IF` | 50 |
| `X98655X5` | 45 |
| `Xenium_V1_human_Lung_Cancer_FFPE_he` | 34 |
| `Xenium_V1_Human_Ovarian_Cancer_Addon_FFPE_he` | 33 |
| `Xenium_V1_human_Pancreas_FFPE_he` | 33 |
| `Y96476V7` | 30 |
| `UK799995432_T6` | 21 |

## Table A4 - Tiles with the most instances (top 10)

| Tile | Staining | Instances | Foreground fraction |
|---|---|---|---|
| `Xenium_V1_human_Pancreas_FFPE_he_image_4275-instancemask.tif` | HE | 5,500 | 0.2663 |
| `HH799998676GI_X7-x7920_y13013_w512_h512-instancemask.tif` | HE | 768 | 0.4292 |
| `HH799998676GI_X7-x11089_y1122_w512_h512-instancemask.tif` | HE | 709 | 0.4621 |
| `HH799998676GI_X7-x11199_y7824_w512_h512-instancemask.tif` | HE | 695 | 0.6446 |
| `Y98979X7-x15054_y15838_w512_h512-instancemask.tif` | HE | 677 | 0.3022 |
| `X97466X7-x12184_y11681_w512_h512-instancemask.tif` | HE | 616 | 0.3329 |
| `HH799998676GI_X7-x4760_y18622_w512_h512-instancemask.tif` | HE | 560 | 0.4708 |
| `Y98979X7-x17141_y12304_w512_h512-instancemask.tif` | HE | 529 | 0.1548 |
| `W97937Z5-x18915_y4265_w512_h512-instancemask.tif` | HE | 505 | 0.1887 |
| `HH799998676GI_X7-x7139_y387_w512_h512-instancemask.tif` | HE | 492 | 0.2843 |

## Table A5 - Tiles carrying labels > 255 (all 39)

| Tile | Staining | Instances | Largest label | Labels > 255 |
|---|---|---|---|---|
| `Xenium_V1_human_Pancreas_FFPE_he_image_4275-instancemask.tif` | HE | 5,500 | 5,501 | 5246 |
| `HH799998676GI_X7-x7920_y13013_w512_h512-instancemask.tif` | HE | 768 | 769 | 514 |
| `HH799998676GI_X7-x11089_y1122_w512_h512-instancemask.tif` | HE | 709 | 710 | 455 |
| `HH799998676GI_X7-x11199_y7824_w512_h512-instancemask.tif` | HE | 695 | 696 | 441 |
| `Y98979X7-x15054_y15838_w512_h512-instancemask.tif` | HE | 677 | 678 | 423 |
| `X97466X7-x12184_y11681_w512_h512-instancemask.tif` | HE | 616 | 617 | 362 |
| `HH799998676GI_X7-x4760_y18622_w512_h512-instancemask.tif` | HE | 560 | 561 | 306 |
| `Y98979X7-x17141_y12304_w512_h512-instancemask.tif` | HE | 529 | 530 | 275 |
| `W97937Z5-x18915_y4265_w512_h512-instancemask.tif` | HE | 505 | 506 | 251 |
| `HH799998676GI_X7-x7139_y387_w512_h512-instancemask.tif` | HE | 492 | 493 | 238 |
| `Z97914W6-x9794_y8386_w512_h512-instancemask.tif` | HE | 486 | 487 | 232 |
| `W97933U4-x14715_y12825_w512_h512-instancemask.tif` | HE | 472 | 473 | 218 |
| `Z97914W8-x14270_y11858_w512_h512-instancemask.tif` | HE | 470 | 471 | 216 |
| `W97938W4-x6380_y13137_w512_h512-instancemask.tif` | HE | 459 | 460 | 205 |
| `Y98979X7-x9111_y14934_w512_h512-instancemask.tif` | HE | 435 | 436 | 181 |
| `W97938W4-x11819_y11407_w512_h512-instancemask.tif` | HE | 432 | 433 | 178 |
| `Y98979X7-x14767_y17375_w512_h512-instancemask.tif` | HE | 398 | 399 | 144 |
| `Z99999Z8-x7936_y14080_w256_h256-instancemask.tif` | mIF | 390 | 391 | 136 |
| `W97937Z5-x15698_y14637_w512_h512-instancemask.tif` | HE | 374 | 375 | 120 |
| `W97933U4-x12411_y10500_w512_h512-instancemask.tif` | HE | 370 | 371 | 116 |
| `W97937Z5-x8253_y18750_w512_h512-instancemask.tif` | HE | 362 | 363 | 108 |
| `Z97914W6-x14268_y13472_w512_h512-instancemask.tif` | HE | 356 | 357 | 102 |
| `Z99999Z8-x9216_y13312_w256_h256-instancemask.tif` | mIF | 350 | 351 | 96 |
| `Z97914W8-x11526_y13815_w512_h512-instancemask.tif` | HE | 349 | 350 | 95 |
| `UK799990889_W1-x20851_y11115_w512_h512-instancemask.tif` | HE | 340 | 341 | 86 |
| `X97873Y7-x16891_y11467_w512_h512-instancemask.tif` | HE | 320 | 321 | 66 |
| `Z99997Z8-x21504_y14848_w256_h256-instancemask.tif` | mIF | 295 | 296 | 41 |
| `X98668W8-x10546_y10381_w256_h256-instancemask.tif` | ssDNA | 287 | 288 | 33 |
| `Z99997Z8-x20224_y17408_w256_h256-instancemask.tif` | mIF | 285 | 286 | 31 |
| `W97943W4-x15488_y8778_w512_h512-instancemask.tif` | HE | 282 | 283 | 28 |
| `Z97914W7-x16384_y13824_w512_h512-instancemask.tif` | HE | 272 | 273 | 18 |
| `HH799999876GO_V8-x8075_y16487_w256_h256-instancemask.tif` | ssDNA | 272 | 273 | 18 |
| `Z99998Z8-x11520_y13056_w256_h256-instancemask.tif` | mIF | 270 | 271 | 16 |
| `Z97914W6-x6656_y15872_w512_h512-instancemask.tif` | HE | 267 | 268 | 13 |
| `X98668W8-x10546_y10637_w256_h256-instancemask.tif` | ssDNA | 266 | 267 | 12 |
| `Z97814Y7-x8575_y13821_w512_h512-instancemask.tif` | HE | 264 | 265 | 10 |
| `Z97914W6-x10184_y6620_w512_h512-instancemask.tif` | HE | 264 | 265 | 10 |
| `Z99999Z8-x12032_y14336_w256_h256-instancemask.tif` | mIF | 264 | 265 | 10 |
| `Z97914W6-x8746_y10566_w512_h512-instancemask.tif` | HE | 262 | 263 | 8 |
