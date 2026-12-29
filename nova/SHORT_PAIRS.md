# Matched results for short prompt refresh

See the [workload and conclusions](SHORT_VOCAB.md) for the model, launch order and controls. Engine seconds cover generation. Client seconds cover the whole streaming request. Output counts include reasoning.

The three values in each timing and acceptance cell follow the same order, with refresh **off**, **long prompts only**, and **long plus warm short prompts**. The two reply checks compare the last variant to the first and second respectively. Each check uses the complete streamed text including reasoning.

## 32,768 input tokens

| Order | Case | Output | Accepted drafts | Engine seconds | Client seconds | Same reply |
| --- | --- |  ---: | ---: | ---: | ---: | ---: |
| Forward | code32-1 | 96 | 24 / 63 / 60 | 0.97 / 0.58 / 0.59 | 6.894 / 6.465 / 6.470 | yes / yes |
| Forward | review32-1 | 96 | 56 / 58 / 61 | 0.61 / 0.63 / 0.63 | 6.440 / 6.556 / 6.592 | yes / no |
| Forward | code32-2 | 96 | 60 / 62 / 64 | 0.59 / 0.57 / 0.58 | 6.494 / 6.433 / 6.470 | yes / no |
| Forward | review32-2 | 96 | 58 / 60 / 64 | 0.58 / 0.58 / 0.53 | 6.429 / 6.500 / 6.493 | no / no |
| Reverse | review32-2 | 96 | 25 / 59 / 58 | 1.08 / 0.60 / 0.68 | 6.996 / 6.457 / 6.539 | no / yes |
| Reverse | code32-2 | 96 | 57 / 63 / 64 | 0.56 / 0.55 / 0.58 | 6.396 / 6.505 / 6.526 | no / no |
| Reverse | review32-1 | 96 | 54 / 59 / 59 | 0.70 / 0.61 / 0.57 | 6.663 / 6.503 / 6.448 | no / no |
| Reverse | code32-1 | 96 | 61 / 62 / 65 | 0.53 / 0.56 / 0.51 | 6.378 / 6.529 / 6.456 | no / no |

## 512 input tokens, first four tasks

| Order | Case | Output | Accepted drafts | Engine seconds | Client seconds | Same reply |
| --- | --- |  ---: | ---: | ---: | ---: | ---: |
| Forward | code1 | 192 | 136 / 106 / 147 | 0.84 / 1.17 / 0.70 | 1.299 / 1.661 / 1.137 | no / no |
| Forward | prose1 | 192 | 103 / 107 / 108 | 1.20 / 1.18 / 1.18 | 1.647 / 1.648 / 1.625 | no / no |
| Forward | code2 | 192 | 113 / 113 / 111 | 1.01 / 1.00 / 1.07 | 1.458 / 1.431 / 1.524 | no / no |
| Forward | prose2 | 192 | 136 / 134 / 134 | 0.79 / 0.87 / 0.84 | 1.222 / 1.296 / 1.279 | no / no |
| Reverse | prose2 | 192 | 121 / 134 / 134 | 1.02 / 0.90 / 0.96 | 1.456 / 1.349 / 1.446 | no / no |
| Reverse | code2 | 192 | 110 / 112 / 116 | 1.05 / 1.04 / 1.00 | 1.473 / 1.500 / 1.456 | no / no |
| Reverse | prose1 | 192 | 102 / 116 / 99 | 1.09 / 1.00 / 1.17 | 1.514 / 1.403 / 1.608 | no / no |
| Reverse | code1 | 192 | 103 / 142 / 102 | 1.10 / 0.73 / 1.12 | 1.544 / 1.198 / 1.564 | no / no |

## 512 input tokens, eight follow-ups

| Order | Case | Output | Accepted drafts | Engine seconds | Client seconds | Same reply |
| --- | --- |  ---: | ---: | ---: | ---: | ---: |
| Forward | code3 | 256 | 139 / 125 / 148 | 1.48 / 1.72 / 1.39 | 1.930 / 2.236 / 1.868 | no / no |
| Forward | prose3 | 256 | 185 / 184 / 176 | 0.98 / 1.04 / 1.10 | 1.411 / 1.489 / 1.515 | no / no |
| Forward | code4 | 256 | 169 / 149 / 174 | 1.15 / 1.37 / 1.12 | 1.568 / 1.806 / 1.595 | no / no |
| Forward | prose4 | 256 | 125 / 132 / 143 | 1.70 / 1.60 / 1.42 | 2.172 / 2.065 / 1.868 | no / no |
| Forward | code5 | 256 | 137 / 116 / 131 | 1.44 / 1.70 / 1.55 | 1.881 / 2.157 / 2.002 | no / no |
| Forward | prose5 | 256 | 176 / 169 / 141 | 1.11 / 1.22 / 1.44 | 1.516 / 1.648 / 1.873 | no / no |
| Forward | code6 | 256 | 171 / 171 / 172 | 1.11 / 1.16 / 1.10 | 1.509 / 1.581 / 1.526 | no / no |
| Forward | prose6 | 256 | 232 / 230 / 230 | 0.52 / 0.58 / 0.55 | 0.885 / 0.976 / 0.921 | yes / yes |
| Reverse | prose6 | 256 | 230 / 230 / 233 | 0.57 / 0.55 / 0.54 | 0.961 / 0.928 / 0.913 | yes / yes |
| Reverse | code6 | 256 | 167 / 165 / 172 | 1.17 / 1.20 / 1.09 | 1.629 / 1.641 / 1.549 | no / no |
| Reverse | prose5 | 256 | 172 / 128 / 175 | 1.12 / 1.53 / 1.07 | 1.529 / 1.944 / 1.463 | no / no |
| Reverse | code5 | 256 | 131 / 122 / 136 | 1.57 / 1.64 / 1.49 | 2.022 / 2.064 / 1.938 | no / no |
| Reverse | prose4 | 256 | 141 / 125 / 145 | 1.40 / 1.63 / 1.34 | 1.802 / 2.076 / 1.777 | no / no |
| Reverse | code4 | 256 | 168 / 167 / 140 | 1.13 / 1.16 / 1.50 | 1.529 / 1.579 / 1.906 | no / no |
| Reverse | prose3 | 256 | 135 / 177 / 133 | 1.44 / 1.05 / 1.48 | 1.842 / 1.449 / 1.910 | no / no |
| Reverse | code3 | 256 | 137 / 147 / 145 | 1.43 / 1.33 / 1.36 | 1.878 / 1.766 / 1.795 | no / no |

## Targeted edits

| Order | Case | Output | Accepted drafts | Engine seconds | Client seconds | Same reply |
| --- | --- |  ---: | ---: | ---: | ---: | ---: |
| Forward | patch | 384 | 315 / 311 / 320 | 1.53 / 1.54 / 1.61 | 2.098 / 2.096 / 2.163 | no / no |
| Forward | records | 384 | 327 / 312 / 313 | 1.09 / 1.29 / 1.26 | 1.615 / 1.825 / 1.795 | no / no |
| Forward | reformat | 384 | 317 / 306 / 318 | 1.24 / 1.34 / 1.23 | 1.756 / 1.884 / 1.762 | no / no |
| Reverse | reformat | 384 | 309 / 316 / 315 | 1.44 / 1.36 / 1.36 | 2.006 / 1.923 / 1.934 | no / no |
| Reverse | records | 384 | 324 / 308 / 315 | 1.09 / 1.30 / 1.16 | 1.611 / 1.790 / 1.656 | no / no |
| Reverse | patch | 384 | 317 / 314 / 323 | 1.44 / 1.42 / 1.31 | 2.002 / 1.967 / 1.854 | no / no |

## Short requests on a new worker

These timings compare **long prompts only** and **long plus warm short prompts**. Each worker ran forward then reverse with no earlier generation or context reuse.

| Order | Case | Output | Engine seconds | Client seconds | Same reply |
| --- | --- |  ---: | ---: | ---: | ---: |
| Forward | code1 | 192 | 1.44 / 1.34 | 3.065 / 2.906 | no |
| Forward | prose1 | 192 | 1.12 / 1.10 | 1.556 / 1.530 | no |
| Forward | code2 | 192 | 0.90 / 0.99 | 1.363 / 1.498 | no |
| Forward | prose2 | 192 | 0.80 / 0.73 | 1.231 / 1.173 | no |
| Forward | code3 | 256 | 1.54 / 1.45 | 1.987 / 1.936 | no |
| Forward | prose3 | 256 | 1.01 / 1.43 | 1.419 / 1.830 | no |
| Forward | code4 | 256 | 1.26 / 1.32 | 1.665 / 1.734 | no |
| Forward | prose4 | 256 | 1.48 / 1.44 | 1.879 / 1.816 | no |
| Forward | code5 | 256 | 1.42 / 1.45 | 1.846 / 1.860 | no |
| Forward | prose5 | 256 | 1.04 / 1.35 | 1.460 / 1.742 | no |
| Forward | code6 | 256 | 1.10 / 1.18 | 1.513 / 1.595 | no |
| Forward | prose6 | 256 | 0.49 / 0.49 | 0.853 / 0.871 | yes |
| Reverse | prose2 | 192 | 0.67 / 0.71 | 1.066 / 1.110 | no |
| Reverse | code2 | 192 | 1.00 / 0.91 | 1.443 / 1.348 | no |
| Reverse | prose1 | 192 | 0.98 / 0.99 | 1.383 / 1.386 | no |
| Reverse | code1 | 192 | 0.96 / 0.93 | 1.412 / 1.344 | no |
| Reverse | prose6 | 256 | 0.49 / 0.46 | 0.874 / 0.852 | no |
| Reverse | code6 | 256 | 1.17 / 1.10 | 1.601 / 1.515 | no |
| Reverse | prose5 | 256 | 1.12 / 1.05 | 1.531 / 1.434 | no |
| Reverse | code5 | 256 | 1.42 / 1.58 | 1.864 / 1.992 | no |
| Reverse | prose4 | 256 | 1.32 / 1.27 | 1.750 / 1.660 | no |
| Reverse | code4 | 256 | 1.09 / 1.26 | 1.509 / 1.668 | no |
| Reverse | prose3 | 256 | 1.06 / 1.03 | 1.469 / 1.409 | no |
| Reverse | code3 | 256 | 1.31 / 1.41 | 1.771 / 1.870 | no |

## Follow-up prompts without padding

After the two short orders, each worker received the same twelve new tasks with a 192-token output cap. These cells compare **long prompts only** and **long plus warm short prompts**.

| Case | Input | Output | Engine seconds | Client seconds | Same reply |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev1 | 71 | 192 | 1.50 / 1.18 | 1.776 / 1.434 | no |
| write1 | 71 | 192 | 1.00 / 1.02 | 1.193 / 1.234 | no |
| dev2 | 66 | 192 | 1.26 / 1.12 | 1.504 / 1.381 | no |
| write2 | 66 | 192 | 1.18 / 1.34 | 1.375 / 1.574 | no |
| dev3 | 62 | 192 | 1.05 / 1.01 | 1.270 / 1.222 | no |
| write3 | 52 | 192 | 1.57 / 1.41 | 1.789 / 1.643 | no |
| dev4 | 62 | 192 | 1.09 / 1.06 | 1.303 / 1.268 | no |
| write4 | 59 | 192 | 1.28 / 1.28 | 1.450 / 1.478 | no |
| dev5 | 53 | 192 | 1.05 / 1.02 | 1.203 / 1.185 | no |
| write5 | 59 | 192 | 1.61 / 1.39 | 1.825 / 1.623 | no |
| dev6 | 54 | 192 | 1.13 / 1.13 | 1.355 / 1.350 | no |
| write6 | 56 | 192 | 1.26 / 1.14 | 1.442 / 1.311 | no |

## New workers starting with unpadded questions

The new build ran first in this pair of launches. Each worker ran the unpadded set in reverse, then forward, then a single reverse pass of the 512-token set. Each row compares **long prompts only** with **long plus warm short prompts**.

| Order | Case | Output | Engine seconds | Client seconds | Same reply |
| --- | --- |  ---: | ---: | ---: | ---: |
| Reverse | write6 | 192 | 1.50 / 1.53 | 2.775 / 2.815 | yes |
| Reverse | dev6 | 192 | 1.47 / 1.53 | 1.681 / 1.748 | no |
| Reverse | write5 | 192 | 1.48 / 1.54 | 1.686 / 1.755 | no |
| Reverse | dev5 | 192 | 1.31 / 1.34 | 1.514 / 1.548 | no |
| Reverse | write4 | 192 | 1.38 / 1.47 | 1.589 / 1.693 | no |
| Reverse | dev4 | 192 | 1.32 / 1.17 | 1.539 / 1.402 | no |
| Reverse | write3 | 192 | 1.13 / 1.24 | 1.331 / 1.464 | no |
| Reverse | dev3 | 192 | 1.13 / 1.09 | 1.358 / 1.306 | no |
| Reverse | write2 | 192 | 1.14 / 1.12 | 1.356 / 1.322 | no |
| Reverse | dev2 | 192 | 1.34 / 1.18 | 1.564 / 1.439 | no |
| Reverse | write1 | 192 | 0.99 / 1.04 | 1.170 / 1.241 | no |
| Reverse | dev1 | 192 | 1.40 / 1.08 | 1.622 / 1.306 | no |
| Forward | dev1 | 192 | 1.05 / 1.08 | 1.242 / 1.282 | no |
| Forward | write1 | 192 | 0.90 / 0.80 | 1.073 / 0.984 | no |
| Forward | dev2 | 192 | 0.96 / 0.93 | 1.152 / 1.102 | no |
| Forward | write2 | 192 | 0.87 / 0.99 | 1.021 / 1.145 | no |
| Forward | dev3 | 192 | 0.89 / 0.84 | 1.050 / 0.978 | no |
| Forward | write3 | 192 | 1.04 / 0.96 | 1.240 / 1.128 | no |
| Forward | dev4 | 192 | 1.00 / 0.92 | 1.196 / 1.085 | no |
| Forward | write4 | 192 | 1.29 / 1.04 | 1.451 / 1.191 | no |
| Forward | dev5 | 192 | 0.93 / 0.97 | 1.085 / 1.127 | no |
| Forward | write5 | 192 | 1.45 / 1.15 | 1.658 / 1.360 | no |
| Forward | dev6 | 192 | 1.20 / 1.04 | 1.411 / 1.250 | no |
| Forward | write6 | 192 | 1.14 / 1.10 | 1.298 / 1.277 | no |
| Reverse | prose2 | 192 | 0.90 / 0.86 | 1.373 / 1.310 | no |
| Reverse | code2 | 192 | 1.09 / 0.96 | 1.577 / 1.421 | no |
| Reverse | prose1 | 192 | 1.05 / 1.02 | 1.461 / 1.459 | no |
| Reverse | code1 | 192 | 1.09 / 0.82 | 1.568 / 1.314 | no |
| Reverse | prose6 | 256 | 0.64 / 0.58 | 1.041 / 1.002 | yes |
| Reverse | code6 | 256 | 1.25 / 1.14 | 1.813 / 1.646 | no |
| Reverse | prose5 | 256 | 1.17 / 1.08 | 1.604 / 1.490 | no |
| Reverse | code5 | 256 | 1.74 / 1.49 | 2.222 / 1.925 | no |
| Reverse | prose4 | 256 | 1.43 / 1.46 | 1.847 / 1.899 | no |
| Reverse | code4 | 256 | 1.29 / 1.12 | 1.722 / 1.589 | no |
| Reverse | prose3 | 256 | 1.49 / 1.09 | 1.909 / 1.509 | no |
| Reverse | code3 | 256 | 1.49 / 1.37 | 1.970 / 1.800 | no |

## Unpadded questions

Use one user message per case, a fresh cache salt, temperature zero and a 192-token cap. The [short runner](bench_short.py) contains the separate 512-token workshop prompts.

| Case | User message |
| --- | --- |
| dev1 | Write a Python function coalesce_slots(slots, jitter_ms) to merge overlapping maintenance windows without mutating the input. Show tests for a zero-length window, identical starts, unsorted input, and a gap exactly equal to jitter_ms. Explain the endpoint convention. |
| write1 | Explain how to plan a three-night rail trip from an imaginary inland city called Evest to a seaside village called Koro. Suggest a different activity for each morning, afternoon and evening. Make the second day work in heavy rain, and give a realistic budget in fictional currency. |
| dev2 | Design a SQL query to compute rolling 7-day active accounts by district from checkins(account_id, district, arrived_at). Include days with zero visits, count each account only once per window and discuss indexes. Use PostgreSQL. Start with sample rows. |
| write2 | En français, écris un portrait de 500 mots d'une horlogère qui remonte une pendule à marée dans un phare. Elle change chaque année un élément du cadran. Le récit doit expliquer son choix de cette année sans dialogue. |
| dev3 | Implement a Go function ReadBatches with a context, an input channel of strings and a maximum batch size. Flush only on timeout or capacity. Cover cancellation and closed inputs in runnable tests. Explain how goroutine leaks are prevented. |
| write3 | Write a clear 500-word explanation for a new cook of how the size of the pan and batch size influence browning mushrooms, with a side-by-side kitchen experiment and expected observations. |
| dev4 | Create a TypeScript module reconcileCart that merges a guest cart with a signed-in cart. Preserve store credit, reject mixed currencies, and cap the quantity per item. Give example types, a pure implementation, and five tests. |
| write4 | Escribe una crónica de 500 palabras sobre una radio comunitaria en un pueblo sin carreteras. Narra la primera emisión tras una gran tormenta desde el punto de vista del técnico de sonido. Incluye dos llamadas al estudio. |
| dev5 | Implement a Rust iterator that yields disjoint groups of adjacent samples whose labels agree. Return borrowed slices from an input slice. Include tests for an empty list, a single group, and alternating labels. |
| write5 | Explain why the lunar phases and eclipses occur on different schedules to a curious twelve-year-old. Use a lamp and two balls to describe a home demonstration. Include three wrong predictions and how the demonstration corrects each. |
| dev6 | Write a small Java class TempoMap that converts musical beats to elapsed seconds with piecewise constant tempo changes. Include unit tests at exact tempo boundaries, a worked numeric example and a discussion of precision. |
| write6 | Draft a detailed five-session workshop plan for an amateur audio club making a two-minute radio play. Each session needs an objective, a listening exercise, a specific recording task and a checklist for the next meeting. |
