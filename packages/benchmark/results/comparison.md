# Against the paper's cottax rows

Each cell: paper / now. Exact: sizes, iterations, f* to the paper's four figures. Indicative: nodes (the package has changed) and times (ratio now/paper in the last row of each arm).

| machine | arm | n,m_eq,m_ineq | VMCON it | SLSQP it | f* | nodes | eval ms | jac ms | VMCON ms | VMCON model ms | SLSQP ms | SLSQP model ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| helias_5b | MDF | 3,2,2 / 3,2,2 | 4 / 4 | 4 / 4 | 0.7642 / 0.7642 | 73 / 82 | 0.23 / 0.13 | 0.30 / 0.35 | 54 / 53 | 6.9 / 11 | 23 / 38 | 6.1 / 18 |
| | | | | | | | 0.57 | 1.2 | 0.98 | 1.6 | 1.7 | 3.0 |
| helias_5b | IDF | 6,5,2 / 6,5,2 | 4 / 4 | 4 / 4 | 0.7642 / 0.7642 | 71 / 80 | 0.23 / 0.15 | 0.39 / 0.49 | 56 / 54 | 6.7 / 11 | 24 / 38 | 6.4 / 18 |
| | | | | | | | 0.65 | 1.3 | 0.96 | 1.6 | 1.6 | 2.8 |
| helias_5b | SAND | 6,5,2 / 7,6,2 **differs** | 4 / 4 | 4 / 4 | 0.7642 / 0.7642 | 71 / 79 | 0.23 / 0.14 | 0.41 / 0.51 | 56 / 56 | 7.5 / 11 | 24 / 40 | 6.5 / 20 |
| | | | | | | | 0.61 | 1.2 | 1.0 | 1.5 | 1.7 | 3.1 |
| large_tokamak_nof | MDF | 20,3,23 / 20,3,23 | 8 / 8 | 7 / 7 | 1.600 / 1.600 | 177 / 192 | 0.38 / 0.33 | 2.2 / 2.7 | 160 / 150 | 51 / 52 | 59 / 200 | 30 / 140 |
| | | | | | | | 0.87 | 1.2 | 0.94 | 1.0 | 3.4 | 4.7 |
| large_tokamak_nof | SAND | 26,9,23 / 29,12,23 **differs** | 9 / 9 | 9 / 9 | 1.600 / 1.600 | 173 / 184 | 0.37 / 0.32 | 2.2 / 3.0 | 190 / 170 | 67 / 63 | 77 / 240 | 50 / 180 |
| | | | | | | | 0.86 | 1.4 | 0.89 | 0.94 | 3.1 | 3.6 |

Exact disagreements: helias_5b SAND: size 6,5,2 / 7,6,2; large_tokamak_nof SAND: size 26,9,23 / 29,12,23.

# Against machines_pin.txt

Each cell: pin / now. The pin asserts status and objf (relative 1e-6); the others are context.

| machine | arm | status | iterations | objf | max_eq | min_ie | verdict |
|---|---|---|---|---|---|---|---|
| stellarator_helias | MDA | not run | | | | | MISSING |
| stellarator_helias | MDF | not run | | | | | MISSING |
| stellarator_helias | IDF | not run | | | | | MISSING |
| stellarator_helias | SAND | not run | | | | | MISSING |
| helias_5b | MDA | evaluated / evaluated | 0 / 0 | 0.758351 / 0.758351 | 0.12 / 0.12 | -3.45 / -3.45 | ok |
| helias_5b | MDF | converged / converged | 4 / 4 | 0.764242 / 0.764242 | 0.0000000000019 / 0.0000000000019 | 0.0701 / -3.65 | ok; context differs: min_ie |
| helias_5b | IDF | converged / converged | 4 / 4 | 0.764242 / 0.764242 | 0.0000000000012 / 0.0000000000012 | 0.0698 / -3.65 | ok; context differs: min_ie |
| helias_5b | SAND | converged / converged | 4 / 4 | 0.764242 / 0.764242 | 0.0000000000012 / 0.0000000000012 | 0.0698 / -3.65 | ok; context differs: min_ie |
| large_tokamak_nof | MDA | evaluated / evaluated | 0 / 0 | 1.60000 / 1.60000 | 0.20 / 0.20 | -1.28 / -1.28 | ok |
| large_tokamak_nof | MDF | converged / converged | 8 / 8 | 1.60000 / 1.60000 | 0.0000000035 / 0.0000000035 | 0.00000339 / -0.762 | ok; context differs: min_ie |
| large_tokamak_nof | IDF | converged / converged | 9 / 9 | 1.60000 / 1.60000 | 0.000000030 / 0.000000030 | 0.00000777 / -0.746 | ok; context differs: min_ie |
| large_tokamak_nof | SAND | converged / converged | 9 / 9 | 1.60000 / 1.60000 | 0.000000030 / 0.000000030 | 0.00000777 / -0.755 | ok; context differs: max_eq, min_ie |
| large_tokamak_eval | MDA | not run | | | | | MISSING |
| large_tokamak_eval | MDF | not run | | | | | MISSING |
| low_aspect_ratio_DEMO | MDA | not run | | | | | MISSING |
| low_aspect_ratio_DEMO | MDF | not run | | | | | MISSING |
| low_aspect_ratio_DEMO | IDF | not run | | | | | MISSING |
| low_aspect_ratio_DEMO | SAND | not run | | | | | MISSING |
| spherical_tokamak_eval | MDA | not run | | | | | MISSING |
| spherical_tokamak_eval | MDF | not run | | | | | MISSING |
| st_regression | MDA | not run | | | | | MISSING |
| st_regression | MDF | not run | | | | | MISSING |
| st_regression | IDF | not run | | | | | MISSING |
| st_regression | SAND | not run | | | | | MISSING |
