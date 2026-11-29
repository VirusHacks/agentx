
### dev

| configuration | accuracy | wrong commits | earliness | searches/req | ms/word | score |
|---|---|---|---|---|---|---|
| baseline | 0.527 | 0 | 0.0% | 1.53 | 0.00 | 20.0 |
| rules, no early commit | 1.000 | 0 | 0.0% | 1.00 | 0.14 | 40.0 |
| hand-written commit states (previous policy) | 1.000 | 0 | 6.3% | 1.00 | 0.26 | 43.8 |
| EV policy, lambda 2.5 | 1.000 | 1 | 10.7% | 1.01 | 0.39 | 46.1 |
| EV policy, lambda 2.75 (final) | 1.000 | 0 | 8.5% | 1.00 | 0.40 | 45.1 |
| EV policy, lambda 3 | 1.000 | 0 | 7.1% | 1.00 | 0.44 | 44.2 |
| EV policy 2.75, rules only (no onnxruntime) | 1.000 | 0 | 8.5% | 1.00 | 0.38 | 45.1 |

### stress-5

| configuration | accuracy | wrong commits | earliness | searches/req | ms/word | score |
|---|---|---|---|---|---|---|
| baseline | 0.123 | 0 | 0.0% | 1.39 | 0.00 | 4.2 |
| rules, no early commit | 0.997 | 0 | 0.0% | 1.00 | 0.28 | 39.9 |
| hand-written commit states (previous policy) | 0.997 | 0 | 2.1% | 1.00 | 1.04 | 41.1 |
| EV policy, lambda 2.5 | 0.997 | 1 | 2.3% | 1.00 | 1.09 | 40.9 |
| EV policy, lambda 2.75 (final) | 0.997 | 0 | 2.2% | 1.00 | 1.10 | 41.2 |
| EV policy, lambda 3 | 0.997 | 0 | 2.2% | 1.00 | 1.16 | 41.2 |
| EV policy 2.75, rules only (no onnxruntime) | 0.993 | 0 | 2.2% | 1.00 | 0.33 | 41.0 |

### stress-6

| configuration | accuracy | wrong commits | earliness | searches/req | ms/word | score |
|---|---|---|---|---|---|---|
| baseline | 0.160 | 0 | 0.0% | 1.42 | 0.00 | 5.6 |
| rules, no early commit | 0.990 | 0 | 0.0% | 1.00 | 0.26 | 39.6 |
| hand-written commit states (previous policy) | 0.990 | 0 | 1.9% | 1.00 | 1.03 | 40.7 |
| EV policy, lambda 2.5 | 0.990 | 1 | 1.8% | 1.00 | 1.12 | 40.3 |
| EV policy, lambda 2.75 (final) | 0.990 | 0 | 1.9% | 1.00 | 1.11 | 40.7 |
| EV policy, lambda 3 | 0.990 | 0 | 1.9% | 1.00 | 1.10 | 40.7 |
| EV policy 2.75, rules only (no onnxruntime) | 0.987 | 0 | 1.9% | 1.00 | 0.34 | 40.6 |

### stress-7

| configuration | accuracy | wrong commits | earliness | searches/req | ms/word | score |
|---|---|---|---|---|---|---|
| baseline | 0.127 | 0 | 0.0% | 1.43 | 0.00 | 4.2 |
| rules, no early commit | 0.993 | 0 | 0.0% | 1.00 | 0.27 | 39.7 |
| hand-written commit states (previous policy) | 0.993 | 0 | 1.5% | 1.00 | 1.08 | 40.6 |
| EV policy, lambda 2.5 | 0.993 | 0 | 1.8% | 1.00 | 1.13 | 40.8 |
| EV policy, lambda 2.75 (final) | 0.993 | 0 | 1.6% | 1.00 | 1.14 | 40.7 |
| EV policy, lambda 3 | 0.993 | 0 | 1.5% | 1.00 | 1.18 | 40.6 |
| EV policy 2.75, rules only (no onnxruntime) | 0.983 | 0 | 1.6% | 1.00 | 0.35 | 40.3 |
