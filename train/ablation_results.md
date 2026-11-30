
### dev

| configuration | accuracy | wrong commits | earliness | searches/req | ms/word | score |
|---|---|---|---|---|---|---|
| baseline | 0.527 | 0 | 0.0% | 1.53 | 0.00 | 20.0 |
| rules, no early commit | 1.000 | 0 | 0.0% | 1.00 | 0.07 | 40.0 |
| hand-written commit states (previous policy) | 1.000 | 0 | 6.3% | 1.00 | 0.15 | 43.8 |
| EV policy, lambda 2.5 | 1.000 | 1 | 10.5% | 1.01 | 0.20 | 45.9 |
| EV policy, lambda 2.75 (final) | 1.000 | 0 | 8.8% | 1.00 | 0.21 | 45.3 |
| EV policy, lambda 3 | 1.000 | 0 | 7.3% | 1.00 | 0.21 | 44.4 |
| EV policy 2.75, rules only (no onnxruntime) | 1.000 | 0 | 8.8% | 1.00 | 0.16 | 45.3 |

### stress-5

| configuration | accuracy | wrong commits | earliness | searches/req | ms/word | score |
|---|---|---|---|---|---|---|
| baseline | 0.123 | 0 | 0.0% | 1.39 | 0.00 | 4.2 |
| rules, no early commit | 0.997 | 0 | 0.0% | 1.00 | 0.14 | 39.9 |
| hand-written commit states (previous policy) | 0.997 | 0 | 2.6% | 1.00 | 0.54 | 41.4 |
| EV policy, lambda 2.5 | 0.997 | 0 | 2.8% | 1.00 | 0.54 | 41.6 |
| EV policy, lambda 2.75 (final) | 0.997 | 0 | 2.8% | 1.00 | 0.55 | 41.6 |
| EV policy, lambda 3 | 0.997 | 0 | 2.7% | 1.00 | 0.55 | 41.5 |
| EV policy 2.75, rules only (no onnxruntime) | 0.983 | 0 | 2.8% | 1.00 | 0.17 | 41.0 |

### stress-6

| configuration | accuracy | wrong commits | earliness | searches/req | ms/word | score |
|---|---|---|---|---|---|---|
| baseline | 0.160 | 0 | 0.0% | 1.42 | 0.00 | 5.6 |
| rules, no early commit | 0.997 | 0 | 0.0% | 1.00 | 0.12 | 39.9 |
| hand-written commit states (previous policy) | 0.997 | 0 | 2.8% | 1.00 | 0.51 | 41.6 |
| EV policy, lambda 2.5 | 0.997 | 1 | 2.9% | 1.00 | 0.54 | 41.3 |
| EV policy, lambda 2.75 (final) | 0.997 | 0 | 2.8% | 1.00 | 0.54 | 41.6 |
| EV policy, lambda 3 | 0.997 | 0 | 2.8% | 1.00 | 0.53 | 41.6 |
| EV policy 2.75, rules only (no onnxruntime) | 0.987 | 0 | 2.8% | 1.00 | 0.16 | 41.2 |

### stress-7

| configuration | accuracy | wrong commits | earliness | searches/req | ms/word | score |
|---|---|---|---|---|---|---|
| baseline | 0.127 | 0 | 0.0% | 1.43 | 0.00 | 4.2 |
| rules, no early commit | 1.000 | 0 | 0.0% | 1.00 | 0.12 | 40.0 |
| hand-written commit states (previous policy) | 1.000 | 0 | 2.4% | 1.00 | 0.58 | 41.4 |
| EV policy, lambda 2.5 | 1.000 | 0 | 2.6% | 1.00 | 0.63 | 41.6 |
| EV policy, lambda 2.75 (final) | 1.000 | 0 | 2.6% | 1.00 | 0.67 | 41.5 |
| EV policy, lambda 3 | 1.000 | 0 | 2.4% | 1.00 | 0.58 | 41.4 |
| EV policy 2.75, rules only (no onnxruntime) | 0.993 | 0 | 2.6% | 1.00 | 0.16 | 41.3 |
