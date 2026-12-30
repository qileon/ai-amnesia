# Results

Means and standard deviations over the seeds, in percent. Every seed is the mean of ten networks, one for each forgotten class.

## Digits (MNIST), 10 seeds

The original networks recognise 98.7 ± 0.1 of the test images.

| Network | Class recognised | Other classes | New last layer | How sure about the class | Spotted by low sureness | Steps |
| --- | --- | --- | --- | --- | --- | --- |
| Never saw it | 0.0 ± 0.0 | 98.8 ± 0.1 | 96.2 ± 0.3 | 79.4 ± 1.0 | 94.8 ± 0.6 | - |
| Never saw it, same start | 0.0 ± 0.0 | 98.8 ± 0.1 | 96.2 ± 0.2 | 79.0 ± 1.1 | 95.0 ± 0.5 | - |
| Rebuild the last two layers | 0.0 ± 0.0 | 98.8 ± 0.1 | 96.8 ± 0.2 | 78.6 ± 0.9 | 95.0 ± 0.5 | 1000 |
| Replace the last layer | 0.0 ± 0.0 | 98.9 ± 0.1 | 98.8 ± 0.1 | 68.6 ± 0.9 | 97.1 ± 0.2 | 1000 |
| Practise only the rest | 24.1 ± 3.3 | 99.0 ± 0.1 | 98.7 ± 0.1 | 75.5 ± 1.4 | 97.4 ± 0.3 | 1000 |
| Push away, quick | 0.1 ± 0.1 | 96.3 ± 0.8 | 98.1 ± 0.2 | 83.6 ± 2.1 | 82.3 ± 4.0 | 7 |
| Wrong labels, quick | 0.2 ± 0.1 | 93.5 ± 0.9 | 98.0 ± 0.2 | 58.7 ± 2.2 | 93.4 ± 0.6 | 9 |
| Wrong labels, long | 0.0 ± 0.0 | 98.8 ± 0.1 | 99.3 ± 0.1 | 15.0 ± 0.3 | 100.0 ± 0.0 | 1000 |

### Learning the class again

Class recognised after 20, 50 and 100 steps. Last column: other classes after 100 steps with 10 images.

| Network | 1 image | 10 images | 100 images | Other classes |
| --- | --- | --- | --- | --- |
| Never saw it | 0 / 0 / 2 | 0 / 0 / 32 | 0 / 0 / 46 | 96.9 ± 0.4 |
| Never saw it, same start | 0 / 0 / 1 | 0 / 0 / 31 | 0 / 0 / 47 | 96.6 ± 0.7 |
| Rebuild the last two layers | 0 / 6 / 20 | 0 / 58 / 90 | 0 / 73 / 97 | 97.3 ± 0.3 |
| Replace the last layer | 0 / 8 / 29 | 1 / 36 / 90 | 1 / 42 / 96 | 96.9 ± 0.4 |
| Practise only the rest | 51 / 65 / 70 | 71 / 89 / 93 | 75 / 94 / 97 | 99.0 ± 0.1 |
| Push away, quick | 14 / 44 / 60 | 25 / 73 / 92 | 26 / 78 / 97 | 98.8 ± 0.1 |
| Wrong labels, quick | 11 / 44 / 61 | 21 / 80 / 92 | 22 / 85 / 97 | 98.5 ± 0.1 |
| Wrong labels, long | 0 / 0 / 7 | 0 / 0 / 63 | 0 / 0 / 91 | 98.5 ± 0.1 |

### Learning the class again, after every network got a new last layer that never saw the class

Class recognised after 20, 50 and 100 steps. Last column: other classes after 100 steps with 10 images.

| Network | 1 image | 10 images | 100 images | Other classes |
| --- | --- | --- | --- | --- |
| Never saw it | 0 / 4 / 22 | 0 / 26 / 88 | 0 / 33 / 95 | 95.7 ± 0.6 |
| Never saw it, same start | 0 / 5 / 23 | 0 / 29 / 87 | 0 / 36 / 95 | 95.6 ± 0.5 |
| Rebuild the last two layers | 0 / 17 / 28 | 3 / 82 / 91 | 5 / 90 / 98 | 97.6 ± 0.2 |
| Replace the last layer | 0 / 8 / 29 | 1 / 36 / 90 | 1 / 42 / 96 | 96.9 ± 0.4 |
| Practise only the rest | 0 / 3 / 19 | 0 / 22 / 84 | 0 / 28 / 92 | 97.4 ± 0.2 |
| Push away, quick | 0 / 9 / 29 | 0 / 40 / 90 | 1 / 48 / 96 | 97.3 ± 0.2 |
| Wrong labels, quick | 0 / 5 / 22 | 0 / 29 / 86 | 0 / 37 / 94 | 97.9 ± 0.2 |
| Wrong labels, long | 0 / 0 / 2 | 0 / 0 / 25 | 0 / 0 / 55 | 98.6 ± 0.1 |

### New last layer compared with the network that never saw the class

Difference in points for the same seed, and the number of seeds where it is higher.

| Network | Difference | Higher |
| --- | --- | --- |
| Never saw it, same start | 0.0 ± 0.3 | 5 of 10 |
| Rebuild the last two layers | 0.6 ± 0.3 | 9 of 10 |
| Replace the last layer | 2.5 ± 0.3 | 10 of 10 |
| Practise only the rest | 2.4 ± 0.3 | 10 of 10 |
| Push away, quick | 1.9 ± 0.3 | 10 of 10 |
| Wrong labels, quick | 1.8 ± 0.3 | 10 of 10 |
| Wrong labels, long | 3.1 ± 0.3 | 10 of 10 |

## Clothes (Fashion-MNIST), 5 seeds

The original networks recognise 88.7 ± 0.7 of the test images.

| Network | Class recognised | Other classes | New last layer | How sure about the class | Spotted by low sureness | Steps |
| --- | --- | --- | --- | --- | --- | --- |
| Never saw it | 0.0 ± 0.0 | 89.9 ± 0.3 | 81.9 ± 0.8 | 79.1 ± 1.2 | 73.4 ± 1.2 | - |
| Never saw it, same start | 0.0 ± 0.0 | 89.9 ± 0.2 | 81.6 ± 0.9 | 79.2 ± 1.1 | 73.3 ± 1.8 | - |
| Rebuild the last two layers | 0.0 ± 0.0 | 89.9 ± 0.3 | 83.2 ± 0.4 | 79.6 ± 0.6 | 72.3 ± 1.7 | 1000 |
| Replace the last layer | 0.0 ± 0.0 | 90.4 ± 0.2 | 89.7 ± 0.4 | 74.5 ± 0.6 | 79.7 ± 0.9 | 1000 |
| Practise only the rest | 3.5 ± 1.1 | 90.8 ± 0.3 | 89.3 ± 0.3 | 76.5 ± 1.0 | 79.1 ± 1.2 | 1000 |
| Push away, quick | 0.0 ± 0.0 | 87.4 ± 0.7 | 87.9 ± 0.4 | 80.8 ± 0.7 | 64.3 ± 2.2 | 5 |
| Wrong labels, quick | 0.3 ± 0.1 | 82.1 ± 1.6 | 88.0 ± 0.6 | 42.0 ± 3.3 | 88.7 ± 1.5 | 8 |
| Wrong labels, long | 0.0 ± 0.0 | 89.9 ± 0.2 | 92.7 ± 0.4 | 17.6 ± 0.5 | 98.9 ± 0.1 | 1000 |

### Learning the class again

Class recognised after 20, 50 and 100 steps. Last column: other classes after 100 steps with 10 images.

| Network | 1 image | 10 images | 100 images | Other classes |
| --- | --- | --- | --- | --- |
| Never saw it | 0 / 0 / 7 | 0 / 0 / 47 | 0 / 0 / 61 | 84.3 ± 1.3 |
| Never saw it, same start | 0 / 0 / 6 | 0 / 0 / 47 | 0 / 0 / 61 | 83.9 ± 0.4 |
| Rebuild the last two layers | 0 / 2 / 33 | 0 / 29 / 91 | 0 / 40 / 97 | 82.7 ± 0.6 |
| Replace the last layer | 0 / 5 / 40 | 0 / 21 / 91 | 0 / 27 / 96 | 83.7 ± 0.8 |
| Practise only the rest | 20 / 42 / 53 | 32 / 77 / 91 | 34 / 83 / 96 | 88.8 ± 0.3 |
| Push away, quick | 11 / 55 / 66 | 18 / 86 / 93 | 20 / 89 / 96 | 88.2 ± 0.3 |
| Wrong labels, quick | 19 / 54 / 66 | 31 / 86 / 93 | 32 / 89 / 97 | 87.8 ± 0.4 |
| Wrong labels, long | 0 / 0 / 18 | 0 / 2 / 69 | 0 / 3 / 89 | 88.9 ± 0.4 |

### Learning the class again, after every network got a new last layer that never saw the class

Class recognised after 20, 50 and 100 steps. Last column: other classes after 100 steps with 10 images.

| Network | 1 image | 10 images | 100 images | Other classes |
| --- | --- | --- | --- | --- |
| Never saw it | 0 / 1 / 34 | 0 / 14 / 89 | 0 / 19 / 95 | 81.2 ± 1.2 |
| Never saw it, same start | 0 / 3 / 30 | 0 / 15 / 86 | 0 / 20 / 93 | 81.2 ± 0.6 |
| Rebuild the last two layers | 0 / 11 / 40 | 0 / 60 / 90 | 0 / 70 / 96 | 83.6 ± 0.8 |
| Replace the last layer | 0 / 5 / 40 | 0 / 21 / 91 | 0 / 27 / 96 | 83.7 ± 0.8 |
| Practise only the rest | 0 / 1 / 25 | 0 / 7 / 83 | 0 / 9 / 91 | 85.3 ± 0.7 |
| Push away, quick | 0 / 5 / 37 | 0 / 21 / 92 | 0 / 27 / 96 | 84.7 ± 0.6 |
| Wrong labels, quick | 0 / 2 / 21 | 0 / 11 / 80 | 0 / 15 / 90 | 86.6 ± 1.1 |
| Wrong labels, long | 0 / 0 / 1 | 0 / 0 / 12 | 0 / 0 / 35 | 89.6 ± 0.2 |

### New last layer compared with the network that never saw the class

Difference in points for the same seed, and the number of seeds where it is higher.

| Network | Difference | Higher |
| --- | --- | --- |
| Never saw it, same start | -0.3 ± 0.6 | 3 of 5 |
| Rebuild the last two layers | 1.3 ± 0.6 | 5 of 5 |
| Replace the last layer | 7.8 ± 0.4 | 5 of 5 |
| Practise only the rest | 7.4 ± 0.5 | 5 of 5 |
| Push away, quick | 6.0 ± 0.5 | 5 of 5 |
| Wrong labels, quick | 6.1 ± 0.3 | 5 of 5 |
| Wrong labels, long | 10.8 ± 0.4 | 5 of 5 |
