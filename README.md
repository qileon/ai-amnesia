# AI amnesia

I trained small networks to read handwritten digits. Then I trained each of them to forget one digit, in six different ways, and tested if the digit was really gone.

The two tests I used can disagree. After long training with wrong labels, a network answers the forgotten digit wrong every time. Showing it 10 images of the digit for 50 training steps does not bring it back, the same as for a network that never saw the digit. But if I only replace its last layer, it recognises 99.3% of the forgotten digit. The network that never saw it gets 96.2%.

![Two tests for what is left of a forgotten digit](figures/two_tests_mnist.png)

Small dots are single seeds, large dots are means.

## Try it

[Open the live demo](https://qileon.github.io/ai-amnesia/), or open `docs/index.html` in a browser. Pick a digit to forget, compare the answers and give the networks a new last layer. You can also draw your own digit.

## How it works

The network has two convolution layers (16 and 32 filters), a hidden layer with 128 units and a last layer with 10 outputs. I trained it for 2,000 steps with Adam and batches of 128 images. It reaches 98.7% on the digits (MNIST) and 88.7% on photos of clothes (Fashion-MNIST).

Then every class is forgotten once, each by its own copy of the network:

| Name | What happens |
| --- | --- |
| Replace the last layer | A new last layer learns only the other nine classes |
| Rebuild the last two layers | The same, but the hidden layer also starts again |
| Practise only the rest | Normal training without the class |
| Wrong labels, quick | Images of the class get random wrong labels. Stops when at most 1% of 1,000 training images are recognised |
| Wrong labels, long | The same for all 1,000 steps |
| Push away, quick | The probability of the right answer is pushed down, with the same stop |

The quick methods needed 5 to 10 steps, the others ran for 1,000.

For comparison, I trained networks that **never saw** the class at all. A network that really forgot should behave like them.

The two tests:

1. **Learning again.** I show the network 10 images of the class together with images of the others and count how much it recognises after 50 steps. The idea is from Hermann Ebbinghaus, who measured how much faster he learned something the second time.
2. **New last layer.** I keep the rest of the network and train a new last layer on all ten classes. This shows if the layers below can still tell the class apart.

## What I found

Means and standard deviations of 10 seeds for the digits and 5 for the clothes. Each seed is the mean over the ten forgotten classes.

| Network | Digits: learning again | Digits: new last layer | Clothes: learning again | Clothes: new last layer |
| --- | --- | --- | --- | --- |
| Never saw it | 0% | 96.2 ± 0.3% | 0% | 81.9 ± 0.8% |
| Rebuild the last two layers | 58% | 96.8 ± 0.2% | 29% | 83.2 ± 0.4% |
| Replace the last layer | 36% | 98.8 ± 0.1% | 21% | 89.7 ± 0.4% |
| Practise only the rest | 89% | 98.7 ± 0.1% | 77% | 89.3 ± 0.3% |
| Push away, quick | 73% | 98.1 ± 0.2% | 86% | 87.9 ± 0.4% |
| Wrong labels, quick | 80% | 98.0 ± 0.2% | 86% | 88.0 ± 0.6% |
| Wrong labels, long | 0% | 99.3 ± 0.1% | 2% | 92.7 ± 0.4% |

**Long training with wrong labels hides the class well.** In the first test it looks like a network that never saw the class. In the second test it is the best of all networks, in every seed on both datasets. I think the reason is simple: to give random answers for a 7, the network first has to notice that it is a 7.

**The hiding has limits.** After 100 steps the digit comes back faster than in the network that never saw it (63% against 32%). The network is also only 15% sure when it sees the forgotten digit, while the one that never saw it is 79% sure. Someone who can see the probabilities can find the hidden class.

**A new last layer needs a comparison.** 96.2% sounds like proof that the digit was still inside, but that is the network that never saw it. Layers that learned nine digits are already good at separating the tenth. Only the difference to this network says something, and on the digits it is small: 3.1 points for the long wrong labels. On the clothes it is 10.8 points.

![New last layer results for each class](figures/by_class.png)

**Most of the fast return was in the last layer.** I gave all networks the same kind of new last layer, trained without the class, and repeated the first test. The network that never saw the digit then reaches 26% after 50 steps, and most of the others are between 22% and 40%. There are two exceptions: the long wrong labels stay at 0%, and rebuild reaches 82%. I do not know why rebuild is so fast.

![Learning a digit again, step by step](figures/relearning.png)

**Practising only the rest is weak forgetting.** After 1,000 steps without the digit, the networks still recognised 24% of it.

All numbers are in [docs/results.md](docs/results.md).

## What is new here and what is not

That a class can stay in the inner layers after forgetting is known. [Gao et al. 2026](https://arxiv.org/abs/2604.08271) show for many methods that a new last layer brings back almost the original accuracy. [Dehghani et al. 2026](https://arxiv.org/abs/2609.02018) bring a class back without any real images and compare with a retrained network. [Ha et al. 2025](https://arxiv.org/abs/2506.01318) bring it back with a few images. [Golatkar et al. 2019](https://arxiv.org/abs/1911.04933) already wrote that hidden information can be found in the weights.

My part is a small comparison of two tests on the same networks, where one method is the best at hiding in one test and the worst in the other. I only did a short search for similar work.

## Limits

- The long wrong labels method sees many images of the class while it "forgets", and the other 1,000-step methods see none. So a part of its 99.3% can be new knowledge from this phase. I did not separate the two.
- 50 steps is my choice. With 100 steps the first test gives a different picture, see above.
- One small network and small images. Forgetting in large models can work differently.
- These are simple methods. I did not test the newest ones from research.

## Run it

```bash
pip install -r requirements.txt
python prepare_data.py            # downloads the images into ../data
python -m unittest discover tests
python run_all.py --datasets mnist --seeds 0 1 2 3 4 5 6 7 8 9
python run_all.py --datasets fashion --seeds 0 1 2 3 4
python figures.py                 # figures and docs/results.md
python export_demo.py             # networks for the browser demo
node tests/net.test.js            # compares the browser network with PyTorch
```

One seed took about 7 minutes on a laptop with an RTX 3060, with a temperature limit. The results are already in `results/`, and finished files are skipped.

## Files

```text
amnesia/net.py        many small networks trained at the same time
amnesia/forget.py     the six ways to forget
amnesia/remember.py   the two tests
docs/                 browser demo and results table
```

## Data and license

The code is under the MIT license. MNIST is by Y. LeCun, C. Cortes and C. J. C. Burges, and Fashion-MNIST by Zalando Research.
