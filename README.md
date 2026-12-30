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
