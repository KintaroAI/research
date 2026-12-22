# Task 00360 · Gentler updates on cold optimizer restarts

[vm-00341](../00341-resident/README.md) retained 7,040 correct updates per specialist, but its live paddle accuracy dropped to 68.07% at 32k. The writer at that point had started without optimizer history. Can we reduce that fluctuation with a smaller learning rate on such visits?

## One change to Replace

Repeat exactly the six-world Replace arm of vm-00341, with its original keys and proposal policy. Its fixed-reference error and signatures are independent of specialist training, so use its verified observation and selection files directly. Reconstruct and compare those choices in the independent audit. Resume from vm-00340 and change only the AdamW step size on a continuous run that started without a resident history. Use 0.000075 instead of 0.0003 from activation until the writer idles or changes, including after that writer becomes resident. Start any subsequent warm activation at the original rate. Keep the same optimizer moments, clocks, update gate, two histories, live predictions and promotion rule. Never consult world labels during learning.

## Test

Start with 6k. Require 50% A+D and paired D+F, 65% D and E, 40% food and 45% paddle at 6k to continue. Report 0, 500, 3k, 6k, 12k, 24k and every 4k to 48k. Compare live and committed predictions with vm-00341 Replace. Require the same access test and every late floor for both readers. That means no wrong or mixed permanent updates, some correct permanent learning in each of the four specialists, at least 60% on both paired tests, 80% D and E, 45% food and 70% paddle. Report the worst and mean late paddle scores and ball counts. A lost average of more than two paddle points is a trade even if the worst case improves. Verify cold and warm rates by replaying training, check the exact weights and scores and keep the closed exam sealed. The regular 800-tick visits mean an improvement here needs a separate transfer test.
