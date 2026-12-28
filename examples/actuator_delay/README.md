# Does a measured actuator delay fit the model?

A controller sends a command at moment A. The actuator moves at moment B. A delay model says how long that takes, and time stamps say how long it took. This program checks whether the two can both be true. The numbers are made up.

## The idea

Each fact gives a window for the delay, with a lowest and a highest value.

| Fact | Window |
|------|--------|
| The model: 100 ms, give or take 2 ms | 98 to 102 ms |
| The stamps differ by 104 ms, and the clocks and the detection can be off by 3 ms in total | 101 to 107 ms |

If every fact is right, the true delay is in every window, so the answer is the overlap: 101 to 102 ms. There are three possible answers:

- **An exact window.** The facts agree, and this is what they leave.
- **A contradiction.** The windows do not overlap, so at least one fact is wrong.
- **Unknown.** No fact bounds the delay, so there is no window to give.

## Which fact is wrong?

Two facts that clash cannot tell you which of them is wrong. A second, independent sensor helps. The program then leaves out one fact at a time. If the clash goes away for exactly one fact, that is the one to check first. Otherwise the program prints `not decided`. This is a hint, not a proof: two sensors can be wrong in the same way.

## Run

```bash
cd examples/actuator_delay
mindc build --backend native --out actuator_delay
./actuator_delay | diff - expected_stdout.txt
```

The native backend needs an x86-64 Linux host and no LLVM. [`expected_stdout.txt`](expected_stdout.txt) shows the four cases.

## Limits

- It checks the times of two events, not the actuator signal. Something else must find the moment of the movement first, and the error of that step belongs in the total error.
- The error bounds are inputs. If a bound is too small, the answer can be wrong.
- Times are whole milliseconds here. If you round a stamp, add the rounding to the total error. For a finer unit, change the numbers and the printed `ms`. Keep them far below 1,000,000,000,000, the value that stands for "no bound".

## Background

The overlap of windows is classic mathematics. [CHRONOS](https://star.ga/research/chronos) from STARGA works with constraints between many events and gives the same three kinds of answer. This example is a small separate program, not the CHRONOS code.
