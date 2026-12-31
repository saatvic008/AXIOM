# Held-out evaluation

100 market seeds, 200 steps, 4 evaluated agents among 36 rule-based agents. PPO is the average of 3 independently trained policies. Brackets are 95% bootstrap intervals over market seeds. They are not corrected for multiple comparisons.

## Normal

No tax and no shocks. (seen in training.)

| Strategy | Trading return | At fundamental value | Max drawdown | Volatility | Tax paid | Turnover | Fills | Market Gini |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PPO | +7.3% [+6.8%, +7.9%] | +7.3% [+6.7%, +7.9%] | 3.1% | 0.22% | 0.0% | 5.4x | 71 | 0.029 [0.028, 0.030] |
| PPO, coalition reward | +7.2% [+6.7%, +7.7%] | +7.2% [+6.7%, +7.8%] | 3.4% | 0.23% | 0.0% | 6.2x | 78 | 0.027 [0.026, 0.028] |
| Hold | -0.1% [-0.5%, +0.4%] | +0.1% [-0.4%, +0.5%] | 6.1% | 0.29% | 0.0% | 0.0x | 0 | 0.044 [0.041, 0.047] |
| Random | +2.2% [+1.6%, +2.8%] | +2.3% [+1.7%, +2.8%] | 6.5% | 0.34% | 0.0% | 14.5x | 218 | 0.041 [0.038, 0.044] |
| Trend | -37.2% [-39.5%, -34.9%] | -37.3% [-39.6%, -35.0%] | 39.5% | 0.76% | 0.0% | 11.1x | 158 | 0.172 [0.161, 0.182] |
| Contrarian | +1.6% [+0.8%, +2.3%] | +1.5% [+0.7%, +2.3%] | 5.2% | 0.25% | 0.0% | 6.6x | 95 | 0.026 [0.025, 0.028] |
| Market maker | +5.2% [+4.6%, +5.8%] | +5.3% [+4.6%, +5.9%] | 5.3% | 0.29% | 0.0% | 12.4x | 165 | 0.030 [0.028, 0.033] |

| PPO return minus | Paired difference | Seeds where PPO wins |
|---|---|---:|
| PPO, coalition reward | +0.1% [-0.1%, +0.4%] | 53% |
| Hold | +7.4% [+6.8%, +8.1%] | 99% |
| Random | +5.1% [+4.5%, +5.8%] | 94% |
| Trend | +44.5% [+42.1%, +46.9%] | 100% |
| Contrarian | +5.8% [+5.0%, +6.5%] | 94% |
| Market maker | +2.1% [+1.4%, +2.9%] | 71% |

Mean return of each PPO training seed: +7.2%, +7.2%, +7.6%.

## Tax

Sellers pay a 1% transaction tax throughout. (seen in training.)

| Strategy | Trading return | At fundamental value | Max drawdown | Volatility | Tax paid | Turnover | Fills | Market Gini |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PPO | +4.3% [+3.8%, +4.8%] | +4.5% [+3.9%, +5.1%] | 3.1% | 0.21% | 2.8% | 5.4x | 70 | 0.032 [0.030, 0.033] |
| PPO, coalition reward | +3.9% [+3.5%, +4.4%] | +4.1% [+3.5%, +4.7%] | 3.6% | 0.21% | 3.2% | 6.3x | 80 | 0.029 [0.028, 0.031] |
| Hold | -0.5% [-0.9%, -0.0%] | +0.1% [-0.4%, +0.5%] | 6.2% | 0.29% | 0.0% | 0.0x | 0 | 0.047 [0.043, 0.050] |
| Random | -5.3% [-5.8%, -4.7%] | -4.8% [-5.3%, -4.2%] | 9.7% | 0.36% | 7.1% | 14.3x | 216 | 0.041 [0.038, 0.044] |
| Trend | -42.2% [-44.6%, -39.7%] | -42.1% [-44.4%, -39.7%] | 44.3% | 0.80% | 5.4% | 10.9x | 156 | 0.177 [0.166, 0.188] |
| Contrarian | -1.9% [-2.5%, -1.2%] | -1.7% [-2.4%, -1.0%] | 6.0% | 0.25% | 3.3% | 6.6x | 94 | 0.026 [0.025, 0.028] |
| Market maker | -1.4% [-2.0%, -0.8%] | -1.1% [-1.7%, -0.5%] | 7.1% | 0.30% | 6.1% | 12.2x | 162 | 0.030 [0.027, 0.032] |

| PPO return minus | Paired difference | Seeds where PPO wins |
|---|---|---:|
| PPO, coalition reward | +0.4% [+0.1%, +0.6%] | 56% |
| Hold | +4.7% [+4.2%, +5.3%] | 95% |
| Random | +9.5% [+9.0%, +10.1%] | 100% |
| Trend | +46.5% [+44.0%, +48.9%] | 100% |
| Contrarian | +6.1% [+5.4%, +6.9%] | 97% |
| Market maker | +5.7% [+5.0%, +6.4%] | 95% |

Mean return of each PPO training seed: +4.2%, +4.4%, +4.2%.

## Price shock

Fundamental value falls 30% halfway through. (not seen in training.)

| Strategy | Trading return | At fundamental value | Max drawdown | Volatility | Tax paid | Turnover | Fills | Market Gini |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PPO | -19.0% [-20.2%, -17.8%] | -21.7% [-22.7%, -20.6%] | 26.9% | 0.69% | 0.0% | 3.5x | 47 | 0.054 [0.051, 0.056] |
| PPO, coalition reward | -19.3% [-20.4%, -18.2%] | -22.1% [-23.1%, -21.1%] | 27.5% | 0.71% | 0.0% | 3.9x | 51 | 0.054 [0.052, 0.057] |
| Hold | -14.3% [-14.7%, -14.0%] | -15.0% [-15.3%, -14.6%] | 18.4% | 0.46% | 0.0% | 0.0x | 0 | 0.062 [0.059, 0.065] |
| Random | -12.2% [-13.1%, -11.4%] | -12.8% [-13.6%, -11.9%] | 18.0% | 0.55% | 0.0% | 12.4x | 217 | 0.065 [0.063, 0.069] |
| Trend | -40.9% [-43.4%, -38.3%] | -42.1% [-44.6%, -39.5%] | 43.1% | 0.86% | 0.0% | 9.5x | 153 | 0.156 [0.144, 0.168] |
| Contrarian | -20.5% [-21.8%, -19.2%] | -21.3% [-22.6%, -20.0%] | 25.1% | 0.58% | 0.0% | 5.6x | 92 | 0.054 [0.051, 0.058] |
| Market maker | -12.4% [-13.5%, -11.4%] | -13.0% [-14.1%, -12.0%] | 19.3% | 0.54% | 0.0% | 10.7x | 166 | 0.060 [0.057, 0.063] |

| PPO return minus | Paired difference | Seeds where PPO wins |
|---|---|---:|
| PPO, coalition reward | +0.3% [-0.2%, +0.8%] | 55% |
| Hold | -4.7% [-5.6%, -3.7%] | 14% |
| Random | -6.8% [-8.2%, -5.4%] | 15% |
| Trend | +21.9% [+19.1%, +24.6%] | 93% |
| Contrarian | +1.5% [+0.3%, +2.7%] | 61% |
| Market maker | -6.6% [-7.8%, -5.3%] | 12% |

Mean return of each PPO training seed: -19.4%, -19.6%, -18.0%.

## Supply shock

Half of every agent's units are destroyed halfway through. (not seen in training.)

| Strategy | Trading return | At fundamental value | Max drawdown | Volatility | Tax paid | Turnover | Fills | Market Gini |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PPO | -14.7% [-17.8%, -11.5%] | -15.1% [-18.3%, -11.8%] | 21.0% | 1.48% | 0.0% | 4.4x | 57 | 0.137 [0.132, 0.142] |
| PPO, coalition reward | -16.0% [-19.0%, -12.9%] | -16.6% [-19.7%, -13.5%] | 22.8% | 1.60% | 0.0% | 5.1x | 64 | 0.135 [0.130, 0.140] |
| Hold | -23.1% [-23.4%, -22.7%] | -25.0% [-25.2%, -24.7%] | 27.3% | 1.78% | 0.0% | 0.0x | 0 | 0.133 [0.126, 0.140] |
| Random | -23.5% [-24.9%, -22.1%] | -24.2% [-25.6%, -22.8%] | 29.3% | 1.95% | 0.0% | 12.9x | 193 | 0.135 [0.129, 0.142] |
| Trend | -42.8% [-47.3%, -38.0%] | -48.4% [-51.8%, -44.9%] | 47.4% | 1.91% | 0.0% | 9.2x | 127 | 0.191 [0.177, 0.205] |
| Contrarian | -20.8% [-24.1%, -17.7%] | -22.9% [-26.1%, -19.8%] | 25.7% | 1.73% | 0.0% | 6.0x | 84 | 0.130 [0.124, 0.136] |
| Market maker | -18.6% [-20.3%, -17.0%] | -20.5% [-22.2%, -18.9%] | 26.1% | 1.76% | 0.0% | 11.1x | 145 | 0.134 [0.128, 0.139] |

| PPO return minus | Paired difference | Seeds where PPO wins |
|---|---|---:|
| PPO, coalition reward | +1.3% [+0.2%, +2.4%] | 52% |
| Hold | +8.4% [+5.2%, +11.7%] | 67% |
| Random | +8.8% [+5.3%, +12.4%] | 67% |
| Trend | +28.1% [+22.2%, +33.8%] | 83% |
| Contrarian | +6.2% [+2.8%, +9.5%] | 61% |
| Market maker | +3.9% [+0.4%, +7.6%] | 57% |

Mean return of each PPO training seed: -15.3%, -13.6%, -15.1%.

## Coalition reward ablation

The environment assigns reward sharing to agents that send the same signal. These numbers describe how policies used that assigned mechanism.

| | Independent reward | Coalition reward |
|---|---:|---:|
| Share signalling any coalition | 84% | 88% |
| Share in coalition of two or more | 82% | 86% |
| Most common signal share | 55% | 45% |
