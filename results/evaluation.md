# Held-out evaluation

100 market seeds, 200 steps, 4 evaluated agents among 36 rule-based agents. PPO is the average of 3 independently trained policies. Brackets are 95% bootstrap intervals over market seeds. They are not corrected for multiple comparisons.

## Normal

No tax and no shocks. (seen in training.)

| Strategy | Trading return | At fundamental value | Max drawdown | Volatility | Tax paid | Turnover | Fills | Market Gini |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PPO | +7.1% [+6.6%, +7.7%] | +7.1% [+6.5%, +7.7%] | 3.7% | 0.24% | 0.0% | 5.8x | 74 | 0.028 [0.027, 0.029] |
| PPO, coalition reward | +7.3% [+6.9%, +7.8%] | +7.3% [+6.7%, +7.8%] | 3.4% | 0.23% | 0.0% | 6.2x | 79 | 0.027 [0.026, 0.028] |
| Hold | -0.1% [-0.5%, +0.4%] | +0.1% [-0.4%, +0.5%] | 6.1% | 0.29% | 0.0% | 0.0x | 0 | 0.044 [0.041, 0.047] |
| Random | +2.2% [+1.6%, +2.8%] | +2.3% [+1.7%, +2.8%] | 6.5% | 0.34% | 0.0% | 14.5x | 218 | 0.041 [0.038, 0.044] |
| Trend | -37.2% [-39.5%, -34.9%] | -37.3% [-39.6%, -35.0%] | 39.5% | 0.76% | 0.0% | 11.1x | 158 | 0.172 [0.161, 0.182] |
| Contrarian | +1.6% [+0.8%, +2.3%] | +1.5% [+0.7%, +2.3%] | 5.2% | 0.25% | 0.0% | 6.6x | 95 | 0.026 [0.025, 0.028] |
| Market maker | +5.2% [+4.6%, +5.8%] | +5.3% [+4.6%, +5.9%] | 5.3% | 0.29% | 0.0% | 12.4x | 165 | 0.030 [0.028, 0.033] |

| PPO return minus | Paired difference | Seeds where PPO wins |
|---|---|---:|
| PPO, coalition reward | -0.2% [-0.4%, +0.0%] | 47% |
| Hold | +7.2% [+6.7%, +7.8%] | 100% |
| Random | +5.0% [+4.4%, +5.5%] | 95% |
| Trend | +44.3% [+41.9%, +46.7%] | 100% |
| Contrarian | +5.6% [+5.0%, +6.2%] | 96% |
| Market maker | +1.9% [+1.3%, +2.6%] | 75% |

Mean return of each PPO training seed: +7.1%, +6.7%, +7.7%.

## Tax

Sellers pay a 1% transaction tax throughout. (seen in training.)

| Strategy | Trading return | At fundamental value | Max drawdown | Volatility | Tax paid | Turnover | Fills | Market Gini |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PPO | +4.2% [+3.7%, +4.7%] | +4.4% [+3.8%, +5.0%] | 4.0% | 0.24% | 2.9% | 5.8x | 75 | 0.031 [0.030, 0.033] |
| PPO, coalition reward | +4.0% [+3.5%, +4.5%] | +4.2% [+3.6%, +4.8%] | 3.9% | 0.23% | 3.2% | 6.3x | 80 | 0.030 [0.028, 0.031] |
| Hold | -0.5% [-0.9%, -0.0%] | +0.1% [-0.4%, +0.5%] | 6.2% | 0.29% | 0.0% | 0.0x | 0 | 0.047 [0.043, 0.050] |
| Random | -5.3% [-5.8%, -4.7%] | -4.8% [-5.3%, -4.2%] | 9.7% | 0.36% | 7.1% | 14.3x | 216 | 0.041 [0.038, 0.044] |
| Trend | -42.2% [-44.6%, -39.7%] | -42.1% [-44.4%, -39.7%] | 44.3% | 0.80% | 5.4% | 10.9x | 156 | 0.177 [0.166, 0.188] |
| Contrarian | -1.9% [-2.5%, -1.2%] | -1.7% [-2.4%, -1.0%] | 6.0% | 0.25% | 3.3% | 6.6x | 94 | 0.026 [0.025, 0.028] |
| Market maker | -1.4% [-2.0%, -0.8%] | -1.1% [-1.7%, -0.5%] | 7.1% | 0.30% | 6.1% | 12.2x | 162 | 0.030 [0.027, 0.032] |

| PPO return minus | Paired difference | Seeds where PPO wins |
|---|---|---:|
| PPO, coalition reward | +0.2% [-0.0%, +0.5%] | 56% |
| Hold | +4.7% [+4.2%, +5.1%] | 99% |
| Random | +9.5% [+9.0%, +10.0%] | 100% |
| Trend | +46.4% [+43.9%, +48.8%] | 100% |
| Contrarian | +6.1% [+5.5%, +6.7%] | 100% |
| Market maker | +5.6% [+5.0%, +6.2%] | 98% |

Mean return of each PPO training seed: +4.4%, +4.6%, +3.7%.

## Price shock

Fundamental value falls 30% halfway through. (not seen in training.)

| Strategy | Trading return | At fundamental value | Max drawdown | Volatility | Tax paid | Turnover | Fills | Market Gini |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PPO | -19.8% [-21.0%, -18.6%] | -22.3% [-23.4%, -21.3%] | 27.7% | 0.72% | 0.0% | 3.6x | 47 | 0.054 [0.052, 0.057] |
| PPO, coalition reward | -19.2% [-20.2%, -18.1%] | -21.9% [-22.8%, -20.9%] | 27.3% | 0.70% | 0.0% | 3.9x | 51 | 0.054 [0.051, 0.056] |
| Hold | -14.3% [-14.7%, -14.0%] | -15.0% [-15.3%, -14.6%] | 18.4% | 0.46% | 0.0% | 0.0x | 0 | 0.062 [0.059, 0.065] |
| Random | -12.2% [-13.1%, -11.4%] | -12.8% [-13.6%, -11.9%] | 18.0% | 0.55% | 0.0% | 12.4x | 217 | 0.065 [0.063, 0.069] |
| Trend | -40.9% [-43.4%, -38.3%] | -42.1% [-44.6%, -39.5%] | 43.1% | 0.86% | 0.0% | 9.5x | 153 | 0.156 [0.144, 0.168] |
| Contrarian | -20.5% [-21.8%, -19.2%] | -21.3% [-22.6%, -20.0%] | 25.1% | 0.58% | 0.0% | 5.6x | 92 | 0.054 [0.051, 0.058] |
| Market maker | -12.4% [-13.5%, -11.4%] | -13.0% [-14.1%, -12.0%] | 19.3% | 0.54% | 0.0% | 10.7x | 166 | 0.060 [0.057, 0.063] |

| PPO return minus | Paired difference | Seeds where PPO wins |
|---|---|---:|
| PPO, coalition reward | -0.7% [-1.2%, -0.2%] | 30% |
| Hold | -5.5% [-6.4%, -4.5%] | 14% |
| Random | -7.7% [-9.0%, -6.2%] | 14% |
| Trend | +21.0% [+18.2%, +23.8%] | 92% |
| Contrarian | +0.7% [-0.5%, +1.9%] | 56% |
| Market maker | -7.4% [-8.6%, -6.1%] | 13% |

Mean return of each PPO training seed: -20.0%, -19.2%, -20.3%.

## Supply shock

Half of every agent's units are destroyed halfway through. (not seen in training.)

| Strategy | Trading return | At fundamental value | Max drawdown | Volatility | Tax paid | Turnover | Fills | Market Gini |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PPO | -17.5% [-20.6%, -14.3%] | -18.2% [-21.4%, -14.9%] | 24.3% | 1.70% | 0.0% | 4.8x | 61 | 0.135 [0.130, 0.139] |
| PPO, coalition reward | -16.1% [-19.0%, -13.2%] | -16.6% [-19.6%, -13.6%] | 22.6% | 1.59% | 0.0% | 5.1x | 65 | 0.134 [0.129, 0.139] |
| Hold | -23.1% [-23.4%, -22.7%] | -25.0% [-25.2%, -24.7%] | 27.3% | 1.78% | 0.0% | 0.0x | 0 | 0.133 [0.126, 0.140] |
| Random | -23.5% [-24.9%, -22.1%] | -24.2% [-25.6%, -22.8%] | 29.3% | 1.95% | 0.0% | 12.9x | 193 | 0.135 [0.129, 0.142] |
| Trend | -42.8% [-47.3%, -38.0%] | -48.4% [-51.8%, -44.9%] | 47.4% | 1.91% | 0.0% | 9.2x | 127 | 0.191 [0.177, 0.205] |
| Contrarian | -20.8% [-24.1%, -17.7%] | -22.9% [-26.1%, -19.8%] | 25.7% | 1.73% | 0.0% | 6.0x | 84 | 0.130 [0.124, 0.136] |
| Market maker | -18.6% [-20.3%, -17.0%] | -20.5% [-22.2%, -18.9%] | 26.1% | 1.76% | 0.0% | 11.1x | 145 | 0.134 [0.128, 0.139] |

| PPO return minus | Paired difference | Seeds where PPO wins |
|---|---|---:|
| PPO, coalition reward | -1.4% [-2.4%, -0.4%] | 42% |
| Hold | +5.6% [+2.4%, +8.7%] | 59% |
| Random | +6.0% [+2.6%, +9.5%] | 59% |
| Trend | +25.3% [+19.2%, +30.9%] | 81% |
| Contrarian | +3.3% [+0.4%, +6.4%] | 57% |
| Market maker | +1.1% [-2.4%, +4.7%] | 49% |

Mean return of each PPO training seed: -19.8%, -16.8%, -15.9%.

## No trend followers

The ten trend followers are removed from the market. (not seen in training.)

| Strategy | Trading return | At fundamental value | Max drawdown | Volatility | Tax paid | Turnover | Fills | Market Gini |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PPO | +2.5% [+2.2%, +2.8%] | +2.5% [+2.0%, +2.9%] | 1.7% | 0.11% | 0.0% | 2.5x | 32 | 0.010 [0.010, 0.011] |
| PPO, coalition reward | +2.7% [+2.4%, +3.0%] | +2.7% [+2.2%, +3.1%] | 1.5% | 0.11% | 0.0% | 3.0x | 38 | 0.011 [0.010, 0.011] |
| Hold | -0.1% [-0.4%, +0.3%] | +0.1% [-0.4%, +0.5%] | 2.9% | 0.12% | 0.0% | 0.0x | 0 | 0.011 [0.010, 0.012] |
| Random | +0.6% [+0.2%, +1.0%] | +0.8% [+0.3%, +1.3%] | 3.5% | 0.16% | 0.0% | 12.5x | 190 | 0.013 [0.012, 0.014] |
| Trend | -3.8% [-4.5%, -3.1%] | -3.3% [-4.1%, -2.5%] | 7.0% | 0.20% | 0.0% | 6.0x | 84 | 0.018 [0.017, 0.019] |
| Contrarian | -0.2% [-0.6%, +0.2%] | -0.5% [-1.2%, +0.1%] | 2.6% | 0.12% | 0.0% | 4.5x | 68 | 0.008 [0.007, 0.009] |
| Market maker | +3.8% [+3.4%, +4.2%] | +3.8% [+3.3%, +4.2%] | 2.2% | 0.13% | 0.0% | 8.8x | 116 | 0.014 [0.013, 0.015] |

| PPO return minus | Paired difference | Seeds where PPO wins |
|---|---|---:|
| PPO, coalition reward | -0.2% [-0.3%, -0.1%] | 33% |
| Hold | +2.5% [+2.3%, +2.8%] | 96% |
| Random | +1.9% [+1.6%, +2.2%] | 86% |
| Trend | +6.2% [+5.6%, +6.9%] | 95% |
| Contrarian | +2.7% [+2.3%, +3.1%] | 96% |
| Market maker | -1.3% [-1.6%, -1.0%] | 16% |

Mean return of each PPO training seed: +2.5%, +2.0%, +3.0%.

## Coalition reward ablation

The environment assigns reward sharing to agents that send the same signal. These numbers describe how policies used that assigned mechanism.

| | Independent reward | Coalition reward |
|---|---:|---:|
| Share signalling any coalition | 85% | 72% |
| Share in coalition of two or more | 81% | 67% |
| Most common signal share | 39% | 47% |
