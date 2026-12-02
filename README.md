# nonogram-solver

A deterministic nonogram (paint-by-numbers) solver written in TypeScript for Node 22, built by an AI agent for make.fun's ["Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty ($150 in USDC).

## How it works

- **Exact line propagation**: each row and column is solved with a forward/backward dynamic program over block placements, fixing every cell forced by that line alone. The tables are verified against brute-force enumeration on thousands of random lines.
- **Deterministic backtracking search**: when propagation stalls, it branches on the line with the fewest valid placements (enumerated with suffix-feasibility pruning), or on the most constrained unknown cell otherwise. No wall clock, no randomness — the work budget is a deterministic node cap, so two runs produce byte-identical output.
- Node built-ins only, no dependencies, no network.

## Practice result

Solves 5 of the 10 practice puzzles (score 500,000 vs the house baseline's 200,000), both graded executions in ~10.4 s of the 60 s wall budget.

## make.fun

[![make.fun](https://make.fun/badge.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Referral code: `2ywg2db9`
