# CellGemma on Ubuntu 24.04 LTS

Use the Intel MacBook for CPU experiments and experiment planning. CellGemma training stays on hosted Colab. This kit contains a NumPy benchmark, a fixed menu of 48 experiments and a small cache built from public development data. The local planner is offline. The optional Codex planner uses your signed-in account and consumes usage.

## First run

Install Ubuntu 24.04 LTS amd64 using the [Ubuntu release page](https://releases.ubuntu.com/24.04/). Try the live system first to check Wi-Fi, charging, fan behavior and sleep on your particular Mac. Keep a backup before changing disks. The Server edition is suitable for a command-line machine. If you prefer a local desktop, the Desktop edition works with the same commands below.

After installation use a normal unprivileged account. Ask the administrator of the machine to install the distribution packages once.

```bash
sudo apt update
sudo apt install python3-numpy unzip
```

Extract the Ubuntu kit into a fresh folder. From the extracted folder, check the bundled files and run the first eight trials.

```bash
sha256sum -c SHA256SUMS.txt
python3 research_loop.py --trials 8
```

The example uses only one CPU thread for numerical operations. The output folder is `local-run`. Repeating the same command resumes its existing budget. To extend that directory to all 48 configurations, run the following.

```bash
python3 research_loop.py --trials 48
```

Read `local-run/trials.csv`. It sorts by the worse of the overall percentage RMSE gain and the minimum gain after leaving out one validation donor. Positive values mean less error than zero deviation. The included reference results let you check the numerical installation. Tiny differences from floating point libraries are normal. This grid is small enough to exhaust without calling a language model.

## Optional Codex experiment selection

The Mac runs a separate Codex CLI session. It does not connect this chat to your computer or inherit this conversation. Use a dedicated user account with no personal files, cloud keys, GitHub write tokens, MCP servers or Colab credentials. Read-only filesystem access still allows reads. No inbound connection or remote login service is required.

Install the **Linux x86_64** release using the [official Codex CLI instructions](https://github.com/openai/codex#installing-and-running-codex-cli). Run `codex` and sign in with ChatGPT. Use a current CLI supporting the options in the [command reference](https://developers.openai.com/codex/cli/reference/). Verify sign-in, then request a small planning run.

```bash
codex login status
python3 research_loop.py --planner codex --trials 4 --out agent-run
```

This invokes [codex exec](https://developers.openai.com/codex/noninteractive/) in a temporary directory with a read-only sandbox, an ephemeral session, no user config and a JSON answer schema. The prompt contains experiment identifiers and aggregate development scores. The runner accepts one unused menu ID. It never interprets the answer as Python or a shell command. Its evaluator has no Colab integration. A trial is one CLI invocation, which can involve multiple service requests. The cap is 12 attempted Codex trials per output directory. Each CLI call has a 150-second timeout. A failed call consumes a slot and stops the run. Keep the machine online for the Codex option. The offline planner needs no account.

Create a file named `STOP` inside the selected output folder to stop before the next trial. Rename that file before resuming. A run also stops when its requested total is reached. The saved state stores completed card IDs, the number of attempts, cache digest and planner. Do not mix planners in one output folder.

## What is being tested

The 48 cards combine four readouts (rank two, rank four, graph residual correction or an equal graph blend), four frozen layers (14, 28, 38, 42) and three ridge penalties (0.5, 1 and 2). In a name such as `decoder4-42-p5`, the number after p is ten times the ridge penalty. The first exploration step covers all four readouts before trying new depths and penalties. Codex can pick the order itself.

The compact input contains aggregate inner products and means for 19 conditions in four donors plus five similarity matrices. There are no patient records, raw cell matrices, gene lists, disease labels or model weights. Each score reuses the same small development benchmark. Never promote a winner as independent evidence. The agent cannot change the evaluation split, train CellGemma or decide to spend GPU units.

## Other research harnesses

- [Pi AutoResearch](https://github.com/davebcn87/pi-autoresearch) supports a custom measure command, checks, recorded trials and Git changes. It is a good choice if you want a separate agent to propose actual code changes in a disposable checkout. Keep the evaluation code and held-out data outside that checkout.
- [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) evolves programs against an evaluator. It is a more involved setup. Executing proposed code needs isolation and a separate budget.
- [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) is a useful reference for a fixed metric and experiment budget. Its stock training script requires an NVIDIA GPU.
