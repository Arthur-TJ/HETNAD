# HETNAD implementation excerpts

HETNAD (Heterogeneous Network Adaptive Dismantling) is a deep reinforcement learning framework for sequential node removal in two-layer networks with partially overlapping node sets. SBM-Hetero generates synthetic training graphs with shared and private nodes. CORE-GNN uses heterogeneous encoding, conditional cross-layer fusion, and a role-aware Q-value decoder to score removals on the residual network. An n-step Double DQN learns the dismantling policy on synthetic graphs. The trained policy selects nodes greedily on real networks without fine-tuning.

## Language and dependencies

The implementation uses Python and PyTorch. [requirements.txt](requirements.txt) records a Windows x86-64 reference environment for the libraries used by the excerpts, with Python 3.9.25 and the PyTorch CUDA 12.8 build. The three core library versions for NumPy, NetworkX, and PyTorch are recorded in the paper's attack-defense run. The other pins specify the reference environment. Obtain the matching binaries from the [PyTorch release index](https://pytorch.org/get-started/previous-versions/) and the [PyG wheel index](https://data.pyg.org/whl/torch-2.8.0%2Bcu128.html).

## Reading order

These Python fragments are implementation excerpts for reading alongside Figure 1 and Sections 3.1-3.4 of the paper. Running the original experiments requires the surrounding training and evaluation code.

1. **SBM-Hetero (C1)** shows how the synthetic training graphs are generated.
2. **Residual batch layout (C2)** explains how physical nodes are aligned across layers.
3. **CORE-GNN (C3-C5)** follows the encoder, conditional fusion and role-aware decoder.
4. **Learning objective (C6-C8)** follows the step reward, multi-step target and loss.

See [implementation-excerpts.md](implementation-excerpts.md) for the code and source locations.

See [NOTICE.md](NOTICE.md) for dataset sources, license terms, and third-party code attribution.
