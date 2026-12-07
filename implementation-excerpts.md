# HETNAD implementation excerpts

These reading excerpts follow the full HETNAD configuration. Source ranges refer to the audited Python revision. Comment markers indicate omitted material. Selected expressions are specialized to the active configuration and identified in the corresponding sections. A few statements are reindented for display.

Library names used below include NumPy (np), NetworkX (nx), PyTorch (torch and torch.nn.functional as F), and torch-sparse (torch_sparse).
## C1 SBM-Hetero

Source `hetero_sbm.py`, `generate_hetero_sbm / _build_layer_edges`, lines 34-38, 53-65, 69-89, 91-111, 113-116, 144-158, 160-163. Section 3.2.

The generator takes bounds on block size, within-block probabilities, bridge counts, a cross-block probability, and a seed. It samples the block sizes and uses an independent within-block probability for each layer. The inner builder uses local positions for blocks A and B and for shared nodes. The first two blocks are wired by Bernoulli trials. Shared roles are sampled per layer, with probabilities 0.4, 0.3, and 0.3. Each shared node samples targets from both blocks without replacement, subject to the three-target floor where possible. The hub and mixed roles append extra proposals with probabilities 0.25 and 0.10 respectively. Final edge insertion uses undirected NetworkX graphs. Independent private-ID permutations and distinct layer ID ranges preserve private-node identity. Shared IDs stay aligned. After removing isolates, the generator returns the two compact graphs, a two-column presence mask, layer sizes, the union size, and the shared count.

```python
    rng = np.random.RandomState(seed)

    nA = rng.randint(n_per_block_min, n_per_block_max)
    nB = rng.randint(n_per_block_min, n_per_block_max)
    n_bridge = rng.randint(n_bridge_min, n_bridge_max)
        # ...
    def _build_layer_edges(p_intra):
        edges = []
        for u in range(nA):
            for v in range(u + 1, nA):
                if rng.random() < p_intra:
                    edges.append((u, v))
        for u in range(nA, bridge_start):
            for v in range(u + 1, bridge_start):
                if rng.random() < p_intra:
                    edges.append((u, v))
        # ...
        bridge_roles = []
        for b in range(bridge_start, N_per_layer):
            r = rng.random()
            if r < 0.4:
                bridge_roles.append('pure_bridge')
            elif r < 0.7:
                bridge_roles.append('shared_hub')
            else:
                bridge_roles.append('mixed')

        for bi, b in enumerate(range(bridge_start, N_per_layer)):
            role = bridge_roles[bi]
            n_conn_A = min(nA, max(3, rng.binomial(nA, p_inter)))
            targets_A = rng.choice(nA, size=n_conn_A, replace=False)
            for t in targets_A:
                edges.append((b, int(t)))
            n_conn_B = min(nB, max(3, rng.binomial(nB, p_inter)))
            targets_B = rng.choice(range(nA, bridge_start), size=n_conn_B, replace=False)
            for t in targets_B:
                edges.append((b, int(t)))
        # ...
            if role == 'shared_hub':
                n_intra_A = rng.binomial(nA, 0.25)
                if n_intra_A > 0:
                    for t in rng.choice(nA, size=min(n_intra_A, nA), replace=False):
                        edges.append((b, int(t)))
                n_intra_B = rng.binomial(nB, 0.25)
                if n_intra_B > 0:
                    for t in rng.choice(range(nA, bridge_start), size=min(n_intra_B, nB), replace=False):
                        edges.append((b, int(t)))
            elif role == 'mixed':

                n_intra_A = rng.binomial(nA, 0.10)
                if n_intra_A > 0:
                    for t in rng.choice(nA, size=min(n_intra_A, nA), replace=False):
                        edges.append((b, int(t)))
                n_intra_B = rng.binomial(nB, 0.10)
                if n_intra_B > 0:
                    for t in rng.choice(range(nA, bridge_start), size=min(n_intra_B, nB), replace=False):
                        edges.append((b, int(t)))
        return edges
        # ...
    p0 = rng.uniform(p_intra_min, p_intra_max)
    edges0 = _build_layer_edges(p0)
    p1 = rng.uniform(p_intra_min, p_intra_max)
    edges1 = _build_layer_edges(p1)
        # ...
    edges0_remapped = [(map0[u], map0[v]) for u, v in edges0]
    edges1_remapped = [(map1[u], map1[v]) for u, v in edges1]

    G0 = nx.Graph()
    G0.add_nodes_from(range(total_unique))
    G0.add_edges_from(edges0_remapped)
    G0.remove_nodes_from(list(nx.isolates(G0)))

    G1 = nx.Graph()
    G1.add_nodes_from(range(total_unique))
    G1.add_edges_from(edges1_remapped)
    G1.remove_nodes_from(list(nx.isolates(G1)))
        # ...
    (G0, G1), mask, ids = compact_layers(G0, G1)
    G0.graph["source_ids"] = ids
    G1.graph["source_ids"] = ids
    return G0, G1, mask, [len(G0), len(G1)], len(ids), int(mask.all(axis=1).sum())
```

## C2 Residual batch layout

Source `PrepareBatchGraph.py`, `PrepareBatchGraph.Setup_graph_input`, lines 211-224, 285-289. Sections 3.3.1 and 3.3.2.

For each input residual graph, the batch builder supplies sparse adjacency, graph membership and normalized Laplacian matrices. Membership has one row per graph and one column per active layer node. Here the two idx_map arrays already contain graph-local active row indices, with -1 for absent or removed vertices. node_cnt gives the layer offsets within the batch. Each output row denotes one active physical vertex. owners maps it to one input graph and actions maps the sampled training actions to the union rows. The auxiliary tensor is shaped [batch, 2, 4]. Its features are removal fraction, covered-edge fraction, residual two-hop wedge count divided by the square of original layer size, and a constant.

```python
            output_map = np.full(max_n, -1, dtype=np.int64)
            for node in range(max_n):
                rows = [node_cnt[layer] + idx_map[layer][node] if idx_map[layer][node] >= 0
                        else -1 for layer in range(2)]
                if max(rows) >= 0:
                    output_map[node] = len(self.union_rows)
                    self.union_rows.append(rows)
                    self.owners.append(i)
            self.output_maps.append(output_map)
            if actions is not None:
                selected = actions[idx]
                if selected < 0 or selected >= max_n or output_map[selected] < 0:
                    raise ValueError("Selected training action is absent or already removed")
                self.action_rows.append(output_map[selected])
        # ...
        self.subgsum_param[0]['layout'] = {
            'rows': torch.tensor(self.union_rows, dtype=torch.long).reshape(-1, 2),
            'owners': torch.tensor(self.owners, dtype=torch.long),
            'actions': torch.tensor(self.action_rows, dtype=torch.long),
        }
```

## C3 Heterogeneous encoder and virtual readout

Source `MultiDismantler_net_graphsage.py`, `MultiDismantler_net._spmm / _message / _encode / _scores`, lines 146-165, 172-177, 194-205, 214-219. Sections 3.3.1 and 3.3.2.

self.act is ReLU. The full configuration uses D=64 and three rounds, with a common input projection and common message weights. In the paper notation, w_n2l is W1 and the three message projections are W2-W4. Each _encode call yields physical embeddings, one virtual embedding per graph in that layer, and unnormalized residual degrees. The physical update reads the layer adjacency. The virtual update reads only the membership matrix and its own previous state. _scores joins the two streams by row layout. One shared cross-layer projection (w_cross, W5) and a separate LayerNorm for each layer update the shared rows from the opposite layer's neighbors. Private rows keep their existing embeddings.

```python
    @staticmethod
    def _spmm(matrix, features):
        if not matrix['value'].numel():
            return features.new_zeros(matrix['m'], features.size(1))
        return torch_sparse.spmm(matrix['index'], matrix['value'], matrix['m'], matrix['n'], features)

    def _message(self, neighbors, own):
        message = torch.cat((neighbors @ self.p_node_conv, own @ self.p_node_conv2), dim=1)
        return F.normalize(self.act(message @ self.p_node_conv3), dim=1)

    def _encode(self, adjacency, membership, extra):
        n, batch = adjacency['m'], membership['m']
        members, local_rows = membership['index']
        owner = torch.empty(n, dtype=torch.long, device=self.device)
        owner[local_rows] = members
        degree = torch.bincount(adjacency['index'][0], minlength=n).float()
        maximum = degree.new_ones(batch)
        maximum.scatter_reduce_(0, owner, degree, reduce='amax', include_self=True)
        norm_degree = (degree / maximum[owner]).unsqueeze(1)
        features = norm_degree.expand(-1, 2)
        # ...
        nodes = F.normalize(self.act(features @ self.w_n2l), dim=1)
        virtual = F.normalize(self.act(features.new_ones(batch, features.size(1)) @ self.w_n2l), dim=1)
        for _ in range(self.max_bp_iter):
            virtual = self._message(self._spmm(membership, nodes), virtual)
            nodes = self._message(self._spmm(adjacency, nodes), nodes)
        return nodes, virtual, degree
        # ...
    def _scores(self, node_input, subgsum_param, n2nsum_param, aux_input):
        layout = subgsum_param[0]['layout']
        rows = layout['rows'].to(self.device)
        owners = layout['owners'].to(self.device)
        present = rows >= 0
        shared = present.all(dim=1)
        members = [rows[present[:, k], k] for k in range(2)]
        values = [self._encode(n2nsum_param[k], subgsum_param[k],
                               None if node_input is None else node_input[k]) for k in range(2)]
        z = [item[0] for item in values]
        states = [item[1] for item in values]
        degree = [item[2] for item in values]
        # ...
        shared_rows = [rows[shared, k] for k in range(2)]
        if self.use_hetero_encoder and shared_rows[0].numel():
            neighbors = [self._spmm(n2nsum_param[k], z[k])[shared_rows[k]] for k in range(2)]
            norms = [self.layer_norm_0, self.layer_norm_1]
            z = [z[k].index_copy(0, shared_rows[k], norms[k](z[k][shared_rows[k]] +
                 neighbors[1-k] @ self.w_cross)) for k in range(2)]
```

## C4 Conditional cross-layer fusion

Source `MultiDismantler_net_graphsage.py`, `MultiDismantler_net._scores / _fuse_embeddings`, lines 191-192, 222-227, 237-240. Section 3.3.1.

pair has one [active physical nodes, D] tensor per layer. For the full model, fuse is the shared mask. _fuse_embeddings evaluates the adopted BitwiseMultiplyLogis operator once for each target layer, then L2-normalizes the results. The operator applies a shared affine transform and tanh, scores element-wise products against the target embedding with a linear sigmoid and softmax over the two layers, then adds the weighted other-layer embedding to the transformed target. See the [MultiDismantler paper](https://doi.org/10.1038/s42256-025-01070-2) for the source of the fusion operator.

Line 225 is specialized to the full configuration. Line 237 is reindented to show the BitwiseMultiplyLogis path.

```python
        return [F.normalize(self.layerNodeAttention_weight(pair, (), k), dim=1)
                for k in range(2)]
        # ...
        pair = [z[k].new_zeros(len(rows), self.embedding_size) for k in range(2)]
        for k in range(2):
            pair[k][present[:, k]] = z[k][members[k]]
        fuse = shared  # Full HETNAD configuration.
        if fuse.any():
            inputs = [side[fuse] for side in pair]
        # ...
            outputs = self._fuse_embeddings(inputs)
            for k in range(2):
                pair[k] = pair[k].clone()
                pair[k][fuse] = outputs[k]
```

## C5 Role-aware Q-value decoder

Source `MultiDismantler_net_graphsage.py`, `MultiDismantler_net.degree_symmetry / _scores`, lines 179-182, 242-258, 262-264, 267-270. Section 3.3.2.

states[k][group] picks the virtual embedding for the graph containing a physical node. The element-wise scaling in action_state implements the projected outer product algebraically. The decoder combines the hidden score with the four auxiliary inputs. The state projection, hidden transform and scalar projection correspond to W6-W8. The layer attention uses W9-W10, and the bias-free bridge_head is W11. Missing layers keep a logit of negative infinity and a zero prediction. The shared-node correction uses the post-fusion embeddings and the ratio of smaller to larger residual degree, yielding zero for a double isolate. The method returns an [active physical nodes, 1] score tensor and physical embeddings by layer. These embeddings also feed C8.

Line 262 is reindented to show the Hadamard branch. Line 269 retains the full configuration's tanh.

```python
    @staticmethod
    def degree_symmetry(raw):
        return raw.min(dim=1).values / raw.max(dim=1).values.clamp_min(1)
        # ...
        logits = aux_input.new_full((len(rows), 2), -torch.inf)
        predictions = aux_input.new_zeros(len(rows), 2)
        degrees = aux_input.new_zeros(len(rows), 2)
        for k in range(2):
            valid = present[:, k]
            group = owners[valid]
            state = states[k][group]
            embedding = pair[k][valid]
            action_state = embedding * (state @ self.cross_product)
            hidden = self.act(action_state @ self.h1_weight)
            predictions[valid, k] = (torch.cat((hidden, aux_input[group, k]), dim=1) @ self.last_w).flatten()
            logits[valid, k] = (self.act(state @ self.w_layer1) @ self.w_layer2).flatten()
            degrees[valid, k] = degree[k][members[k]]
            z[k] = z[k].index_copy(0, members[k], embedding)
        scores = (F.softmax(logits, dim=1) * predictions).sum(dim=1)
        if self.use_bridge_head and shared_rows[0].numel():
            left, right = (side[shared] for side in pair)
        # ...
            correction = ((left * right) @ self.bridge_head).flatten()
            raw = degrees[shared]
            beta = self.degree_symmetry(raw)
        # ...
            scores = scores.clone()
            scores[shared] += beta * correction
        output = torch.tanh(scores)  # Full HETNAD configuration.
        return output.unsqueeze(1), z
```

## C6 Action and residual-network reward

Source `mvc_env.py`, `MvcEnv._objective_step / getReward`, lines 79-91, 211. Sections 3.3.3 and 3.4.

The selected physical node is removed wherever present and the layer LCCs are updated before evaluating connectivity. connectivity averages each LCC size divided by its initial layer size. costs is fixed from the initial graph. Unit cost is 1/N. Degree cost averages the two per-layer shares of original total degree, using zero for absence. The return line below is the AUC reward branch of getReward. It consumes the most recently recorded post-action connectivity. The episode ends at the first threshold crossing. The policy uses epsilon-greedy actions during training and greedy scoring at inference.

```python
        self.covered_set.add(action)
        self.action_list.append(action)
        for layer, network in enumerate(self._layers):
            if action in network:
                self.numCoveredEdges[layer] += network.degree[action]
                network.remove_node(action)
                self._sizes[layer] = lcc_size(network)
        sigma = connectivity(self._sizes, self.graph.num_nodes_layer)
        delta = self.costs[action]
        self.MaxCCList.append(sigma)
        self.cost_history.append(self.cost_history[-1] + delta)
        self.score += sigma * delta
        reward = self.getReward(action)
        # ...
        return -self.MaxCCList[-1] * self.costs[a]
```

## C7a Truncated multi-step return

Source `nstep_replay_mem.py`, `NStepReplayMem.add_from_env`, lines 63-68, 70-79. Sections 3.3.3 and 3.4.

The input is a finished episode's state and reward history. Cumulative discounted returns are computed backward. A nonterminal transition subtracts the later discounted tail and uses the state n_step moves ahead. A terminal transition retains the remaining rewards and uses the final state. The replay item links the action and before/after residual state, accrued reward, and termination flag. The full model uses n_step=5 and gamma=1.

```python
        env.sum_rewards[num_steps - 1] = env.reward_seq[num_steps - 1]
        for i in range(num_steps - 1, -1, -1):
            if i < num_steps - 1:
                env.sum_rewards[i] = gamma * env.sum_rewards[i + 1] + env.reward_seq[i]

        for i in range(num_steps):
        # ...
            if i + n_step >= num_steps:
                cur_r = env.sum_rewards[i]
                s_prime = env.action_list.copy()
                remove_edges_primes = env.remove_edge.copy()
                term_t = True
            else:
                cur_r = env.sum_rewards[i] - (gamma ** n_step) * env.sum_rewards[i + n_step] if i + n_step < num_steps else env.sum_rewards[i]
                s_prime = env.state_seq[i + n_step].copy()
                remove_edges_primes = [env.state_seq_edges[i + n_step][0].copy(), env.state_seq_edges[i + n_step][1].copy()]
                term_t = False
```

## C7b Double DQN target

Source `MultiDismantler_torch.py`, `MultiDismantler.Fit`, lines 307-315. Sections 3.3.3 and 3.4.

sample is a uniform batch of replay transitions from C7a. The two residual-network calls use the same next state. They produce action scores aligned by physical ID. Targets begin at the recorded return, then add the bootstrap value only for nonterminal transitions. A separate target network receives periodic hard copies of the online parameters.

Line 313 is specialized to Double DQN.

```python
        targets = np.asarray(sample.list_rt, dtype=float)
        live = [i for i, terminal in enumerate(sample.list_term) if not terminal]
        if live:
            inputs = [[values[i] for i in live] for values in
                      (sample.g_list, sample.list_s_primes, sample.list_s_primes_edges)]
            target_q = self.PredictWithSnapshot(*inputs)
            online_q = self.PredictWithCurrentQNet(*inputs)  # Double DQN.
            for i, selected, evaluated in zip(live, online_q, target_q):
                targets[i] += GAMMA ** N_STEP * evaluated[self.argMax(selected)]
```

## C8 Regression and Laplacian loss

Source `MultiDismantler_torch.py`, `MultiDismantler.calc_loss`, lines 337-338, 341-355. Section 3.3.3.

q_pred is the score gathered at each sample's physical action row. self.loss is Huber loss with delta=1. The input Laplacian is symmetric and normalized on the residual layer. The sparse product and owner reduction compute a trace per graph. Each undirected edge appears twice in adjacency. The trace is normalized by the undirected edge count before averaging within the batch. The excerpt follows the full configuration with Laplacian regularization enabled.

```python
    def calc_loss(self, q_pred, embeddings):
        loss = self.loss(self.inputs['target'], q_pred)
        # ...
        for layer in range(2):
            lap = self.inputs['laplacian_param'][layer]
            sub = self.inputs['subgsum_param'][layer]
            adjacent = self.inputs['n2nsum_param'][layer]
            if not adjacent['value'].numel():
                continue
            z = embeddings[layer]
            lz = self.MultiDismantler_net._spmm(lap, z)
            owner = torch.empty(sub['n'], dtype=torch.long, device=self.device)
            owner[sub['index'][1]] = sub['index'][0]
            trace = z.new_zeros(sub['m']).index_add_(0, owner, (z * lz).sum(dim=1))
            edges = torch.bincount(owner[adjacent['index'][0]], minlength=sub['m']) / 2
            loss = loss + self.laplacian_weight * (2 * trace / edges.clamp_min(1)).mean()
        return loss
```
