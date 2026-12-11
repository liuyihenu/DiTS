def evaluate_recall_ndcg(
    user_emb: torch.Tensor,
    item_emb: torch.Tensor,
    user_pos_train: dict,
    user_pos_test: dict,
    num_items: int,
    k_list: list = [10, 20],
    batch_size: int = 1024,
    device: torch.device = None,
    exclude_train: bool = True
):
    """
    全量评估 Recall@K 和 NDCG@K（不含 MAP）
    """
    if device is None:
        device = user_emb.device

    user_emb = user_emb.to(device)
    item_emb = item_emb.to(device)

    test_users = list(user_pos_test.keys())
    n_users = len(test_users)

    # 初始化累计值
    recall_dict = {k: 0.0 for k in k_list}
    ndcg_dict = {k: 0.0 for k in k_list}

    # 训练集排除 set
    train_exclude = {u: set(user_pos_train.get(u, [])) for u in test_users} if exclude_train else {}

    # 分批次评估
    for start in tqdm(range(0, n_users, batch_size), desc="Evaluating"):
        end = min(start + batch_size, n_users)
        batch_users = test_users[start:end]
        batch_ids = torch.tensor(batch_users, dtype=torch.long, device=device)

        batch_user_emb = user_emb[batch_ids]          # [batch_size, dim]
        scores = torch.mm(batch_user_emb, item_emb.T) # [batch_size, num_items]

        for idx, u in enumerate(batch_users):
            pos_item = user_pos_test[u][0]  # 正样本

            # 排除训练物品
            if exclude_train:
                excl = train_exclude.get(u, set())
                mask = torch.ones(num_items, dtype=torch.bool, device=device)
                for it in excl:
                    if it < num_items:
                        mask[it] = False
                masked_scores = scores[idx].clone()
                masked_scores[~mask] = -float('inf')
            else:
                masked_scores = scores[idx]

            max_k = max(k_list)
            valid_count = torch.isfinite(masked_scores).sum().item()
            k_actual = min(max_k, valid_count)
            if k_actual == 0:
                continue

            top_scores, top_indices = torch.topk(masked_scores, k=k_actual)
            top_items = top_indices.cpu().tolist()

            for k in k_list:
                if k > len(top_items):
                    continue
                top_k = top_items[:k]
                hit = 1.0 if pos_item in top_k else 0.0
                recall_dict[k] += hit

                if hit:
                    rank = top_k.index(pos_item)  # 0‑based
                    dcg = 1.0 / np.log2(rank + 2)
                else:
                    dcg = 0.0
                ndcg_dict[k] += dcg   # IDCG = 1

    # 平均
    results = {}
    for k in k_list:
        results[f'Recall@{k}'] = recall_dict[k] / n_users
        results[f'NDCG@{k}'] = ndcg_dict[k] / n_users
    return results
