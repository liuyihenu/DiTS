def build_time_weighted_adj_matrix(
    data,
    num_users,
    num_items,
    num_bins=20,
    strategy="exp",
    user_col="user_idx",
    item_col="item_idx",
    time_col="timestamp",
):
    """
    Time-Weighted LightGCN Adj Matrix

    只需要关注两个实验参数：
        num_bins: 时间分桶数
        strategy: binning / linear / log / exp

    其他参数内部固定：
        equal_width 分桶
        epsilon = 0.05
        beta = 1.15
        duplicate = max
        normalize = True
    """

    epsilon = 0.05
    beta = 1.15

    if isinstance(data, str):
        df = pd.read_csv(data)
    else:
        df = data.copy()

    if user_col not in df.columns and "user" in df.columns:
        user_col = "user"
    if item_col not in df.columns and "item" in df.columns:
        item_col = "item"

    required_cols = [user_col, item_col, time_col]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"缺少字段: {c}")

    df = df[required_cols].dropna()

    if len(df) == 0:
        raise ValueError("时间加权图构建失败：数据为空")

    users = df[user_col].to_numpy(dtype=np.int64)
    items = df[item_col].to_numpy(dtype=np.int64)
    timestamps = df[time_col].to_numpy(dtype=np.float64)

    if users.min() < 0 or users.max() >= num_users:
        raise ValueError("user_id 超出范围")

    if items.min() < 0 or items.max() >= num_items:
        raise ValueError("item_id 超出范围")

    K = int(num_bins)
    if K <= 0:
        raise ValueError("num_bins 必须大于 0")

    # ========= 1. 等宽时间分桶，严格按图里的思路 =========
    t_min = timestamps.min()
    t_max = timestamps.max()

    if t_max == t_min or K == 1:
        k = np.ones_like(timestamps, dtype=np.float32) * K
    else:
        k = np.floor(
            (timestamps - t_min) / (t_max - t_min) * K
        ).astype(np.int64) + 1
        k = np.clip(k, 1, K).astype(np.float32)

    strategy = strategy.lower()

    # ========= 2. 四种时间权重 =========
    if strategy in ["binning", "bin"]:
        weights = k / K

    elif strategy == "linear":
        weights = epsilon + (1.0 - epsilon) * (k / K)

    elif strategy in ["log", "logarithmic"]:
        weights = epsilon + (1.0 - epsilon) * (
            np.log1p(k) / np.log1p(K)
        )

    elif strategy in ["exp", "exponential"]:
        if K == 1:
            weights = np.ones_like(k, dtype=np.float32)
        else:
            raw = (np.power(beta, k - 1.0) - 1.0) / (
                np.power(beta, K - 1.0) - 1.0 + 1e-12
            )
            weights = epsilon + (1.0 - epsilon) * raw

    else:
        raise ValueError("strategy 可选: binning / linear / log / exp")

    weights = weights.astype(np.float32)

    # ========= 3. 同一 user-item 多次交互：保留最大时间权重 =========
    edge_df = pd.DataFrame({
        "user": users,
        "item": items,
        "weight": weights
    })

    edge_df = edge_df.groupby(
        ["user", "item"],
        as_index=False
    )["weight"].max()

    users = edge_df["user"].to_numpy(dtype=np.int64)
    items = edge_df["item"].to_numpy(dtype=np.int64)
    weights = edge_df["weight"].to_numpy(dtype=np.float32)

    # ========= 4. 构建二部图 =========
    R = sp.coo_matrix(
        (weights, (users, items)),
        shape=(num_users, num_items),
        dtype=np.float32
    )

    zero_user = sp.coo_matrix((num_users, num_users), dtype=np.float32)
    zero_item = sp.coo_matrix((num_items, num_items), dtype=np.float32)

    A = sp.bmat(
        [
            [zero_user, R],
            [R.T, zero_item]
        ],
        format="coo",
        dtype=np.float32
    )

    # ========= 5. LightGCN 标准归一化 =========
    deg = np.asarray(A.sum(axis=1)).flatten()
    deg_inv_sqrt = np.zeros_like(deg, dtype=np.float32)

    mask = deg > 0
    deg_inv_sqrt[mask] = np.power(deg[mask], -0.5)

    D_inv_sqrt = sp.diags(deg_inv_sqrt)
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt
    A_norm = A_norm.tocoo().astype(np.float32)

    return scipy_sparse_to_torch_sparse(A_norm)
