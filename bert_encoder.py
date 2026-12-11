import os
import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel


# =========================
# 参数区
# =========================
item_text_file = "data/item_description_final.csv"          # 需要包含 item_id 和 title 两列
item_map_file = "pre_data/item_id_map.pkl"  # 必须和 LightGCN 使用的是同一个 item_id_map
# output_dir = "embeddings/bert"
# output_dir = "embeddings/roberta"
output_dir = "embeddings/mpnet"

text_column = "semantic"                       # 当前先用 title


# model_name = "bert-base-uncased"
model_name = "sentence-transformers/all-mpnet-base-v2"
# model_name = "roberta-base"            # 尝试一下这个模型


max_length = 512
batch_size = 8
normalize = True
fill_strategy = "zeros"               # mean / zeros

output_emb_name = "mpnet_description_768.pt"
audit_name = "mpnet_description_audit.json"

# model_name = "sentence-transformers/all-mpnet-base-v2"
# model_name = "roberta-base"

#==============title
# max_length = 64
# batch_size = 64
# normalize = True
# fill_strategy = "zeros"
#==============



#============= category
# max_length = 32
# batch_size = 64
# normalize = True
# fill_strategy = "zeros"
#===============


#===========description
# max_length = 512
# batch_size = 8   # 显存够可改成16
# normalize = True
# fill_strategy = "zeros"
#================

# =========================
# 工具函数
# =========================
def mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def load_item_map(path):
    with open(path, "rb") as f:
        item_map = pickle.load(f)

    # 统一保证 value 是 int
    item_map = {str(k).strip(): int(v) for k, v in item_map.items()}
    return item_map


def extract_bert_embeddings(texts, model_name, batch_size, max_length, normalize=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前设备: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    all_vecs = []

    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), batch_size), desc="Extracting BERT embeddings"):
            batch_texts = texts[start:start + batch_size]

            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )

            encoded = {k: v.to(device) for k, v in encoded.items()}
            outputs = model(**encoded)

            emb = mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])

            if normalize:
                emb = F.normalize(emb, p=2, dim=1)

            all_vecs.append(emb.cpu())

    all_vecs = torch.cat(all_vecs, dim=0).numpy().astype(np.float32)
    return all_vecs


# =========================
# 主程序
# =========================
if __name__ == "__main__":

    os.makedirs(output_dir, exist_ok=True)

    output_emb_path = os.path.join(output_dir, output_emb_name)
    audit_path = os.path.join(output_dir, audit_name)

    # 1. 读取 item_id_map
    item_id_map = load_item_map(item_map_file)
    num_items = len(item_id_map)

    print(f"映射物品数 num_items = {num_items}")

    # 2. 读取物品文本
    df = pd.read_csv(
        item_text_file,
        dtype={"item": str},
        keep_default_na=False
    )

    df = df.rename(columns={"item": "item_id"})

    if "item_id" not in df.columns:
        raise ValueError("item_text_file 必须包含 item_id 列")

    if text_column not in df.columns:
        raise ValueError(f"item_text_file 必须包含 {text_column} 列")

    df["item_id"] = df["item_id"].astype(str).str.strip()
    df[text_column] = df[text_column].astype(str).str.strip()

    df = df[(df["item_id"] != "") & (df[text_column] != "")].copy()

    # 同一个 item_id 如果重复，保留文本更长的一条
    df["__text_len__"] = df[text_column].str.len()
    df = (
        df.sort_values(["item_id", "__text_len__"], ascending=[True, False])
          .drop_duplicates("item_id")
          .drop(columns=["__text_len__"])
          .reset_index(drop=True)
    )

    print(f"有效文本物品数 = {len(df)}")

    # 3. 提取 BERT 语义向量
    texts = df[text_column].tolist()
    raw_emb = extract_bert_embeddings(
        texts=texts,
        model_name=model_name,
        batch_size=batch_size,
        max_length=max_length,
        normalize=normalize
    )

    bert_dim = raw_emb.shape[1]
    print(f"BERT 原始向量形状 = {raw_emb.shape}")

    # 4. 按 LightGCN 的 item_id_map 对齐
    id_to_row = {str(iid).strip(): row for row, iid in enumerate(df["item_id"].tolist())}

    aligned_emb = np.zeros((num_items, bert_dim), dtype=np.float32)

    missing_items = []
    covered_items = []
    covered_raw_rows = []

    for raw_item_id, mapped_idx in item_id_map.items():
        row = id_to_row.get(raw_item_id)

        if row is None:
            missing_items.append(raw_item_id)
        else:
            aligned_emb[mapped_idx] = raw_emb[row]
            covered_items.append(raw_item_id)
            covered_raw_rows.append(row)

    # 5. 填充缺失物品
    if missing_items:
        if fill_strategy == "mean":
            if len(covered_raw_rows) > 0:
                fill_vec = raw_emb[covered_raw_rows].mean(axis=0).astype(np.float32)

                if normalize:
                    fill_vec = fill_vec / (np.linalg.norm(fill_vec) + 1e-12)

            else:
                fill_vec = np.zeros((bert_dim,), dtype=np.float32)

            for raw_item_id in missing_items:
                mapped_idx = item_id_map[raw_item_id]
                aligned_emb[mapped_idx] = fill_vec

        elif fill_strategy == "zeros":
            pass

        else:
            raise ValueError("fill_strategy 只能是 mean 或 zeros")

    # 6. 保存 768 维 BERT 向量
    aligned_tensor = torch.from_numpy(aligned_emb)
    torch.save(aligned_tensor, output_emb_path)

    # 7. 保存审计信息
    audit = {
        "item_text_file": item_text_file,
        "item_map_file": item_map_file,
        "output_emb_path": output_emb_path,
        "model_name": model_name,
        "text_column": text_column,
        "pooling": "mean",
        "normalize": normalize,
        "fill_strategy": fill_strategy,
        "num_items_in_map": int(num_items),
        "num_items_with_valid_text": int(len(df)),
        "covered_items": int(len(covered_items)),
        "missing_items": int(len(missing_items)),
        "coverage_rate": round(len(covered_items) / num_items if num_items > 0 else 0.0, 6),
        "embedding_shape": list(aligned_emb.shape),
        "missing_sample": missing_items[:50]
    }

    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print(f"已保存 BERT 向量: {output_emb_path}")
    print(f"向量形状: {aligned_emb.shape}")
    print(f"审计文件: {audit_path}")
    print(f"覆盖率: {audit['coverage_rate']:.2%}, 缺失物品数: {audit['missing_items']}")
