# preprocessing.py
from collections import Counter
import numpy as np
import scanpy as sc
from scipy import sparse
from sklearn.preprocessing import LabelEncoder, MaxAbsScaler
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


def batch_scale(adata, use_rep="X", batch_key="source"):
    """
    Chuẩn hóa theo từng batch bằng MaxAbsScaler đưa dữ liệu về đoạn [0, 1] (với dữ liệu không âm).
    Hỗ trợ an toàn cả ma trận đặc (dense) lẫn ma trận thưa (scipy.sparse) khi có nhiều batch.
    """
    if batch_key not in adata.obs.columns:
        adata.obs[batch_key] = "default_batch"

    batches = adata.obs[batch_key].unique()
    mat = adata.X if use_rep == "X" else adata.obsm[use_rep]
    is_sparse = sparse.issparse(mat)

    if is_sparse:
        mat = mat.tocsr().astype(np.float32)
    else:
        mat = np.asarray(mat, dtype=np.float32)

    # Trường hợp chỉ có 1 batch: scale trực tiếp
    if len(batches) == 1:
        scaled = MaxAbsScaler(copy=False).fit_transform(mat)
    else:
        # Trường hợp nhiều batch: scale từng nhóm rồi ghép lại đúng thứ tự gốc
        scaled_blocks = []
        original_indices = []
        for b in batches:
            idx = np.where(adata.obs[batch_key].values == b)[0]
            sub_mat = mat[idx]
            scaler = MaxAbsScaler(copy=False)
            scaled_blocks.append(scaler.fit_transform(sub_mat))
            original_indices.append(idx)

        all_idx = np.concatenate(original_indices)
        inv_order = np.argsort(all_idx)
        if is_sparse:
            scaled = sparse.vstack(scaled_blocks, format="csr")[inv_order]
        else:
            scaled = np.vstack(scaled_blocks)[inv_order]

    if use_rep == "X":
        adata.X = scaled
    else:
        adata.obsm[use_rep] = scaled


def cell_type_encoder(adata_rna, adata_spa, cell_type_key="cell_type"):
    """
    Mã hóa nhãn loại tế bào sang số nguyên.
    - Nhãn có trong scRNA-seq được đánh số liên tiếp từ 0 đến (num_rna_classes - 1).
    - Nhãn chỉ xuất hiện ở scST (nếu có) được đánh số tiếp theo từ num_rna_classes trở đi.
    """
    rna_celltype = adata_rna.obs[cell_type_key].values.astype(str)
    st_celltype = adata_spa.obs[cell_type_key].values.astype(str)

    label_encoder_rna = LabelEncoder()
    rna_labels = label_encoder_rna.fit_transform(rna_celltype)
    rna_label_mapping = {label: i for i, label in enumerate(label_encoder_rna.classes_)}

    st_labels = []
    new_label = len(rna_label_mapping)
    st_only_mapping = {}
    for label in st_celltype:
        if label in rna_label_mapping:
            st_labels.append(rna_label_mapping[label])
        else:
            if label not in st_only_mapping:
                st_only_mapping[label] = new_label
                new_label += 1
            st_labels.append(st_only_mapping[label])

    full_label_mapping = {**rna_label_mapping, **st_only_mapping}
    full_label_to_name = {v: k for k, v in full_label_mapping.items()}

    st_labels = np.array(st_labels, dtype=np.int64)
    rna_labels = np.array(rna_labels, dtype=np.int64)
    cell_types = np.unique(np.concatenate((rna_labels, st_labels)))

    adata_rna.obs["labels"] = rna_labels
    adata_spa.obs["labels"] = st_labels

    common_labels = np.intersect1d(rna_labels, st_labels)
    print(f"Unique RNA Labels ({len(rna_label_mapping)} classes): {np.unique(rna_labels)}")
    print(f"Unique Spatial Labels ({len(np.unique(st_labels))} classes): {np.unique(st_labels)}")
    print(f"Common Labels ({len(common_labels)} classes): {common_labels}")
    print(f"Total unique classes across both modalities: {len(cell_types)}")

    return rna_labels, st_labels, cell_types, full_label_to_name


def anndata_preprocess(adata_spa, adata_rna, target_sum=1e4):
    """
    Tiền xử lý dữ liệu scST và scRNA-seq:
    1. Đồng bộ tập gen chung theo đúng thứ tự cột.
    2. Chuẩn hóa tổng biểu hiện (CPM/target_sum), biến đổi log1p và scale từng batch về [0, 1].
    """
    adata_spa = adata_spa.copy()
    adata_rna = adata_rna.copy()

    # Đảm bảo cột 'source' tồn tại để batch_scale hoạt động ổn định
    if "source" not in adata_spa.obs.columns:
        adata_spa.obs["source"] = "spatial"
    if "source" not in adata_rna.obs.columns:
        adata_rna.obs["source"] = "rna"

    # Đồng bộ tập gen giao nhau giữa hai miền (khắc phục lỗi bỏ quên adata_combined ở code gốc)
    shared_genes = adata_spa.var_names.intersection(adata_rna.var_names)
    if len(shared_genes) == 0:
        raise ValueError("Không tìm thấy gen chung nào giữa adata_spa và adata_rna!")

    adata_spa = adata_spa[:, shared_genes].copy()
    adata_rna = adata_rna[:, shared_genes].copy()

    # Chuẩn hóa độc lập trên từng nền tảng để giảm sai lệch kỹ thuật giữa scRNA-seq và scST
    for adata in (adata_spa, adata_rna):
        if sparse.issparse(adata.X):
            adata.X = adata.X.tocsr().astype(np.float32)
        else:
            adata.X = np.asarray(adata.X, dtype=np.float32)

        sc.pp.normalize_total(adata, target_sum=target_sum)
        sc.pp.log1p(adata)
        batch_scale(adata, use_rep="X", batch_key="source")

    print(f"Preprocessed -> Shared genes: {len(shared_genes)} | "
          f"RNA cells: {adata_rna.n_obs} | Spatial cells: {adata_spa.n_obs}")

    return adata_spa, adata_rna


class SingleCellDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data.tocsr() if sparse.issparse(data) else np.asarray(data, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.is_sparse = sparse.issparse(self.data)
        self.shape = self.data.shape

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        if self.is_sparse:
            x = self.data[idx].toarray().ravel().astype(np.float32)
        else:
            x = self.data[idx].ravel().astype(np.float32)

        label = int(self.labels[idx])
        return torch.from_numpy(x), torch.tensor(label, dtype=torch.long), idx


def generate_dataloaders(adata_spa, adata_rna, batch_size=256, num_workers=4):
    """
    Tạo DataLoader cho huấn luyện và suy luận.
    Sử dụng WeightedRandomSampler cho tập scRNA-seq để chống mất cân bằng lớp và bảo vệ tế bào hiếm.
    """
    rna_labels = np.asarray(adata_rna.obs["labels"], dtype=np.int64)
    spa_labels = np.asarray(adata_spa.obs["labels"], dtype=np.int64)

    rna_dataset = SingleCellDataset(adata_rna.X, rna_labels)
    st_dataset = SingleCellDataset(adata_spa.X, spa_labels)

    # Tránh lỗi 0 batch khi drop_last=True trên các tập dữ liệu nhỏ (ví dụ STARmap)
    train_batch_size = min(batch_size, len(rna_dataset), len(st_dataset))

    freq = Counter(rna_labels)
    class_weight = {cls: 1.0 / count for cls, count in freq.items()}
    source_weights = torch.DoubleTensor([class_weight[cls] for cls in rna_labels])
    sampler = WeightedRandomSampler(
        weights=source_weights,
        num_samples=len(rna_dataset),
        replacement=True,
    )

    rna_train_loader = DataLoader(
        dataset=rna_dataset,
        batch_size=train_batch_size,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True,
    )
    st_train_loader = DataLoader(
        dataset=st_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True,
    )
    # Test loaders đặt shuffle=False để kết quả suy luận ổn định
    rna_test_loader = DataLoader(
        dataset=rna_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=True,
    )
    st_test_loader = DataLoader(
        dataset=st_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=True,
    )

    return rna_train_loader, st_train_loader, rna_test_loader, st_test_loader
