# model.py
import math
from itertools import cycle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


def unbalanced_sinkhorn_log(cost_matrix, eps=0.05, rho1=0.5, rho2=0.5, n_iters=20):
    """
    Giải bài toán Unbalanced Optimal Transport (UOT) có điều chuẩn Entropy trong miền logarit
    để đảm bảo ổn định số học trên GPU.

    Bài toán tối ưu:
        min_{Pi >= 0} <Pi, M> + eps * KL(Pi || a \otimes b)
                      + rho1 * KL(Pi 1 || a) + rho2 * KL(Pi^T 1 || b)

    :param cost_matrix: Ma trận chi phí cặp (B_s, B_t), không âm (ví dụ 1 - cosine_sim).
    :param eps: Tham số điều chuẩn Entropy (nhỏ hơn -> ghép cặp sắc nét hơn).
    :param rho1: Phạt lệch khối lượng phía nguồn (scRNA-seq).
    :param rho2: Phạt lệch khối lượng phía đích (scST). Giá trị càng nhỏ càng dễ loại bỏ
                 các tế bào không có đối ứng (chống negative transfer).
    :param n_iters: Số vòng lặp Sinkhorn.
    :return: Ma trận kế hoạch vận chuyển tối ưu Pi (B_s, B_t), đã tách gradient.
    """
    with torch.no_grad():
        B_s, B_t = cost_matrix.shape
        device = cost_matrix.device
        dtype = cost_matrix.dtype

        log_a = torch.full((B_s,), -math.log(B_s), device=device, dtype=dtype)
        log_b = torch.full((B_t,), -math.log(B_t), device=device, dtype=dtype)

        f = torch.zeros(B_s, device=device, dtype=dtype)
        g = torch.zeros(B_t, device=device, dtype=dtype)

        fi1 = rho1 / (rho1 + eps)
        fi2 = rho2 / (rho2 + eps)

        for _ in range(n_iters):
            # Cập nhật biến đối ngẫu f (hàng - scRNA-seq)
            f = -fi1 * eps * torch.logsumexp(
                log_b.unsqueeze(0) + (g.unsqueeze(0) - cost_matrix) / eps, dim=1
            )
            # Cập nhật biến đối ngẫu g (cột - scST)
            g = -fi2 * eps * torch.logsumexp(
                log_a.unsqueeze(1) + (f.unsqueeze(1) - cost_matrix) / eps, dim=0
            )

        log_pi = (
            log_a.unsqueeze(1)
            + log_b.unsqueeze(0)
            + (f.unsqueeze(1) + g.unsqueeze(0) - cost_matrix) / eps
        )
        pi = torch.exp(log_pi)

    return pi


class FeatureGatedBlock(nn.Module):
    """
    Khối Feature Gating (thay thế mô-đun IFE attention bị lỗi seq_len=1 của CTMAP).
    Tự động khuếch đại đặc trưng của các gen chỉ thị và triệt tiêu nhiễu trên từng tế bào.
    """
    def __init__(self, dim, reduction=4, dropout=0.1):
        super().__init__()
        bottleneck = max(dim // reduction, 32)
        self.gate = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck, dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gated = x * self.gate(x)
        return self.norm(x + self.dropout(gated))


class SharedEncoder(nn.Module):
    """
    Encoder dùng chung cho cả scRNA-seq và scST.
    Trả về đồng thời:
      - h: Vector ẩn giữ nguyên biên độ biểu hiện gen (dùng cho Decoders).
      - z: Vector chiếu chuẩn hóa L2 trên mặt cầu đơn vị (dùng cho Prototypes & UOT).
    """
    def __init__(self, input_dim, latent_dim=128, proj_dim=64, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gated_block = FeatureGatedBlock(hidden_dim, reduction=4, dropout=dropout)
        self.latent_layer = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.proj_head = nn.Linear(latent_dim, proj_dim)

    def forward(self, x):
        h1 = self.input_layer(x)
        h1 = self.gated_block(h1)
        h = self.latent_layer(h1)
        z = F.normalize(self.proj_head(h), p=2, dim=-1)
        return h, z


class ModalityDecoder(nn.Module):
    """
    Decoder riêng cho từng nền tảng (scRNA-seq hoặc scST) giúp bảo toàn đặc trưng kỹ thuật
    của mỗi miền trong khi không gian ẩn được căn chỉnh.
    """
    def __init__(self, latent_dim, output_dim, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid(),  # Khớp với miền giá trị [0, 1] sau MaxAbsScaler
        )

    def forward(self, h):
        return self.net(h)


class MultiPrototypeHead(nn.Module):
    """
    Đầu phân loại dựa trên các Prototype học được trên mặt cầu đơn vị (Cosine Similarity).
    Hỗ trợ nhiều prototype trên mỗi lớp (num_prototypes >= 1) để mô hình hóa phân nhóm con.
    """
    def __init__(self, proj_dim, num_classes, num_prototypes=1, tau=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.num_prototypes = num_prototypes
        self.tau = tau

        init_proto = F.normalize(torch.randn(num_classes, num_prototypes, proj_dim), p=2, dim=-1)
        self.prototypes = nn.Parameter(init_proto)

    def forward(self, z):
        # z: (B, D), p_norm: (C, K, D)
        p_norm = F.normalize(self.prototypes, p=2, dim=-1)
        sim = torch.einsum("bd,ckd->bck", z, p_norm)  # (B, C, K)
        # Lấy độ tương đồng lớn nhất trong K prototype của mỗi lớp
        max_sim, _ = sim.max(dim=-1)  # (B, C)
        logits = max_sim / self.tau
        return logits

    def diversity_loss(self):
        """
        Khuyến khích các prototype trong cùng một lớp tách nhau ra khi num_prototypes > 1.
        """
        if self.num_prototypes <= 1:
            return torch.tensor(0.0, device=self.prototypes.device)

        p_norm = F.normalize(self.prototypes, p=2, dim=-1)  # (C, K, D)
        gram = torch.bmm(p_norm, p_norm.transpose(1, 2))    # (C, K, K)
        eye = torch.eye(self.num_prototypes, device=gram.device).unsqueeze(0)
        off_diag = gram * (1.0 - eye)
        # Phạt độ tương đồng dương quá cao giữa các prototype cùng lớp
        return F.relu(off_diag).mean()


class UOTProtoMap:
    """
    Mô hình UOT-ProtoMap tích hợp scRNA-seq và scST cho bài toán gán nhãn tế bào.
    Thay thế Domain-Adversarial (DANN/GRL) bằng Mini-batch Unbalanced Optimal Transport (UOT)
    và thay thế Euclidean Centroid bằng Learnable Multi-Prototype Contrastive Learning.
    """
    def __init__(
        self,
        input_dim,
        class_num,
        device="cuda",
        latent_dim=128,
        proj_dim=64,
        hidden_dim=512,
        num_prototypes=1,
        tau=0.1,
        dropout=0.1,
    ):
        self.input_dim = input_dim
        self.class_num = class_num
        self.device = torch.device(device)

        self.encoder = SharedEncoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(self.device)
        self.rna_decoder = ModalityDecoder(
            latent_dim=latent_dim,
            output_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(self.device)
        self.st_decoder = ModalityDecoder(
            latent_dim=latent_dim,
            output_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(self.device)
        self.proto_head = MultiPrototypeHead(
            proj_dim=proj_dim,
            num_classes=class_num,
            num_prototypes=num_prototypes,
            tau=tau,
        ).to(self.device)

        # Lưu mặt nạ các lớp thực sự tồn tại trong tập tham chiếu scRNA-seq
        self.seen_classes = torch.zeros(class_num, dtype=torch.bool, device=self.device)

    def _set_mode(self, train=True):
        self.encoder.train(train)
        self.rna_decoder.train(train)
        self.st_decoder.train(train)
        self.proto_head.train(train)

    def parameters(self):
        return (
            list(self.encoder.parameters())
            + list(self.rna_decoder.parameters())
            + list(self.st_decoder.parameters())
            + list(self.proto_head.parameters())
        )

    def train(
        self,
        rna_dim,
        spa_dim,
        rna_train_loader,
        st_train_loader,
        spatial_coor,
        rna_test_loader,
        st_test_loader,
        lr=1e-3,
        weight_decay=1e-4,
        maxiter=4000,
        miditer1=2000,
        log_interval=200,
        # Trọng số hàm loss Stage 1 (Warm-up)
        stage1_recon_weight=3.0,
        stage1_proto_weight=1.0,
        # Trọng số hàm loss Stage 2 (UOT Alignment)
        stage2_recon_weight=3.0,
        stage2_proto_weight=1.0,
        stage2_uot_weight=1.0,
        stage2_tgt_weight=0.5,
        div_weight=0.1,
        # Siêu tham số Unbalanced Optimal Transport
        uot_eps=0.05,
        uot_rho1=0.5,
        uot_rho2=0.5,
        uot_iters=20,
    ):
        """
        Huấn luyện 2 giai đoạn:
        - Stage 1 (iter <= miditer1): Pretraining tái tạo gen + phân tách prototype scRNA-seq.
        - Stage 2 (iter >  miditer1): Bật Unbalanced OT + ghép nhãn mềm có trọng số tin cậy cho scST.
        """
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=maxiter, eta_min=lr * 0.05
        )
        recon_crit = nn.MSELoss()
        ce_crit = nn.CrossEntropyLoss()

        self._set_mode(train=True)
        self.seen_classes.zero_()

        print("=== Stage 1: Warm-up (Reconstruction + Prototypical Contrastive Learning) ===")
        pbar = tqdm(total=maxiter, desc="UOT-ProtoMap", ncols=115)
        iteration = 0

        while iteration < maxiter:
            if rna_dim > spa_dim:
                iters = zip(rna_train_loader, cycle(st_train_loader))
            else:
                iters = zip(cycle(rna_train_loader), st_train_loader)

            for (rna_data, rna_label, _), (st_data, _, _) in iters:
                rna_data = rna_data.to(self.device, non_blocking=True)
                rna_label = rna_label.to(self.device, non_blocking=True)
                st_data = st_data.to(self.device, non_blocking=True)

                # Ghi nhận các lớp hợp lệ của tập tham chiếu
                self.seen_classes[rna_label] = True

                # Forward qua Shared Encoder
                h_rna, z_rna = self.encoder(rna_data)
                h_st, z_st = self.encoder(st_data)

                # Tái tạo biểu hiện gen theo từng nền tảng
                recon_rna = self.rna_decoder(h_rna)
                recon_st = self.st_decoder(h_st)
                recon_loss = recon_crit(recon_rna, rna_data) + recon_crit(recon_st, st_data)

                # Prototypical Contrastive Loss trên scRNA-seq
                rna_logits = self.proto_head(z_rna)
                proto_loss = ce_crit(rna_logits, rna_label)
                div_loss = self.proto_head.diversity_loss()

                uot_loss = torch.tensor(0.0, device=self.device)
                tgt_loss = torch.tensor(0.0, device=self.device)

                if iteration < miditer1:
                    total_loss = (
                        stage1_recon_weight * recon_loss
                        + stage1_proto_weight * proto_loss
                        + div_weight * div_loss
                    )
                else:
                    # 1. Tính ma trận chi phí Cosine M ∈ [0, 2] giữa scRNA-seq và scST
                    cost_matrix = 1.0 - torch.matmul(z_rna, z_st.T)

                    # 2. Giải kế hoạch vận chuyển cục bộ UOT (không truyền gradient qua Sinkhorn)
                    pi = unbalanced_sinkhorn_log(
                        cost_matrix=cost_matrix,
                        eps=uot_eps,
                        rho1=uot_rho1,
                        rho2=uot_rho2,
                        n_iters=uot_iters,
                    )

                    # 3. UOT Alignment Loss: kéo các cặp ghép đáng tin cậy lại gần nhau
                    mass_total = pi.sum().clamp(min=1e-8)
                    uot_loss = (pi * cost_matrix).sum() / mass_total

                    # 4. Target Soft Pseudo-label Loss có trọng số theo khối lượng vận chuyển w_j
                    # Các tế bào scST không có đối ứng sẽ có w_j ≈ 0 -> không gây negative transfer
                    st_mass = pi.sum(dim=0)  # (B_t,)
                    rna_onehot = F.one_hot(rna_label, num_classes=self.class_num).float()  # (B_s, C)
                    soft_targets = torch.matmul(pi.T, rna_onehot) / st_mass.unsqueeze(1).clamp(min=1e-8)

                    st_logits = self.proto_head(z_st)
                    per_cell_ce = -(soft_targets * F.log_softmax(st_logits, dim=-1)).sum(dim=-1)
                    tgt_loss = (st_mass * per_cell_ce).sum()

                    total_loss = (
                        stage2_recon_weight * recon_loss
                        + stage2_proto_weight * proto_loss
                        + stage2_uot_weight * uot_loss
                        + stage2_tgt_weight * tgt_loss
                        + div_weight * div_loss
                    )

                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
                optimizer.step()
                scheduler.step()

                iteration += 1
                pbar.update(1)

                if iteration == miditer1:
                    print("\n=== Stage 1 Completed | Starting Stage 2: Unbalanced OT Alignment ===")

                if iteration % log_interval == 0 or iteration == maxiter:
                    print(
                        f"#Iter {iteration:4d} | recon: {recon_loss.item():.5f} | "
                        f"proto: {proto_loss.item():.5f} | uot: {uot_loss.item():.5f} | "
                        f"tgt: {tgt_loss.item():.5f}"
                    )

                if iteration >= maxiter:
                    pbar.close()
                    return self.predict(rna_test_loader, st_test_loader)

    @torch.no_grad()
    def predict(self, rna_test_loader, st_test_loader):
        """
        Suy luận trực tiếp bằng Learnable Prototypes trên mặt cầu đơn vị.
        Trả về đúng 5 giá trị tương thích với pipeline đánh giá của CTMAP gốc.
        """
        self._set_mode(train=False)

        truth_rna_list, rna_emb_list = [], []
        for rna_data, rna_label, _ in rna_test_loader:
            rna_data = rna_data.to(self.device, non_blocking=True)
            _, z_rna = self.encoder(rna_data)
            truth_rna_list.append(rna_label.numpy())
            rna_emb_list.append(z_rna.cpu().numpy())

        truth_rna = np.concatenate(truth_rna_list)
        rna_embeddings = np.concatenate(rna_emb_list, axis=0)

        truth_st_list, pred_st_list, st_emb_list, idx_list, prob_list = [], [], [], [], []
        unseen_mask = ~self.seen_classes

        for st_data, st_label, id_st in st_test_loader:
            st_data = st_data.to(self.device, non_blocking=True)
            _, z_st = self.encoder(st_data)

            logits = self.proto_head(z_st)
            # Che các lớp không có trong scRNA-seq (nếu user truyền class_num = tổng số lớp)
            if unseen_mask.any():
                logits[:, unseen_mask] = -1e9

            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            truth_st_list.append(st_label.numpy())
            pred_st_list.append(preds.cpu().numpy())
            st_emb_list.append(z_st.cpu().numpy())
            idx_list.append(id_st.numpy())
            prob_list.append(probs.cpu().numpy())

        truth_label = np.concatenate(truth_st_list)
        pred_label = np.concatenate(pred_st_list)
        st_embeddings = np.concatenate(st_emb_list, axis=0)
        batch_indices = np.concatenate(idx_list)
        pred_probs = np.concatenate(prob_list, axis=0)

        # Sắp xếp lại đúng thứ tự tế bào ban đầu
        sorted_order = np.argsort(batch_indices)
        truth_label = truth_label[sorted_order]
        pred_label = pred_label[sorted_order]
        st_embeddings = st_embeddings[sorted_order]
        self.last_pred_probs = pred_probs[sorted_order]  # Lưu xác suất dự đoán để phân tích thêm

        return truth_label, pred_label, truth_rna, rna_embeddings, st_embeddings
