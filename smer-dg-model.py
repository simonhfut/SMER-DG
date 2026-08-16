"""
PMER-Net: Physics-Informed Multi-Expert Evidence Redistribution Network
for Domain-Generalized Machinery Fault Diagnosis Under Compound Imbalance.

This file implements the model strictly following the equations and the
training/inference protocol described in Section III of the paper:

  III-A  Problem formulation, two-phase training, inference protocol
  III-B  Dynamic Invariant Feature Masking (DIFM)               Eqs. (3)-(7)
  III-C  Domain-Expert-Guided Distillation (DEGD)               Eqs. (8)-(11)
  III-D  Physics-Informed Complementary Evidence Construction   Eqs. (12)-(14)
  III-E  Optimization and Inference                             Eqs. (15)-(17)

Inference uses only the shared dual-stream extractor g_theta and the
unified classifier h_omega (Eq. 1). Source-domain experts, the mask
generator r_psi, and the auxiliary classifier h_{omega_r} are training-only
auxiliaries and are removed at deployment.
"""

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================================
#  Argument parsing
# =========================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description='PMER-Net: Physics-Informed Multi-Expert Evidence '
                    'Redistribution Network for domain-generalized machinery '
                    'fault diagnosis under compound imbalance.')

    # --- Data / architecture ---
    parser.add_argument('--num_classes', type=int, required=True,
                        help='Number of fault classes C')
    parser.add_argument('--sequence_length', type=int, default=2048,
                        help='Input signal length L ')
    parser.add_argument('--input_channels', type=int, required=True,
                        help='Number of input signal channels Q')
    parser.add_argument('--num_domains', type=int, required=True,
                        help='Number of source domains K ')
    parser.add_argument('--feature_dim', type=int, default=512,
                        help='Latent feature dimension d')

    parser.add_argument('--physics_win_sizes', type=int, nargs='+',
                        default=[128, 256, 512],
                        help='Multi-scale sliding-window sizes for physics '
                             'descriptors phi(w)')
    parser.add_argument('--physics_stride_ratio', type=float, default=0.25,
                        help='Stride ratio for physics sliding windows')
    parser.add_argument('--alpha_init', type=float, default=0.1,
                        help='Initial value of learnable scalar alpha in '
                             'Eq. (13); paper uses alpha_0 = 0.1')
    parser.add_argument('--se_reduction', type=int, default=16,
                        help='Reduction ratio of SE blocks in BasicBlock1D')


    parser.add_argument('--kappa', type=float, default=0.8,
                        help='Fixed keep ratio kappa in Eq. (3); '
                             'paper uses 0.8')


    parser.add_argument('--beta', type=float, default=4.0,
                        help='Entropy sensitivity beta in Eq. (9); '
                             'paper uses 4.0')
    parser.add_argument('--rho', type=float, default=0.3,
                        help='Batch-level expert reliability threshold rho '
                             'in Eq. (10); paper uses 0.3')


    parser.add_argument('--lambda_o', type=float, default=0.25,
                        help='Orthogonality weight lambda_o in Eq. (14); 0.25')
    parser.add_argument('--lambda_v', type=float, default=0.25,
                        help='Variance weight lambda_v in Eq. (14); 0.25')
    parser.add_argument('--lambda_d', type=float, default=1.2,
                        help='Distillation weight lambda_d in Eq. (16); 1.2')
    parser.add_argument('--lambda_r', type=float, default=0.05,
                        help='Auxiliary-classifier weight lambda_r in '
                             'Eq. (16); 0.05')
    parser.add_argument('--var_threshold', type=float, default=0.3,
                        help='Variance threshold tau in Eq. (14); 0.3')
    parser.add_argument('--label_smoothing', type=float, default=0.08,
                        help='Label smoothing in ell_ls for L_exp (Eq. 8); '
                             'paper uses 0.08')


    parser.add_argument('--warmup_threshold', type=int, default=15,
                        help='Epoch E_w at which DEGD and DIFM are activated '
                             '(transition from Phase I to Phase II); paper 15')

    return parser.parse_args()


# =========================================================================
#  Building Blocks
# =========================================================================
class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation module, embedded in every residual block."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False), nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c, _ = x.shape
        w = self.fc(self.pool(x).view(b, c))
        return x * w.view(b, c, 1)


class BasicBlock1D(nn.Module):
    """1-D residual block with SE attention (backbone unit)."""

    def __init__(self, in_ch, out_ch, stride=1, se_reduction=16):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch, se_reduction)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm1d(out_ch))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.relu(out + self.shortcut(x))


class ResNetBackbone1D(nn.Module):
    """
    Shared 1-D ResNet-18-style backbone with SE blocks. Returns the
    pre-pooling feature map F^d of shape (B, feature_dim, T').

    Used by both:
      * the dual-stream extractor g_theta (deep branch)
      * each domain expert e_{phi_k} (the experts re-use the architecture
        but do *not* share parameters with the deployed model -- Section III-C)
    """

    def __init__(self, input_channels, feature_dim=512, se_reduction=16):
        super().__init__()
        # Width schedule: 64 -> 128 -> 256 -> feature_dim (default 512)
        widths = [64, 128, 256, feature_dim]
        self.in_planes = widths[0]
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, widths[0], 7, 2, 3, bias=False),
            nn.BatchNorm1d(widths[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3, 2, 1))
        self.layer1 = self._make_layer(widths[0], 2, 1, se_reduction)
        self.layer2 = self._make_layer(widths[1], 2, 2, se_reduction)
        self.layer3 = self._make_layer(widths[2], 2, 2, se_reduction)
        self.layer4 = self._make_layer(widths[3], 2, 2, se_reduction)

    def _make_layer(self, planes, n_blocks, stride, se_r):
        layers = []
        for s in [stride] + [1] * (n_blocks - 1):
            layers.append(BasicBlock1D(self.in_planes, planes, s, se_r))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return x                            # (B, feature_dim, T')


# =========================================================================
#  Physics-Informed Branch
# =========================================================================
class MultiScalePhysicsBranch(nn.Module):
    """
    Computes the six physics descriptors in Eq. (12):

        phi(w) = [Kur, Ske, IF, CLF, SF, CrF]^T

    at multiple sliding-window scales, averages over windows, concatenates
    across (channels x scales) into u in R^{6*Q*S}, and projects to R^d:

        v^p = LN(MLP(u))                                    (Eq. 13)

    The returned v^p is *not* multiplied by alpha; the learnable scalar alpha
    is applied later in DualStreamExtractor so that v^p remains available
    (un-scaled) for the complementarity regularizer L_comp (Eq. 14).
    """

    def __init__(self, input_channels, out_dim=512,
                 win_sizes=(128, 256, 512), stride_ratio=0.25):
        super().__init__()
        self.win_sizes = win_sizes
        self.strides = [max(16, int(w * stride_ratio)) for w in win_sizes]
        # u in R^{6 * Q * S} -- 6 descriptors, Q channels, S window scales
        total_desc = input_channels * 6 * len(win_sizes)
        # Eq. (13): v^p = LN(MLP(u))  -- LN is the final operation
        self.mlp = nn.Sequential(
            nn.Linear(total_desc, 256), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(256, out_dim))
        self.layer_norm = nn.LayerNorm(out_dim)

    # ---- per-window descriptors (Eq. 12) ----------------------------------
    @staticmethod
    def _six_descriptors(x):
        """
        x: (N, C, win)  -> returns (N, C*6) descriptors
            Kur : (E[(x-mu)^4]) / sigma^4
            Ske : (E[(x-mu)^3]) / sigma^3
            IF  : |x|_max / mean(|x|)            (impulse factor)
            CLF : |x|_max / (mean(sqrt(|x|)))^2  (clearance factor)
            SF  : rms / mean(|x|)                (shape factor)
            CrF : |x|_max / rms                  (crest factor)
        """
        eps = 1e-8
        mu = x.mean(-1, keepdim=True)
        sd = x.std(-1, keepdim=True) + eps
        rms = ((x ** 2).mean(-1, keepdim=True) + eps).sqrt()
        ma = x.abs().mean(-1, keepdim=True) + eps
        pk = x.abs().max(-1, keepdim=True)[0]
        c = x - mu
        sqm = x.abs().sqrt().mean(-1, keepdim=True) ** 2 + eps
        desc = torch.cat([
            (c ** 4).mean(-1, keepdim=True) / (sd ** 4 + eps),   # Kur
            (c ** 3).mean(-1, keepdim=True) / (sd ** 3 + eps),   # Ske
            pk / ma,                                              # IF
            pk / sqm,                                             # CLF
            rms / ma,                                             # SF
            pk / rms,                                             # CrF
        ], dim=-1)                                                # (N, C, 6)
        return desc.view(x.size(0), -1)                           # (N, C*6)

    # ---- average descriptors over windows at one scale --------------------
    def _one_scale(self, x, win, stride):
        B, C, L = x.shape
        if L < win:
            return self._six_descriptors(x)
        u = x.unfold(2, win, stride)                              # (B,C,nw,win)
        nw = u.size(2)
        stats = self._six_descriptors(
            u.permute(0, 2, 1, 3).reshape(B * nw, C, win))        # (B*nw, C*6)
        return stats.view(B, nw, -1).mean(dim=1)                  # (B, C*6)

    def forward(self, x):
        """
        x : (B, Q, L)
        return v^p in R^d  (no alpha applied yet)
        """
        u = torch.cat(
            [self._one_scale(x, w, s)
             for w, s in zip(self.win_sizes, self.strides)], dim=1)   # (B, 6QS)
        v_p = self.layer_norm(self.mlp(u))                            # Eq. (13)
        return v_p


# =========================================================================
#  Dual-Stream Extractor
# =========================================================================
class DualStreamExtractor(nn.Module):
    """
    Shared feature extractor g_theta combining:
        * deep stream F^d in R^{d x T'}
        * physics stream v^p in R^d

    Pre-pooling fusion (Eq. 13):
        P = (alpha * v^p) 1_{T'}^T  in R^{d x T'}
        z = GAP(F^d + P)             in R^d

    For the complementarity loss L_comp (Eq. 14) we also return:
        z_d = GAP(F^d)               -- deep-only pooled feature
        z_p = v^p                    -- physics feature without alpha
    """

    def __init__(self, input_channels, feature_dim=512,
                 physics_wins=(128, 256, 512), physics_sr=0.25,
                 se_reduction=16, alpha_init=0.1):
        super().__init__()
        self.deep_branch = ResNetBackbone1D(
            input_channels, feature_dim, se_reduction)
        self.physics_branch = MultiScalePhysicsBranch(
            input_channels, feature_dim, physics_wins, physics_sr)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.feature_dim = feature_dim

    def forward(self, x):
        F_d = self.deep_branch(x)                          # (B, d, T')
        v_p = self.physics_branch(x)                       # (B, d)

        T_prime = F_d.shape[-1]
        # Pre-pooling broadcast of physics features along temporal axis
        P = (self.alpha * v_p).unsqueeze(-1).expand(-1, -1, T_prime)
        z = self.avgpool(F_d + P).flatten(1)               # z  in R^d (Eq. 13)

        # For regularization only (do not feed alpha here)
        z_d = self.avgpool(F_d).flatten(1)                 # z^d in R^d
        z_p = v_p                                           # z^p in R^d
        return z, z_d, z_p


# =========================================================================
#  Domain Expert
# =========================================================================
class DomainExpert(nn.Module):
    """
    Independent source-domain expert e_{phi_k}. Each expert has its own
    backbone and classification head and shares NO parameters with the
    unified model. Experts are trained only by L_exp (Eq. 8) and are
    discarded at inference (Section III-E).
    """

    def __init__(self, input_channels, num_classes,
                 feature_dim=512, se_reduction=16):
        super().__init__()
        self.backbone = ResNetBackbone1D(
            input_channels, feature_dim, se_reduction)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        feat = self.avgpool(self.backbone(x)).flatten(1)
        return self.classifier(feat)                       # logits in R^C


# =========================================================================
#  Mask Generator
# =========================================================================
class MaskGenerator(nn.Module):
    """
    Lightweight mask generator r_psi:  z -> importance scores a in (0, 1)^d.

    Structure (matches Fig. 2 inset):
        FC(d -> d/2) -> ReLU -> Dropout(0.1) -> FC(d/2 -> d) -> Sigmoid
    """

    def __init__(self, feature_dim, hidden_ratio=0.5, dropout=0.1):
        super().__init__()
        h = max(int(feature_dim * hidden_ratio), 64)
        self.net = nn.Sequential(
            nn.Linear(feature_dim, h),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(h, feature_dim),
            nn.Sigmoid())

    def forward(self, z):
        return self.net(z)                                 # a in R^d, in (0,1)


# =========================================================================
#  PMER-Net
# =========================================================================
class PMERNet(nn.Module):
    """
    PMER-Net.  See module docstring for the per-section equation mapping.

    Components
    ----------
    extractor        : DualStreamExtractor  (g_theta)
    classifier       : nn.Linear            (h_omega -- unified classifier)
    aux_classifier   : nn.Linear            (h_{omega_r} -- training only)
    mask_generator   : MaskGenerator        (r_psi      -- training only)
    experts          : nn.ModuleList[DomainExpert]  (e_{phi_k} -- training only)

    Two-phase training (Section III-E)
    ----------------------------------
    Phase I  (epoch < E_w): mask is fixed to m = 1, DIFM and L_dist inactive.
        L_I = L_main + L_comp                                       (Eq. 15)
        experts are trained independently by L_exp                  (Eq. 8)

    Phase II (epoch >= E_w): DIFM and DEGD are jointly active.
        L_II = L_main + L_comp + lambda_d L_dist + lambda_r L_aux    (Eq. 16)
        L_mask = L~_main - L~_aux (reliability-weighted)             (Eq. 17)
        experts continue to be trained by L_exp                      (Eq. 8)

    Inference (Section III-E)
    -------------------------
    Only g_theta and h_omega are retained. Mask is bypassed by m = 1, so
        y_hat = argmax_c [h_omega(g_theta(x))]_c                     (Eq. 1)
    """

    def __init__(self, num_classes, input_channels, sequence_length,
                 num_domains, feature_dim=512,
                 physics_wins=(128, 256, 512), physics_sr=0.25,
                 se_reduction=16, alpha_init=0.1, kappa=0.8):
        super().__init__()
        self.num_classes = num_classes
        self.num_domains = num_domains
        self.feature_dim = feature_dim
        self.kappa = kappa
        # sequence_length is kept only for bookkeeping (model is fully conv)
        self.sequence_length = sequence_length

        # --- Shared dual-stream extractor g_theta (Section III-D) ---
        self.extractor = DualStreamExtractor(
            input_channels, feature_dim, physics_wins, physics_sr,
            se_reduction, alpha_init)

        # --- Unified classifier h_omega (Eq. 1) ---
        self.classifier = nn.Linear(feature_dim, num_classes)

        # --- K independent source-domain experts (Eq. 8) ---
        self.experts = nn.ModuleList([
            DomainExpert(input_channels, num_classes,
                         feature_dim, se_reduction)
            for _ in range(num_domains)])

        # --- DIFM components: mask generator + auxiliary classifier ---
        self.mask_generator = MaskGenerator(feature_dim)
        self.aux_classifier = nn.Linear(feature_dim, num_classes)

    # =====================================================================
    #  Forward (training-time, full computation graph)
    # =====================================================================
    def forward(self, x, domains=None, phase2=False):
        """
        Parameters
        ----------
        x       : (B, Q, L) raw vibration signal batch
        domains : (B,)      domain index k in {0, ..., K-1} for each sample
        phase2  : bool      True iff epoch >= E_w (DIFM + DEGD active)

        Returns
        -------
        dict with all quantities needed for loss computation in either phase.
            z, z_d, z_p     -- pooled features (Section III-D)
            z_m, z_r        -- masked subspaces (Eq. 5), z_r is None in Phase I
            logits_main     -- h_omega(z_m)               (Eq. 6)
            logits_aux      -- h_{omega_r}(z_r) or None   (Eq. 6, Phase II)
            mask            -- the binary mask m (or None in Phase I)
            expert_logits   -- dict[k] = logits e_{phi_k}(x_k) for k in K_b
            expert_probs    -- dict[k] = softmax(expert_logits[k])  (Eq. 8)
            expert_index    -- dict[k] = boolean index of x belonging to S_k
        """
        B = x.size(0)
        D = self.feature_dim

        # --- 1. Shared dual-stream feature extraction (Section III-D) ----
        z, z_d, z_p = self.extractor(x)

        # --- 2. Domain experts: route each sample to its own expert ------
        #     K_b = {k : there exists at least one x in batch with d=k}
        expert_logits, expert_probs, expert_index = {}, {}, {}
        if domains is not None:
            for k, expert in enumerate(self.experts):
                idx_k = (domains == k)
                if idx_k.sum() == 0:
                    continue                                    # skip absent
                logits_k = expert(x[idx_k])
                expert_logits[k] = logits_k
                expert_probs[k] = F.softmax(logits_k, dim=1)
                expert_index[k] = idx_k

        # --- 3. DIFM mask (Eqs. 3-5) -------------------------------------
        # Phase I: m = 1 (mask inactive). When updating the target model in
        # Phase II, the mask generator parameters psi are treated as fixed,
        # so we generate the mask under no_grad here. The mask generator is
        # updated separately via mask_generator_forward() with STE.
        if phase2:
            with torch.no_grad():
                a = self.mask_generator(z.detach())             # importance
                keep_k = max(1, int(self.kappa * D))            # |I_kappa|
                _, topk_idx = torch.topk(a, keep_k, dim=1)      # I_kappa(x)
                m = torch.zeros(B, D, device=x.device)
                m.scatter_(1, topk_idx, 1.0)                    # Eq. (4)
            z_m = m * z                                          # Eq. (5)
            z_r = (1.0 - m) * z                                  # Eq. (5)
        else:
            m = None
            z_m = z                                              # m = 1
            z_r = None

        # --- 4. Classifier outputs (Eq. 6) -------------------------------
        logits_main = self.classifier(z_m)                       # h_omega(z_m)
        logits_aux = self.aux_classifier(z_r) if (phase2 and z_r is not None) \
            else None                                            # h_{omega_r}(z_r)

        return {
            "z": z, "z_d": z_d, "z_p": z_p,
            "z_m": z_m, "z_r": z_r, "mask": m,
            "logits_main": logits_main,
            "logits_aux": logits_aux,
            "expert_logits": expert_logits,
            "expert_probs": expert_probs,
            "expert_index": expert_index,
        }

    # =====================================================================
    #  Mask Generator Forward (Section III-E, for the L_mask update)
    # =====================================================================
    def mask_generator_forward(self, z_detached):
        """
        Recomputes z_m and z_r with gradient tracking *only* through psi
        (the mask generator), using the straight-through estimator (STE)
        for the hard TopK mask.

        Per Section III-E: "When updating the mask generator, z, h_omega,
        and h_{omega_r} are detached. Thus, the gradient reaches only psi
        through the straight-through mask."

        This method ONLY constructs the forward graph for psi. The caller
        is responsible for:
          (a) calling this with z that has already been detached, and
          (b) ensuring backward only updates psi (e.g. by giving the mask
              optimizer only mask_generator.parameters(), and / or by
              temporarily setting requires_grad=False on classifier
              and aux_classifier).

        Returns
        -------
        logits_main_psi : h_omega(z_m)      -- gradient flows to psi only
        logits_aux_psi  : h_{omega_r}(z_r)  -- gradient flows to psi only
        """
        D = self.feature_dim
        a = self.mask_generator(z_detached)                     # scores in (0,1)
        keep_k = max(1, int(self.kappa * D))
        # threshold = the k-th largest score per row (kept inclusive)
        threshold = torch.topk(a, keep_k, dim=1).values[:, -1:]
        hard_mask = (a >= threshold).float()
        # Straight-through estimator: forward uses hard mask, backward
        # propagates the gradient as if the mask were the soft score a.
        ste_mask = hard_mask + (a - a.detach())                  # = hard fwd, soft bwd

        z_m = ste_mask * z_detached
        z_r = (1.0 - ste_mask) * z_detached

        logits_main_psi = self.classifier(z_m)
        logits_aux_psi = self.aux_classifier(z_r)
        return logits_main_psi, logits_aux_psi

    # =====================================================================
    #  Inference
    # =====================================================================
    @torch.no_grad()
    def inference(self, x):
        """
        Deployment-time prediction. Experts, mask generator, and auxiliary
        classifier are bypassed (effectively m = 1). Returns logits in R^C.
        """
        z, _, _ = self.extractor(x)
        return self.classifier(z)

    # =====================================================================
    #  Loss Utilities (static -- can also be used standalone)
    # =====================================================================
    # -------- L_main / L_aux -----------------------------------
    @staticmethod
    def classification_loss(logits, labels):
        """Standard cross-entropy. Used both for L_main and for L_aux."""
        return F.cross_entropy(logits, labels)

    # -------- L_exp --------------------------------------------
    @staticmethod
    def expert_loss(expert_logits, expert_index, labels, label_smoothing=0.08):
        """
        L_exp = (1 / |K_b|) * sum_{k in K_b}  E_{(x,y) in S_k} ell_ls(p^e_k, y).

        Parameters
        ----------
        expert_logits : dict[k] -> tensor of shape (n_k, C) returned by forward
        expert_index  : dict[k] -> boolean mask of shape (B,) returned by forward
        labels        : (B,) ground-truth class indices for the full batch
        label_smoothing : float for label-smoothed CE  ell_ls
        """
        if len(expert_logits) == 0:
            # No expert is active in this mini-batch.
            return torch.tensor(0.0, device=labels.device, requires_grad=False)
        per_domain_losses = []
        for k, logits_k in expert_logits.items():
            y_k = labels[expert_index[k]]
            per_domain_losses.append(
                F.cross_entropy(logits_k, y_k,
                                label_smoothing=label_smoothing))
        return torch.stack(per_domain_losses).mean()             # 1/|K_b| sum

    # -------- L_comp  ------------------------------------------
    @staticmethod
    def complementarity_loss(z_d, z_p, lambda_o=0.25, lambda_v=0.25,
                             var_threshold=0.3):
        """
        L_comp = lambda_o * L_orth + lambda_v * L_var       (Eq. 14)

        L_orth = (1/B) * sum_i | cos(z_d_i, z_p_i) |
        L_var  = (1/d) * sum_j max(0, tau - Var_B(z_p_j))

        Returns (L_comp, L_orth, L_var) so the caller can log each term.
        """
        cos = F.cosine_similarity(z_d, z_p, dim=1)              # (B,)
        L_orth = cos.abs().mean()
        L_var = F.relu(var_threshold - z_p.var(dim=0, unbiased=False)).mean()
        L_comp = lambda_o * L_orth + lambda_v * L_var
        return L_comp, L_orth, L_var

    # -------- DEGD reliability bookkeeping -----------------
    @staticmethod
    def _compute_reliability(expert_probs, expert_index, B, num_classes,
                             beta, rho, device):
        """
        Internal helper. Returns:

          eta          : (B,) detached reliability weight per sample
                         (eta_i = r_{k_i}(x_i) if gate passes, else 0)
          gate_mask    : (B,) bool   -- True iff the source expert of x_i
                         passes the batch-level gate delta_k = I(r_bar_k >= rho)
          expert_probs_full : (B, C) detached per-sample expert probability
                         (only valid where gate_mask is True)

        Per Eq. (9):
            H_k(x)  = -(1/log C) sum_c p^e_{k,c}(x) log(p^e_{k,c}(x) + eps)
            r_k(x)  = exp(-beta * H_k(x))
        Per Eq. (10):
            r_bar_k = mean_{x in B_k} r_k(x)
            delta_k = I(r_bar_k >= rho)
        Per Eq. (11):
            eta_i  = sg[r_{k_i}(x_i)]   (detached)
            V      = {i : delta_{k_i} = 1}
        """
        eps = 1e-8
        log_C = math.log(max(num_classes, 2))

        eta = torch.zeros(B, device=device)
        gate_mask = torch.zeros(B, dtype=torch.bool, device=device)
        expert_probs_full = torch.zeros(B, num_classes, device=device)

        for k, probs_k in expert_probs.items():
            idx_k = expert_index[k]
            if idx_k.sum() == 0:
                continue

            # Detach expert probs for reliability computation, because
            # expert parameters are NOT updated by L_dist (Section III-C).
            p_e = probs_k.detach()
            # H_k(x) -- normalized predictive entropy, in [0, 1]
            H_k = -(p_e * torch.log(p_e + eps)).sum(dim=1) / log_C
            # r_k(x) -- per-sample reliability, in (0, 1]
            r_k = torch.exp(-beta * H_k)

            # Batch-level gate (Eq. 10): r_bar_k = mean_{x in B_k} r_k(x)
            r_bar_k = r_k.mean()
            if r_bar_k.item() < rho:
                # delta_k = 0  -- skip this entire domain in the batch
                continue

            # Domain passes the gate: record detached eta_i and expert probs
            eta[idx_k] = r_k                # already detached
            gate_mask[idx_k] = True
            expert_probs_full[idx_k] = p_e

        return eta, gate_mask, expert_probs_full

    # -------- L_dist ------------------------------------------
    @staticmethod
    def distillation_loss(target_probs, expert_probs, expert_index,
                          num_classes, beta=4.0, rho=0.3):
        """
        Reliability-aware distillation:

            L_dist = sum_{i in V} eta_i || p(x_i) - sg[p^e_{k_i}(x_i)] ||_2^2
                     -------------------------------------------------------
                                  sum_{i in V} eta_i + eps                (Eq. 11)

        target_probs : (B, C) -- p(x) = softmax(h_omega(z^m)), keeps gradient
        expert_probs : dict[k] -> (n_k, C)  per-domain expert softmax outputs
        expert_index : dict[k] -> (B,) boolean mask
        """
        eps = 1e-8
        B = target_probs.size(0)
        device = target_probs.device

        if len(expert_probs) == 0:
            return torch.tensor(0.0, device=device)

        eta, gate, p_e_full = PMERNet._compute_reliability(
            expert_probs, expert_index, B, num_classes, beta, rho, device)

        if gate.sum() == 0:
            # No expert passes the batch-level gate -> skip this mini-batch
            return torch.tensor(0.0, device=device)

        # Squared L2 between target and expert probabilities, per sample
        sq_dist = ((target_probs - p_e_full) ** 2).sum(dim=1)    # (B,)
        # Restrict to V = {i : delta_{k_i} = 1}
        eta_v = eta[gate]
        sq_v = sq_dist[gate]
        return (eta_v * sq_v).sum() / (eta_v.sum() + eps)

    # -------- L_mask  ---------
    @staticmethod
    def reliability_weighted_mask_loss(logits_main_psi, logits_aux_psi, labels,
                                       expert_probs, expert_index,
                                       num_classes, beta=4.0, rho=0.3):
        """
        Reliability-refined adversarial objective for the mask generator:

            L~_s    = sum_{i in V} eta_i * ell_s(x_i, y_i)
                      ------------------------------------     for s in {main, aux}
                      sum_{i in V} eta_i + eps                  (Eq. 17)

            L_mask  = L~_main - L~_aux                          (Eq. 17)

        Both per-sample CE losses use the logits produced by
        mask_generator_forward, so gradients flow only into psi (provided
        the classifiers are detached as required by Section III-E).

        Returns
        -------
        (L_mask, L_main_tilde, L_aux_tilde)  -- the latter two for logging.
        If V is empty, returns three zero tensors (caller must skip update).
        """
        eps = 1e-8
        B = labels.size(0)
        device = labels.device

        if len(expert_probs) == 0:
            zero = torch.tensor(0.0, device=device)
            return zero, zero, zero

        eta, gate, _ = PMERNet._compute_reliability(
            expert_probs, expert_index, B, num_classes, beta, rho, device)

        if gate.sum() == 0:
            zero = torch.tensor(0.0, device=device)
            return zero, zero, zero

        # Per-sample CE (no reduction) so we can apply eta as weights
        ce_main = F.cross_entropy(logits_main_psi, labels, reduction='none')
        ce_aux = F.cross_entropy(logits_aux_psi, labels, reduction='none')

        eta_v = eta[gate]
        denom = eta_v.sum() + eps
        L_main_t = (eta_v * ce_main[gate]).sum() / denom
        L_aux_t = (eta_v * ce_aux[gate]).sum() / denom

        # Adversarial: drive main DOWN on V while pushing aux UP on V
        L_mask = L_main_t - L_aux_t
        return L_mask, L_main_t, L_aux_t

    # =====================================================================
    #  Phase-Level Loss Aggregators
    # =====================================================================
    @staticmethod
    def phase1_target_loss(out, labels,
                           lambda_o=0.25, lambda_v=0.25, var_threshold=0.3):
        """
        Phase I target-model loss (Eq. 15):
            L_I = L_main + L_comp
        DIFM, L_aux, and L_dist are inactive (mask is m = 1).

        Returns (L_I, components_dict) where components_dict reports each term.
        """
        L_main = PMERNet.classification_loss(out["logits_main"], labels)
        L_comp, L_orth, L_var = PMERNet.complementarity_loss(
            out["z_d"], out["z_p"], lambda_o, lambda_v, var_threshold)
        L_I = L_main + L_comp
        return L_I, {"L_main": L_main, "L_comp": L_comp,
                     "L_orth": L_orth, "L_var": L_var}

    @staticmethod
    def phase2_target_loss(out, labels, num_classes,
                           lambda_o=0.25, lambda_v=0.25, var_threshold=0.3,
                           lambda_d=1.2, lambda_r=0.05,
                           beta=4.0, rho=0.3):
        """
        Phase II target-model loss (Eq. 16):
            L_II = L_main + L_comp + lambda_d * L_dist + lambda_r * L_aux

        L_main uses logits on z^m, L_aux uses logits on z^r (h_{omega_r}),
        L_dist applies reliability-aware expert distillation in probability
        space, and L_comp keeps the dual-stream branches complementary.

        Note: this loss updates {theta, omega, omega_r} (target model and
        auxiliary classifier). The mask generator psi is updated separately
        through reliability_weighted_mask_loss(). Experts are updated by
        expert_loss(). These three optimizers should be kept *separate* in
        the training loop.
        """
        L_main = PMERNet.classification_loss(out["logits_main"], labels)
        L_aux = PMERNet.classification_loss(out["logits_aux"], labels)
        L_comp, L_orth, L_var = PMERNet.complementarity_loss(
            out["z_d"], out["z_p"], lambda_o, lambda_v, var_threshold)

        target_probs = F.softmax(out["logits_main"], dim=1)
        L_dist = PMERNet.distillation_loss(
            target_probs, out["expert_probs"], out["expert_index"],
            num_classes, beta, rho)

        L_II = L_main + L_comp + lambda_d * L_dist + lambda_r * L_aux
        return L_II, {"L_main": L_main, "L_aux": L_aux,
                      "L_comp": L_comp, "L_orth": L_orth, "L_var": L_var,
                      "L_dist": L_dist}

    # =====================================================================
    #  Helpers for training-loop integration
    # =====================================================================
    def parameter_groups(self):
        """
        Returns the three logically separate parameter groups required by
        the three-optimizer training scheme (Section III-E):

            target_params  : {theta (extractor), omega (classifier),
                              omega_r (aux_classifier)}
                             updated by L_I (Phase I) or L_II (Phase II)
            mask_params    : {psi (mask_generator)}
                             updated by L_mask (Phase II only)
            expert_params  : {phi_k (experts)}
                             updated by L_exp (both phases)
        """
        target_params = (list(self.extractor.parameters())
                         + list(self.classifier.parameters())
                         + list(self.aux_classifier.parameters()))
        mask_params = list(self.mask_generator.parameters())
        expert_params = list(self.experts.parameters())
        return target_params, mask_params, expert_params

    def freeze_classifiers_for_mask_update(self, freeze=True):
        """
        Freezes / unfreezes h_omega and h_{omega_r} during the L_mask
        backward pass, so that the gradient reaches only psi (Section III-E).
        Call with freeze=True before backward, then freeze=False after the
        mask optimizer step.
        """
        for p in self.classifier.parameters():
            p.requires_grad_(not freeze)
        for p in self.aux_classifier.parameters():
            p.requires_grad_(not freeze)


# =========================================================================
#  Quick sanity check
# =========================================================================
if __name__ == '__main__':
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = PMERNet(
        num_classes=args.num_classes,
        input_channels=args.input_channels,
        sequence_length=args.sequence_length,
        num_domains=args.num_domains,
        feature_dim=args.feature_dim,
        physics_wins=tuple(args.physics_win_sizes),
        physics_sr=args.physics_stride_ratio,
        se_reduction=args.se_reduction,
        alpha_init=args.alpha_init,
        kappa=args.kappa,
    ).to(device)

    total = sum(p.numel() for p in model.parameters()) / 1e6
    deployed = (sum(p.numel() for p in model.extractor.parameters())
                + sum(p.numel() for p in model.classifier.parameters())) / 1e6
    expert = sum(p.numel() for p in model.experts.parameters()) / 1e6
    mask_p = sum(p.numel() for p in model.mask_generator.parameters()) / 1e6
    aux_p = sum(p.numel() for p in model.aux_classifier.parameters()) / 1e6

    print("\nPMER-Net Architecture Summary")
    print("=" * 60)
    print(f"  Classes C         : {args.num_classes}")
    print(f"  Channels Q        : {args.input_channels}")
    print(f"  Length L          : {args.sequence_length}")
    print(f"  Latent dim d      : {args.feature_dim}")
    print(f"  Source domains K  : {args.num_domains}")
    print(f"  Keep ratio kappa  : {args.kappa}")
    print(f"  E_w (phase switch): {args.warmup_threshold}")
    print("=" * 60)
    print(f"  Total params      : {total:.2f} M")
    print(f"  Deployed params   : {deployed:.2f} M   (extractor + h_omega)")
    print(f"  Expert params     : {expert:.2f} M   (training only)")
    print(f"  Mask gen params   : {mask_p:.2f} M   (training only)")
    print(f"  Aux clf params    : {aux_p:.2f} M   (training only)")
    print("=" * 60)

    # ---- Phase I forward -----------------------------------------
    B = 8
    x = torch.randn(B, args.input_channels, args.sequence_length, device=device)
    y = torch.randint(0, args.num_classes, (B,), device=device)
    d = torch.randint(0, args.num_domains, (B,), device=device)

    out1 = model(x, domains=d, phase2=False)
    print(f"\n[Phase I]  logits_main: {tuple(out1['logits_main'].shape)}  "
          f"logits_aux: {out1['logits_aux']}")

    L_I, comps1 = PMERNet.phase1_target_loss(
        out1, y, args.lambda_o, args.lambda_v, args.var_threshold)
    print(f"[Phase I]  L_I = L_main + L_comp = "
          f"{comps1['L_main'].item():.4f} + {comps1['L_comp'].item():.4f} "
          f"= {L_I.item():.4f}")

    L_exp = PMERNet.expert_loss(
        out1['expert_logits'], out1['expert_index'], y, args.label_smoothing)
    print(f"[Phase I]  L_exp = {L_exp.item():.4f}")

    # ---- Phase II forward ----------------------------------------
    out2 = model(x, domains=d, phase2=True)
    print(f"\n[Phase II] logits_main: {tuple(out2['logits_main'].shape)}  "
          f"logits_aux: {tuple(out2['logits_aux'].shape)}  "
          f"mask kept dims: {int(out2['mask'][0].sum().item())} / {args.feature_dim}")

    L_II, comps2 = PMERNet.phase2_target_loss(
        out2, y, args.num_classes,
        args.lambda_o, args.lambda_v, args.var_threshold,
        args.lambda_d, args.lambda_r, args.beta, args.rho)
    print(f"[Phase II] L_II = L_main + L_comp + l_d*L_dist + l_r*L_aux")
    print(f"           L_main = {comps2['L_main'].item():.4f}  "
          f"L_comp = {comps2['L_comp'].item():.4f}  "
          f"L_dist = {comps2['L_dist'].item():.4f}  "
          f"L_aux = {comps2['L_aux'].item():.4f}")
    print(f"           L_II   = {L_II.item():.4f}")

    # ---- Mask generator update -----------------------------------
    L_mask, L_main_t, L_aux_t = PMERNet.reliability_weighted_mask_loss(
        *model.mask_generator_forward(out2['z'].detach()),
        y, out2['expert_probs'], out2['expert_index'],
        args.num_classes, args.beta, args.rho)
    print(f"[Mask]     L~_main = {L_main_t.item():.4f}  "
          f"L~_aux = {L_aux_t.item():.4f}  "
          f"L_mask = {L_mask.item():.4f}")

    # ---- Inference  -----------------------------------------------
    pred = model.inference(x)
    print(f"\n[Inference] logits: {tuple(pred.shape)}  "
          f"y_hat: {pred.argmax(1).tolist()}")

    print("\nAll checks passed.")
