# ------------------------------------------------------------------------
# DINO
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

import copy
import torch
from torch import nn, Tensor

import math
import torch.nn.functional as F
from torch import nn

try:
    import clip 
except:
    pass

def get_clip(model='ViT-B/32', fp32=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, clip_preprocess = clip.load(model, device=device)

    #https://github.com/openai/CLIP/issues/57 
    def convert_models_to_fp32(model): 
        for p in model.parameters(): 
            p.data = p.data.float()
            p.requires_grad = False 
    
    if fp32:
        convert_models_to_fp32(clip_model)

    clip_model.eval()

    return clip_model, clip_preprocess 

def _get_clones(module, N, layer_share=False):
    # import ipdb; ipdb.set_trace()
    if layer_share:
        return nn.ModuleList([module for i in range(N)])
    else:
        return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

def get_sine_pos_embed(
    pos_tensor: torch.Tensor,
    num_pos_feats: int = 128,
    temperature: int = 10000,
    exchange_xy: bool = True,
):
    """generate sine position embedding from a position tensor
    Args:
        pos_tensor (torch.Tensor): shape: [..., n].
        num_pos_feats (int): projected shape for each float in the tensor.
        temperature (int): temperature in the sine/cosine function.
        exchange_xy (bool, optional): exchange pos x and pos y. \
            For example, input tensor is [x,y], the results will be [pos(y), pos(x)]. Defaults to True.
    Returns:
        pos_embed (torch.Tensor): shape: [..., n*num_pos_feats].
    """
    scale = 2 * math.pi
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pos_tensor.device)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / num_pos_feats)

    def sine_func(x: torch.Tensor):
        sin_x = x * scale / dim_t
        sin_x = torch.stack((sin_x[..., 0::2].sin(), sin_x[..., 1::2].cos()), dim=3).flatten(2)
        return sin_x

    pos_res = [sine_func(x) for x in pos_tensor.split([1] * pos_tensor.shape[-1], dim=-1)]
    if exchange_xy:
        pos_res[0], pos_res[1] = pos_res[1], pos_res[0]
    pos_res = torch.cat(pos_res, dim=-1)
    return pos_res

def gen_encoder_output_proposals(memory:Tensor, memory_padding_mask:Tensor, spatial_shapes:Tensor, learnedwh=None):
    """
    Input:
        - memory: bs, \sum{hw}, d_model
        - memory_padding_mask: bs, \sum{hw}
        - spatial_shapes: nlevel, 2
        - learnedwh: 2
    Output:
        - output_memory: bs, \sum{hw}, d_model
        - output_proposals: bs, \sum{hw}, 4
    """
    N_, S_, C_ = memory.shape
    base_scale = 4.0
    proposals = []
    _cur = 0
    for lvl, (H_, W_) in enumerate(spatial_shapes):
        mask_flatten_ = memory_padding_mask[:, _cur:(_cur + H_ * W_)].view(N_, H_, W_, 1)
        valid_H = torch.sum(~mask_flatten_[:, :, 0, 0], 1)
        valid_W = torch.sum(~mask_flatten_[:, 0, :, 0], 1)

        grid_y, grid_x = torch.meshgrid(torch.linspace(0, H_ - 1, H_, dtype=torch.float32, device=memory.device),
                                        torch.linspace(0, W_ - 1, W_, dtype=torch.float32, device=memory.device))
        grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1) # H_, W_, 2

        scale = torch.cat([valid_W.unsqueeze(-1), valid_H.unsqueeze(-1)], 1).view(N_, 1, 1, 2)
        grid = (grid.unsqueeze(0).expand(N_, -1, -1, -1) + 0.5) / scale

        if learnedwh is not None:
            wh = torch.ones_like(grid) * learnedwh.sigmoid() * (2.0 ** lvl)
        else:
            wh = torch.ones_like(grid) * 0.05 * (2.0 ** lvl)

        proposal = torch.cat((grid, wh), -1).view(N_, -1, 4)
        proposals.append(proposal)
        _cur += (H_ * W_)

    output_proposals = torch.cat(proposals, 1)
    output_proposals_valid = ((output_proposals > 0.01) & (output_proposals < 0.99)).all(-1, keepdim=True)
    output_proposals = torch.log(output_proposals / (1 - output_proposals)) # unsigmoid
    output_proposals = output_proposals.masked_fill(memory_padding_mask.unsqueeze(-1), float('inf'))
    output_proposals = output_proposals.masked_fill(~output_proposals_valid, float('inf'))

    output_memory = memory
    output_memory = output_memory.masked_fill(memory_padding_mask.unsqueeze(-1), float(0))
    output_memory = output_memory.masked_fill(~output_proposals_valid, float(0))

    return output_memory, output_proposals


class RandomBoxPerturber():
    def __init__(self, x_noise_scale=0.2, y_noise_scale=0.2, w_noise_scale=0.2, h_noise_scale=0.2) -> None:
        self.noise_scale = torch.Tensor([x_noise_scale, y_noise_scale, w_noise_scale, h_noise_scale])

    def __call__(self, refanchors: Tensor) -> Tensor:
        nq, bs, query_dim = refanchors.shape
        device = refanchors.device

        noise_raw = torch.rand_like(refanchors)
        noise_scale = self.noise_scale.to(device)[:query_dim]

        new_refanchors = refanchors * (1 + (noise_raw - 0.5) * noise_scale)
        return new_refanchors.clamp_(0, 1)


def sigmoid_focal_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2, reduction: str = 'mean'):
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha: (optional) Weighting factor in range (0,1) to balance
                positive vs negative examples. Default = -1 (no weighting).
        gamma: Exponent of the modulating factor (1 - p_t) to
               balance easy vs hard examples.
    Returns:
        Loss tensor
    """
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    if reduction == 'mean':
        return loss.mean(1).sum() / num_boxes
    else:
        return loss 

def standard_bce_focal_loss(inputs, targets, alpha: float = 0.25, gamma: float = 2.0, reduction='none'):
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    if reduction == 'none':
        return loss
    elif reduction == 'sum':
        return loss.sum()

    return loss.mean()

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, add_norm=False):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

        self.add_norm = add_norm
        if self.add_norm:
            assert len(self.layers) == 2, "len(layers) != 2"
            self.norm = nn.LayerNorm(hidden_dim)


    def forward(self, x):
        if self.add_norm:
            x = self.layers[0](x)
            x = F.relu(self.norm(x))

            return self.layers[1](x)


        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def _get_activation_fn(activation, d_model=256, batch_dim=0):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    if activation == "prelu":
        return nn.PReLU()
    if activation == "selu":
        return F.selu

    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")


def gen_sineembed_for_position(pos_tensor, d_model=256):
    # n_query, bs, _ = pos_tensor.size()
    # sineembed_tensor = torch.zeros(n_query, bs, 256)

    half_d = d_model // 2
    scale = 2 * math.pi
    dim_t = torch.arange(half_d, dtype=torch.float32, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / half_d)
    x_embed = pos_tensor[:, :, 0] * scale
    y_embed = pos_tensor[:, :, 1] * scale
    pos_x = x_embed[:, :, None] / dim_t
    pos_y = y_embed[:, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
    pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
    if pos_tensor.size(-1) == 2:
        pos = torch.cat((pos_y, pos_x), dim=2)
    elif pos_tensor.size(-1) == 4:
        w_embed = pos_tensor[:, :, 2] * scale
        pos_w = w_embed[:, :, None] / dim_t
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)

        h_embed = pos_tensor[:, :, 3] * scale
        pos_h = h_embed[:, :, None] / dim_t
        pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)

        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
    else:
        raise ValueError("Unknown pos_tensor shape(-1):{}".format(pos_tensor.size(-1)))
    return pos


def ce_focal_loss(inputs, targets, alpha=0.25, gamma=2.0, reduction='none'):
    ce_loss = F.cross_entropy(inputs, targets, reduction='none')
    pt = torch.exp(-ce_loss)
    loss = alpha * (1-pt)**gamma * ce_loss

    if reduction == 'sum':
        return loss.sum()
    elif reduction == 'none':
        return loss
    
    return loss.mean()

class ContrastiveEmbed(nn.Module):
    def __init__(self, max_text_len=256):
        """
        Args:
            max_text_len: max length of text.
        """
        super().__init__()
        self.max_text_len = max_text_len

    def __repr__(self):
        return f"{self.__class__.__name__}(max_text_len={self.max_text_len})"

    def forward(self, x, text_dict):
        """_summary_

        Args:
            x (_type_): _description_
            text_dict (_type_): _description_
            {
                'encoded_text': encoded_text, # bs, 195, d_model
                'text_token_mask': text_token_mask, # bs, 195
                        # True for used tokens. False for padding tokens
            }
        Returns:
            _type_: _description_
        """
        assert isinstance(text_dict, dict)

        y = text_dict["encoded_text"]
        text_token_mask = text_dict["text_token_mask"]

        res = x @ y.transpose(-1, -2)
        res.masked_fill_(~text_token_mask[:, None, :], float("-inf"))

        # padding to max_text_len
        new_res = torch.full((*res.shape[:-1], self.max_text_len), float("-inf"), device=res.device)
        new_res[..., : res.shape[-1]] = res

        return new_res



class FrequencyBias(nn.Module):
    """
    The goal of this is to provide a simplified way of computing
    P(predicate | obj1, obj2, img).
    """

    def __init__(self, statistics, eps=1e-3):
        super(FrequencyBias, self).__init__()
        pred_dist = statistics['pred_dist'].float()
        assert pred_dist.size(0) == pred_dist.size(1)

        self.num_objs = pred_dist.size(0)
        self.num_rels = pred_dist.size(2)
        pred_dist = pred_dist.view(-1, self.num_rels)

        self.obj_baseline = nn.Embedding(self.num_objs*self.num_objs, self.num_rels)
        with torch.no_grad():
            self.obj_baseline.weight.copy_(pred_dist, non_blocking=True)

    def index_with_labels(self, labels):
        """
        :param labels: [batch_size, 2]
        :return:
        """
        return self.obj_baseline(labels[:, 0] * self.num_objs + labels[:, 1])

    def index_with_probability(self, pair_prob):
        """
        :param labels: [batch_size, num_obj, 2]
        :return:
        """
        batch_size, num_obj, _ = pair_prob.shape

        joint_prob = pair_prob[:,:,0].contiguous().view(batch_size, num_obj, 1) * pair_prob[:,:,1].contiguous().view(batch_size, 1, num_obj)

        return joint_prob.view(batch_size, num_obj*num_obj)  @ self.obj_baseline.weight

    def forward(self, labels):
        # implement through index_with_labels
        return self.index_with_labels(labels)


class RelationBiasAdapter(nn.Module):
    """Small zero-init residual head for bias-preserving relation unbiasing."""

    def __init__(self, hidden_dim, num_rel_classes, num_obj_classes=0,
                 use_pair_embedding=False, pair_embed_dim=32,
                 adapter_hidden_dim=0, adapter_layers=1,
                 residual_scale=0.1, residual_clamp=0.1,
                 target_predicates="on,of,has,in,wearing",
                 preserve_head_predicates="on,of,has,in,wearing",
                 confusion_coarse_predicates="on,of,has,in,wearing",
                 confusion_fine_predicates="parked on,standing on,sitting on,laying on,walking on,in front of,above,under,wears",
                 confusion_group="spatial"):
        super().__init__()
        self.use_pair_embedding = bool(use_pair_embedding)
        self.residual_scale = float(residual_scale)
        self.residual_clamp = float(residual_clamp)
        self.target_predicates = target_predicates
        self.preserve_head_predicates = preserve_head_predicates
        self.confusion_coarse_predicates = confusion_coarse_predicates
        self.confusion_fine_predicates = confusion_fine_predicates
        self.confusion_group = confusion_group

        input_dim = hidden_dim
        if self.use_pair_embedding:
            obj_count = max(1, int(num_obj_classes))
            self.sub_embed = nn.Embedding(obj_count, pair_embed_dim)
            self.obj_embed = nn.Embedding(obj_count, pair_embed_dim)
            input_dim += pair_embed_dim * 2
        else:
            self.sub_embed = None
            self.obj_embed = None

        if int(adapter_layers) >= 2:
            adapter_hidden_dim = int(adapter_hidden_dim) if int(adapter_hidden_dim) > 0 else hidden_dim
            self.net = nn.Sequential(
                nn.Linear(input_dim, adapter_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(adapter_hidden_dim, num_rel_classes),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        else:
            self.net = nn.Linear(input_dim, num_rel_classes)
            nn.init.zeros_(self.net.weight)
            nn.init.zeros_(self.net.bias)

    def forward(self, relation_feat, pair_labels=None):
        feat = relation_feat
        if self.use_pair_embedding and pair_labels is not None:
            sub = pair_labels[:, 0].clamp(min=0, max=self.sub_embed.num_embeddings - 1)
            obj = pair_labels[:, 1].clamp(min=0, max=self.obj_embed.num_embeddings - 1)
            feat = torch.cat((feat, self.sub_embed(sub), self.obj_embed(obj)), dim=-1)
        return self.net(feat)


def unwrap_ddp(module):
    return module.module if hasattr(module, "module") else module


def predicate_ids_from_names(predicate_names, names):
    if not predicate_names or not names:
        return set()
    if isinstance(names, str):
        query_names = [name.strip().replace("_", " ") for name in names.replace("|", ",").split(",")]
    else:
        query_names = [str(name).strip().replace("_", " ") for name in names]
    name_to_idx = {name: idx for idx, name in enumerate(predicate_names)}
    return {int(name_to_idx[name]) for name in query_names if name and name in name_to_idx}


def apply_relation_bias_adapter(base_logits, relation_feat, pair_labels, adapter, predicate_names=None):
    if adapter is None:
        return base_logits, None

    adapter_cfg = unwrap_ddp(adapter)
    residual = adapter(relation_feat, pair_labels)
    clamp_value = float(getattr(adapter_cfg, "residual_clamp", 0.0))
    if clamp_value > 0.0:
        residual = residual.clamp(min=-clamp_value, max=clamp_value)

    target_ids = predicate_ids_from_names(
        predicate_names, getattr(adapter_cfg, "target_predicates", ""))
    if target_ids:
        mask = torch.zeros_like(residual)
        for pred_id in target_ids:
            if 0 <= int(pred_id) < mask.shape[-1]:
                mask[:, int(pred_id)] = 1.0
        residual = residual * mask

    final_logits = base_logits + float(getattr(adapter_cfg, "residual_scale", 0.1)) * residual
    return final_logits, residual



# from https://github.com/orrzohar/PROB/blob/main/models/prob_deformable_detr.py
class ProbObjectnessHead(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.flatten = nn.Flatten(0,1)
        self.objectness_bn = nn.BatchNorm1d(hidden_dim, affine=False)

    def freeze_prob_model(self):
        self.objectness_bn.eval()

    def forward(self, x):
        out=self.flatten(x)
        out=self.objectness_bn(out).unflatten(0, x.shape[:2])
        return out.norm(dim=-1)**2

class FullProbObjectnessHead(nn.Module):
    def __init__(self, hidden_dim=256, device='cpu'):
        super().__init__()
        self.flatten = nn.Flatten(0, 1)
        self.momentum = 0.1
        self.obj_mean=nn.Parameter(torch.ones(hidden_dim, device=device), requires_grad=False)
        self.obj_cov=nn.Parameter(torch.eye(hidden_dim, device=device), requires_grad=False)
        self.inv_obj_cov=nn.Parameter(torch.eye(hidden_dim, device=device), requires_grad=False)
        self.device=device
        self.hidden_dim=hidden_dim
            
    def update_params(self,x):
        out=self.flatten(x).detach()
        obj_mean=out.mean(dim=0)
        obj_cov=torch.cov(out.T)
        self.obj_mean.data = self.obj_mean*(1-self.momentum) + self.momentum*obj_mean
        self.obj_cov.data = self.obj_cov*(1-self.momentum) + self.momentum*obj_cov
        return
    
    def update_icov(self):
        self.inv_obj_cov.data = torch.pinverse(self.obj_cov.detach().cpu(), rcond=1e-6).to(self.device)
        return
        
    def mahalanobis(self, x):
        out=self.flatten(x)
        delta = out - self.obj_mean
        m = (delta * torch.matmul(self.inv_obj_cov, delta.T).T).sum(dim=-1)
        return m.unflatten(0, x.shape[:2])
    
    def set_momentum(self, m):
        self.momentum=m
        return
    
    def forward(self, x):
        if self.training:
            self.update_params(x)
        return self.mahalanobis(x)    


# ==================== TDA (Test-time Dynamic Adaptation) Helper Functions ====================

class TDAOnlineStats:
    """고정 메모리로 분포 통계를 온라인으로 추적 (Welford + histogram)."""
    def __init__(self, hist_min=0.0, hist_max=1.0, num_bins=100):
        self.n = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._min = float('inf')
        self._max = float('-inf')
        self.hist_min = hist_min
        self.hist_max = hist_max
        self.num_bins = num_bins
        self.hist_counts = [0] * num_bins

    def update_single(self, x):
        self.n += 1
        delta = x - self._mean
        self._mean += delta / self.n
        delta2 = x - self._mean
        self._m2 += delta * delta2
        if x < self._min:
            self._min = x
        if x > self._max:
            self._max = x
        idx = int((x - self.hist_min) / (self.hist_max - self.hist_min) * self.num_bins)
        idx = max(0, min(self.num_bins - 1, idx))
        self.hist_counts[idx] += 1

    def update_batch(self, tensor_flat):
        """1-D tensor 또는 list를 한번에 업데이트한다."""
        if hasattr(tensor_flat, 'tolist'):
            vals = tensor_flat.tolist()
        else:
            vals = tensor_flat
        for x in vals:
            self.update_single(x)

    def get_summary(self):
        if self.n == 0:
            return None
        std = (self._m2 / self.n) ** 0.5 if self.n > 1 else 0.0
        bin_width = (self.hist_max - self.hist_min) / self.num_bins
        cum = 0
        percentiles = {}
        targets = {5: None, 10: None, 25: None, 50: None, 75: None, 90: None, 95: None}
        for i, c in enumerate(self.hist_counts):
            cum += c
            frac = cum / self.n * 100
            for p in list(targets.keys()):
                if targets[p] is None and frac >= p:
                    targets[p] = self.hist_min + (i + 0.5) * bin_width
            if all(v is not None for v in targets.values()):
                break
        for p in targets:
            if targets[p] is None:
                targets[p] = self._max
        return {
            'n': self.n, 'mean': self._mean, 'std': std,
            'min': self._min, 'max': self._max,
            'percentiles': targets,
            'hist_counts': list(self.hist_counts),
            'hist_min': self.hist_min, 'hist_max': self.hist_max,
        }
@torch.no_grad()
def tda_update_cache(cache, pred_class, feature, loss, shot_capacity, prob_map=None, weight=None):
    """TDA: 캐시에 새로운 feature를 추가하거나, 더 낮은 loss를 가진 feature로 교체"""
    pred = int(pred_class)
    if prob_map is not None:
        item = [feature, loss, prob_map]
    else:
        item = [feature, loss]
    if weight is not None:
        item.append(float(weight))

    if pred in cache:
        if len(cache[pred]) < shot_capacity:
            cache[pred].append(item)
        elif loss < cache[pred][-1][1]:
            cache[pred][-1] = item
        cache[pred] = sorted(cache[pred], key=lambda x: x[1])
    else:
        cache[pred] = [item]


@torch.no_grad()
def tda_compute_cache_logits(features, cache, alpha, beta, num_classes,
                             neg_mask_thresholds=None, affinity_collector=None):
    """TDA: 캐시 기반으로 classification logit 보정값 계산"""
    if not cache:
        return None

    cache_keys = []
    cache_values = []
    cache_weights = []
    for class_index in sorted(cache.keys()):
        for item in cache[class_index]:
            cache_keys.append(item[0])
            if neg_mask_thresholds is not None:
                cache_values.append(item[2])
                cache_weights.append(item[3] if len(item) > 3 else 1.0)
            else:
                cache_values.append(class_index)
                cache_weights.append(item[2] if len(item) > 2 else 1.0)

    cache_keys = torch.cat(cache_keys, dim=0)

    if neg_mask_thresholds is not None:
        cache_values = torch.cat(cache_values, dim=0)
        cache_values = ((cache_values > neg_mask_thresholds[0]) &
                        (cache_values < neg_mask_thresholds[1])).float()
    else:
        cache_values = F.one_hot(
            torch.tensor(cache_values, dtype=torch.long),
            num_classes=num_classes
        ).float().to(features.device)
    cache_weights = torch.tensor(cache_weights, dtype=torch.float32, device=features.device).view(1, -1)

    affinity = features @ cache_keys.T

    if affinity_collector is not None:
        affinity_collector.update_batch(affinity.detach().cpu().flatten())

    cache_logits = (((-1) * (beta - beta * affinity)).exp() * cache_weights) @ cache_values

    return alpha * cache_logits
# ==================== TDA Helper Functions End ====================

