# ------------------------------------------------------------------------
# modified from Grounding DINO
# url: https://github.com/gpt4vision/OvSGTR
# Copyright (c) 2024 Joseph Chen. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# 
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------
# Grounding DINO
# url: https://github.com/IDEA-Research/GroundingDINO
# Copyright (c) 2023 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Conditional DETR model and criterion classes.
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
import os
import copy
from typing import List

import math
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops.boxes import batched_nms

import torch.distributed as dist

from groundingdino.util import box_ops, get_tokenlizer
from groundingdino.util.misc import (
    NestedTensor,
    accuracy,
    get_world_size,
    interpolate,
    inverse_sigmoid,
    is_dist_avail_and_initialized,
    nested_tensor_from_tensor_list,
    all_gather 
)

from groundingdino.util.utils import get_phrases_from_posmap
from groundingdino.util.vl_utils import build_captions_and_token_span, create_positive_map_from_span



from ..registry import MODULE_BUILD_FUNCS
from .backbone import build_backbone
from .bertwarper import (
    BertModelWarper,
    generate_masks_with_special_tokens,
    generate_masks_with_special_tokens_and_transfer_map,
)
from .transformer import build_transformer
from .utils import MLP, ContrastiveEmbed 

from .utils import FrequencyBias, RelationBiasAdapter
from .utils import tda_update_cache, tda_compute_cache_logits

# 
import bisect
from .matcher import build_matcher 
from .losses import SetCriterion 
from .dn_components import prepare_for_cdn,dn_post_process

from .graph_infer import graph_infer

MAX_WORDS_LEN = 151





class GroundingDINO(nn.Module):
    """This is the Cross-Attention Detector module that performs object detection"""
    def __init__(
        self,
        backbone,
        transformer,
        num_queries,
        aux_loss=False,
        iter_update=False,
        query_dim=2,
        num_feature_levels=1,
        nheads=8,
        # two stage
        two_stage_type="no",  # ['no', 'standard']
        dec_pred_bbox_embed_share=True,
        two_stage_class_embed_share=True,
        two_stage_bbox_embed_share=True,
        num_patterns=0,
        dn_number=100,
        dn_box_noise_scale=0.4,
        dn_label_noise_ratio=0.5,
        dn_labelbook_size=100,
        text_encoder_type="bert-base-uncased",
        sub_sentence_present=True,
        max_text_len=256,
        num_classes=2000,
        # sgg
        do_sgg=False,
        sgg_mode="full",
        num_rln_cat=51,
        rln_pretraining=False,
        num_rln_queries=1,
        rln_freq_bias=None,
        focal_loss_for_edges=False,
        rln_bias_adapter_enabled=False,
        rln_bias_adapter_use_pair_embedding=False,
        rln_bias_adapter_pair_embed_dim=32,
        rln_bias_adapter_hidden_dim=0,
        rln_bias_adapter_layers=1,
        rln_bias_adapter_scale=0.1,
        rln_bias_adapter_clamp=0.1,
        rln_bias_adapter_target_predicates="on,of,has,in,wearing",
        rln_bias_adapter_preserve_head_predicates="on,of,has,in,wearing",
        rln_bias_adapter_confusion_coarse_predicates="on,of,has,in,wearing",
        rln_bias_adapter_confusion_fine_predicates="parked on,standing on,sitting on,laying on,walking on,in front of,above,under,wears",
        rln_bias_adapter_confusion_group="spatial",
    ):
        """Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         Conditional DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.transformer = transformer
        self.hidden_dim = hidden_dim = transformer.d_model
        self.num_feature_levels = num_feature_levels
        self.nheads = nheads
        self.max_text_len = max_text_len
        self.sub_sentence_present = sub_sentence_present
        self.do_sgg = do_sgg
        self.rln_pretraining = rln_pretraining
        self.sgg_mode = sgg_mode


        # setting query dim
        self.query_dim = query_dim
        assert query_dim == 4

        # for dn training
        self.num_patterns = num_patterns
        self.dn_number = dn_number
        self.dn_box_noise_scale = dn_box_noise_scale
        self.dn_label_noise_ratio = dn_label_noise_ratio
        self.dn_labelbook_size = dn_labelbook_size
        self.label_enc = nn.Embedding(dn_labelbook_size+1, hidden_dim)

        # bert
        self.tokenizer = get_tokenlizer.get_tokenlizer(text_encoder_type)

        self.bert = get_tokenlizer.get_pretrained_language_model(text_encoder_type)
        self.bert.pooler.dense.weight.requires_grad_(False)
        self.bert.pooler.dense.bias.requires_grad_(False)
        self.bert = BertModelWarper(bert_model=self.bert)


        self.feat_map = nn.Linear(self.bert.config.hidden_size, self.hidden_dim, bias=True)
        nn.init.constant_(self.feat_map.bias.data, 0)
        nn.init.xavier_uniform_(self.feat_map.weight.data)
       	
        # sgg 
        if self.do_sgg:
            if self.sgg_mode != 'full':
                self.rln_text_proj = nn.Linear(self.bert.config.hidden_size, self.hidden_dim, bias=True)
            else:
                self.rln_text_proj = None

        # special tokens
        self.specical_tokens = self.tokenizer.convert_tokens_to_ids(["[CLS]", "[SEP]", ".", "?"])

        # prepare input projection layers
        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.num_channels)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[_]
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                )
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                )
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            assert two_stage_type == "no", "two_stage_type should be no if num_feature_levels=1 !!!"
            self.input_proj = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(backbone.num_channels[-1], hidden_dim, kernel_size=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                ]
            )

        self.backbone = backbone
        self.aux_loss = aux_loss
        self.box_pred_damping = box_pred_damping = None

        self.iter_update = iter_update
        assert iter_update, "Why not iter_update?"

        # prepare pred layers
        self.dec_pred_bbox_embed_share = dec_pred_bbox_embed_share
        # prepare class & box embed
        _class_embed = ContrastiveEmbed(max_text_len=self.max_text_len) # 2048


        _bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        nn.init.constant_(_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(_bbox_embed.layers[-1].bias.data, 0)

        if dec_pred_bbox_embed_share:
            box_embed_layerlist = [_bbox_embed for i in range(transformer.num_decoder_layers)]
        else:
            box_embed_layerlist = [
                copy.deepcopy(_bbox_embed) for i in range(transformer.num_decoder_layers)
            ]
        class_embed_layerlist = [_class_embed for i in range(transformer.num_decoder_layers)]
        self.bbox_embed = nn.ModuleList(box_embed_layerlist)
        self.class_embed = nn.ModuleList(class_embed_layerlist)
        self.transformer.decoder.bbox_embed = self.bbox_embed
        self.transformer.decoder.class_embed = self.class_embed

        if self.do_sgg:
            self.num_rln_queries = num_rln_queries
            self.rln_embed = nn.Embedding(self.num_rln_queries, self.hidden_dim*2)
            self.transformer.decoder.rln_embed = self.rln_embed 

            extra_dim = 0 #if not self.rln_add_coords else self.hidden_dim
            input_dim = self.hidden_dim*3 + extra_dim

            if self.sgg_mode == 'full':
                self.rln_proj = MLP(input_dim, 2048, self.hidden_dim, 2) # 2048->1024
                self.rln_classifier = nn.Linear(self.hidden_dim, num_rln_cat)

                self.rln_freq_bias = FrequencyBias(rln_freq_bias) if rln_freq_bias else None
                num_obj_cat = int(rln_freq_bias['pred_dist'].shape[0]) if rln_freq_bias else 0
                self.rln_bias_adapter = RelationBiasAdapter(
                    self.hidden_dim,
                    num_rln_cat,
                    num_obj_classes=num_obj_cat,
                    use_pair_embedding=rln_bias_adapter_use_pair_embedding,
                    pair_embed_dim=rln_bias_adapter_pair_embed_dim,
                    adapter_hidden_dim=rln_bias_adapter_hidden_dim,
                    adapter_layers=rln_bias_adapter_layers,
                    residual_scale=rln_bias_adapter_scale,
                    residual_clamp=rln_bias_adapter_clamp,
                    target_predicates=rln_bias_adapter_target_predicates,
                    preserve_head_predicates=rln_bias_adapter_preserve_head_predicates,
                    confusion_coarse_predicates=rln_bias_adapter_confusion_coarse_predicates,
                    confusion_fine_predicates=rln_bias_adapter_confusion_fine_predicates,
                    confusion_group=rln_bias_adapter_confusion_group,
                ) if rln_bias_adapter_enabled else None
                if rln_freq_bias:
                    nn.init.constant_(self.rln_classifier.bias, 0.)
                elif focal_loss_for_edges:
                    prior_prob = 0.1
                    bias_value = -math.log((1 - prior_prob) / prior_prob)

                    self.rln_classifier.weight.data.fill_(0.) 
                    nn.init.constant_(self.rln_classifier.bias, bias_value)

            else:
                self.rln_proj = MLP(input_dim, 2048, self.hidden_dim, 2)
                self.rln_classifier = None 
                self.rln_bias_adapter = None
        else:
            self.rln_proj = None
            self.rln_classifier = None 
            self.rln_bias_adapter = None

        # two stage
        self.two_stage_type = two_stage_type
        assert two_stage_type in ["no", "standard"], "unknown param {} of two_stage_type".format(
            two_stage_type
        )
        if two_stage_type != "no":
            if two_stage_bbox_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_bbox_embed = _bbox_embed
            else:
                self.transformer.enc_out_bbox_embed = copy.deepcopy(_bbox_embed)

            if two_stage_class_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_class_embed = _class_embed
            else:
                self.transformer.enc_out_class_embed = copy.deepcopy(_class_embed)

            self.refpoint_embed = None

        self._reset_parameters()

    def _reset_parameters(self):
        # init input_proj
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

    def init_ref_points(self, use_num_queries):
        self.refpoint_embed = nn.Embedding(use_num_queries, self.query_dim)


    def encode_captions(self, captions, device, encode_relation=False):
        text_dict = {
            "encoded_text": [], #encoded_text,  # bs, 195, d_model
            "text_token_mask": [], #text_token_mask,  # bs, 195
            "position_ids": [], #position_ids,  # bs, 195
            "text_self_attention_masks": [], #text_self_attention_masks,  # bs, 195,195
            "input_ids": []
        }
        cap_len = [len(e[:-1].split('.')) for e in captions]
        captions = [e[:-1].split('.') for e in captions]

        for ii in range((max(cap_len) + MAX_WORDS_LEN-1) // MAX_WORDS_LEN):
            sub_captions = [e[ii*MAX_WORDS_LEN: (ii+1)*MAX_WORDS_LEN] for e in captions]
            sub_captions = [('. '.join(e) + '. ') for e in sub_captions]
            
            # encoder texts
            tokenized = self.tokenizer(sub_captions, padding="longest", return_tensors="pt").to(
                device
            )

            (
                text_self_attention_masks,
                position_ids,
                cate_to_token_mask_list,
            ) = generate_masks_with_special_tokens_and_transfer_map(
                tokenized, self.specical_tokens, self.tokenizer
            )

            if text_self_attention_masks.shape[1] > self.max_text_len:
                print("Warning: text_self_attention_masks.shape[1]:{} > max_text_len:{}".format(
                      text_self_attention_masks.shape[1], self.max_text_len))

                text_self_attention_masks = text_self_attention_masks[
                    :, : self.max_text_len, : self.max_text_len
                ]
                position_ids = position_ids[:, : self.max_text_len]
                tokenized["input_ids"] = tokenized["input_ids"][:, : self.max_text_len]
                tokenized["attention_mask"] = tokenized["attention_mask"][:, : self.max_text_len]
                tokenized["token_type_ids"] = tokenized["token_type_ids"][:, : self.max_text_len]

            # extract text embeddings
            if self.sub_sentence_present:
                tokenized_for_encoder = {k: v for k, v in tokenized.items() if k != "attention_mask"}
                tokenized_for_encoder["attention_mask"] = text_self_attention_masks
                tokenized_for_encoder["position_ids"] = position_ids
            else:
                tokenized_for_encoder = tokenized

            bert_output = self.bert(**tokenized_for_encoder)  # bs, 195, 768

            if encode_relation:
                assert self.rln_text_proj is not None, "rln_text_proj cannot be None !"
                encoded_text = self.rln_text_proj(bert_output["last_hidden_state"])  # bs, 195, d_model
            else:
                encoded_text = self.feat_map(bert_output["last_hidden_state"])  # bs, 195, d_model


            text_token_mask = tokenized.attention_mask.bool()  # bs, 195
            # text_token_mask: True for nomask, False for mask
            # text_self_attention_masks: True for nomask, False for mask

            if encoded_text.shape[1] > self.max_text_len:
                print("Warning: encoded_text.shape[1]:{} > max_text_len:{}".format(encoded_text.shape[1],
                        self.max_text_len))
                encoded_text = encoded_text[:, : self.max_text_len, :]
                text_token_mask = text_token_mask[:, : self.max_text_len]
                position_ids = position_ids[:, : self.max_text_len]
                text_self_attention_masks = text_self_attention_masks[
                    :, : self.max_text_len, : self.max_text_len
                ]

            text_dict['encoded_text'].append(encoded_text)
            text_dict['text_token_mask'].append(text_token_mask)
            text_dict['position_ids'].append(position_ids)
            text_dict['text_self_attention_masks'].append(text_self_attention_masks)
            text_dict['input_ids'].append(tokenized.input_ids)

        text_dict['encoded_text'] = torch.cat(text_dict['encoded_text'], 1)
        text_dict['text_token_mask'] = torch.cat(text_dict['text_token_mask'], 1)
        text_dict['position_ids'] = torch.cat(text_dict['position_ids'], 1)
        text_dict['input_ids'] = torch.cat(text_dict['input_ids'], 1)
        attn_mask = torch.zeros((text_dict['encoded_text'].shape[0], 
                                 text_dict['encoded_text'].shape[1],
                                 text_dict['encoded_text'].shape[1]), 
                                 device=device, dtype=torch.bool)

        last_idx = 0
        for ii, mask in enumerate(text_dict['text_self_attention_masks']):
            attn_mask[:, last_idx: last_idx + mask.shape[1], last_idx: last_idx+mask.shape[1]] = \
                    mask
            last_idx += mask.shape[1]

        text_dict['text_self_attention_masks'] = attn_mask
        return text_dict


    def forward(self, samples: NestedTensor, targets: List = None, **kw):
        """The forward expects a NestedTensor, which consists of:
           - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
           - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

        It returns a dict with the following elements:
           - "pred_logits": the classification logits (including no-object) for all queries.
                            Shape= [batch_size x num_queries x num_classes]
           - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                           (center_x, center_y, width, height). These values are normalized in [0, 1],
                           relative to the size of each individual image (disregarding possible padding).
                           See PostProcess for information on how to retrieve the unnormalized bounding box.
           - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                            dictionnaries containing the two above keys for each decoder layer.
        """
        if targets is None:
            captions = kw["captions"]
            rel_captions = kw['rel_captions'] if 'rel_captions' in kw else []
        else:
            captions = [t["caption"] for t in targets]
            rel_captions = [t['rel_caption'] for t in targets] if 'rel_caption' \
                            in targets[0] else [] 


        # text features
        text_dict = self.encode_captions(captions, samples.device, encode_relation=False)

        if self.do_sgg and len(rel_captions) == 0 and self.sgg_mode != 'full':
            raise Exception("rel_captions cannot be None !")

        rel_text_dict = None 
        if self.do_sgg and self.sgg_mode != 'full':
            rel_text_dict = self.encode_captions(rel_captions, samples.device, encode_relation=True)

        concat_rel_text =  True #if os.environ.get("DEBUG") == '1' else True 
        if rel_text_dict is not None and concat_rel_text:
            sep_len = (text_dict['encoded_text'].shape[1], rel_text_dict['encoded_text'].shape[1])

            for k in text_dict.keys():
                if k != 'text_self_attention_masks':
                    text_dict[k] = torch.cat((text_dict[k], rel_text_dict[k]), 1)

            attn_mask = torch.zeros((text_dict['encoded_text'].shape[0], 
                                 text_dict['encoded_text'].shape[1],
                                 text_dict['encoded_text'].shape[1]), 
                                 device=samples.device, dtype=torch.bool)
            attn_mask[:, :sep_len[0], :sep_len[0]] = text_dict['text_self_attention_masks']
            attn_mask[:, sep_len[0]:, sep_len[0]:] = rel_text_dict['text_self_attention_masks']
            text_dict['text_self_attention_masks'] = attn_mask

        # visual features
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        features, poss = self.backbone(samples)

        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)
            assert mask is not None
            backbone_feature = None 


        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = samples.mask
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                poss.append(pos_l)

        # dn part 
        use_dn = self.dn_number > 0 and targets is not None 
        if use_dn:
            input_query_label, input_query_bbox, attn_mask, dn_meta =\
                prepare_for_cdn(dn_args=(targets, self.dn_number, self.dn_label_noise_ratio, self.dn_box_noise_scale),
                                training=self.training,num_queries=self.num_queries,num_classes=self.num_classes,
                                hidden_dim=self.hidden_dim, label_enc=self.label_enc)
        else:
            #assert targets is None
            input_query_bbox = input_query_label = attn_mask = dn_meta = None        


        hs, hs_rln, reference, hs_enc, ref_enc, init_box_proposal = self.transformer(
            srcs, masks, input_query_bbox, poss, 
            input_query_label, attn_mask, text_dict,
        )

        # split via sep_len
        if rel_text_dict is not None and concat_rel_text:
            rel_text_dict = {}
            for k in text_dict.keys():
                if k != 'text_self_attention_masks' and k != 'sep_len':
                    tmp = text_dict[k].split(sep_len, 1)
                    text_dict[k] = tmp[0]
                    rel_text_dict[k] = tmp[1]

            rel_text_dict['text_self_attention_masks'] = text_dict['text_self_attention_masks'][:, sep_len[0]:, sep_len[0]:]
            text_dict['text_self_attention_masks'] = text_dict['text_self_attention_masks'][:, :sep_len[0], :sep_len[0]]


        # deformable-detr-like anchor update
        outputs_coord_list = []
        for dec_lid, (layer_ref_sig, layer_bbox_embed, layer_hs) in enumerate(
            zip(reference[:-1], self.bbox_embed, hs)
        ):
            layer_delta_unsig = layer_bbox_embed(layer_hs)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
            layer_outputs_unsig = layer_outputs_unsig.sigmoid()
            outputs_coord_list.append(layer_outputs_unsig)
        outputs_coord_list = torch.stack(outputs_coord_list)

        # output
        outputs_class = torch.stack(
            [
                layer_cls_embed(layer_hs, text_dict)
                for layer_cls_embed, layer_hs in zip(self.class_embed, hs)
            ]
        )
        if self.dn_number > 0 and dn_meta is not None:
            hs_obj = [e[:, dn_meta['pad_size']:, :] for e in hs]
            outputs_class, outputs_coord_list = dn_post_process( \
                            outputs_class, outputs_coord_list,
                            dn_meta, self.aux_loss, self._set_aux_loss)
        else:
            hs_obj = hs


        out = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord_list[-1]}

        # for intermediate outputs
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(outputs_class, outputs_coord_list)


        # for encoder output
        if hs_enc is not None:
            # prepare intermediate outputs
            interm_coord = ref_enc[-1]
            interm_class = self.transformer.enc_out_class_embed(hs_enc[-1], text_dict)
            out['interm_outputs'] = {'pred_logits': interm_class, 'pred_boxes': interm_coord }
            out['interm_outputs_for_matching_pre'] = {'pred_logits': interm_class, 'pred_boxes': init_box_proposal, 
                                                      }

        if dn_meta is not None:
            out['dn_meta'] = dn_meta

        out['input_ids'] = text_dict['input_ids'] #tokenized['input_ids']
        if self.do_sgg:
            out['hs_rln'] = hs_rln[-1]
            out['hs_obj'] = hs_obj[-1]
            out['rel_text_dict'] = rel_text_dict

            if 'interm_outputs' in out:
                out['interm_outputs']['hs_obj'] = hs_obj[-1]
                out['interm_outputs']['hs_rln'] = hs_rln[-1]

            if self.aux_loss:
                for idx, item in enumerate(out['aux_outputs']):
                    item['hs_obj'] = hs_obj[idx]
                    item['hs_rln'] = hs_rln[idx]

        
        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [
            {"pred_logits": a, "pred_boxes": b}
            for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
        ]


class PostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, num_select=100, nms_iou_threshold=-1, 
                 do_sgg=False, relation_thresh=0.5,
                 test_overlap=False, use_gt_box=False,
                 **kwargs
                 ) -> None:
        super().__init__()
        self.num_select = num_select
        self.nms_iou_threshold = nms_iou_threshold
        self.do_sgg = do_sgg
        self.relation_thresh = relation_thresh
        self.test_overlap = test_overlap
        self.use_gt_box = use_gt_box 
        self.rln_proj = kwargs.get("rln_proj", None)
        self.detections_per_img = kwargs.get("detections_per_img", 100)
        self.score_threshold = kwargs.get("score_threshold", 0)
        self.temperature = kwargs.get("temperature", 1)

        self.rln_classifier = kwargs.get("rln_classifier", None)
        self.rln_freq_bias = kwargs.get("rln_freq_bias", None)
        self.rln_bias_adapter = kwargs.get("rln_bias_adapter", None)

        #
        self.use_text_labels = kwargs.get("use_text_labels", False)
        self.tokenizer = kwargs.get("tokenizer", None)
        self.name2classes = kwargs.get("name2classes", None)
        self.name2predicates = kwargs.get("name2predicates", None)
        self.max_text_len = kwargs.get("max_text_len", 2048)
        self.matcher = kwargs.get("matcher", None)

        if self.use_text_labels:
            assert self.tokenizer is not None, " tokenzier should not be None when use text labels !"
            self.text_threshold = 1e-3
            self._positive_map = None

        # ==================== TDA: Object Classification ====================
        self.tda_obj_enabled = False
        self.tda_obj_logit_space = False
        self.tda_obj_mult_prob = False
        self.tda_obj_mult_clamp = 0.5
        self.tda_obj_pos_cache = {}
        self.tda_obj_neg_cache = {}
        self.tda_obj_pos_alpha = 1.0
        self.tda_obj_pos_beta = 5.0
        self.tda_obj_pos_shot_capacity = 5
        self.tda_obj_neg_alpha = 0.1
        self.tda_obj_neg_beta = 1.0
        self.tda_obj_neg_shot_capacity = 3
        self.tda_obj_neg_entropy_lower = 0.2
        self.tda_obj_neg_entropy_upper = 0.5
        self.tda_obj_neg_mask_lower = 0.03
        self.tda_obj_neg_mask_upper = 1.0
        self.tda_obj_score_threshold = 0.3

        # ==================== TDA: Relation Classification ====================
        self.tda_rln_enabled = False
        self.tda_rln_pos_cache = {}
        self.tda_rln_neg_cache = {}
        self.tda_rln_pos_alpha = 1.0
        self.tda_rln_pos_beta = 5.0
        self.tda_rln_pos_shot_capacity = 5
        self.tda_rln_neg_alpha = 0.1
        self.tda_rln_neg_beta = 1.0
        self.tda_rln_neg_shot_capacity = 3
        self.tda_rln_neg_entropy_lower = 0.2
        self.tda_rln_neg_entropy_upper = 0.5
        self.tda_rln_neg_mask_lower = 0.03
        self.tda_rln_neg_mask_upper = 1.0
        self.tda_rln_score_threshold = 0.3
        self.tda_rln_neg_clamp = False
        self.tda_rln_neg_clamp_value = 0.25
        self.tda_rln_conf_weight = False
        self.tda_rln_conf_gamma = 1.0
        self.tda_rln_conf_weight_pos = True
        self.tda_rln_conf_weight_neg = True
        self.tda_rln_triplet_rerank = False
        self.tda_rln_triplet_rerank_weight = 0.05
        self.tda_triplet_boundary_rerank = False
        self.tda_triplet_obj_score_gamma = 1.0
        self.tda_triplet_boundary_keep_top = 0
        self.tda_triplet_boundary_max_rank = 100
        self.tda_triplet_boundary_mix = 1.0
        self.tda_pair_rescue_boost = False
        self.tda_pair_rescue_alpha = 0.0
        self.tda_pair_rescue_min_rel_score = 0.0
        self.tda_pair_rescue_keep_top = 45
        self.tda_pair_rescue_max_rank = 100
        self.tda_predicate_confusion_calib = False
        self.tda_generic_predicates = "on,of,has,wearing"
        self.tda_generic_suppress = 0.0
        self.tda_generic_margin_max = 0.05
        self.tda_generic_boundary_only = True
        self.tda_generic_keep_top = 45
        self.tda_generic_max_rank = 100
        self.tda_freq_bias_scale = 1.0
        self.tda_bias_subtract_enabled = False
        self.tda_bias_subtract_alpha = 0.0
        self.tda_bias_subtract_predicates = "on,of,has,wearing"
        self.tda_bias_subtract_candidate_predicates = ""
        self.tda_bias_subtract_margin_max = 0.05
        self.tda_bias_subtract_keep_top = 45
        self.tda_bias_subtract_max_rank = 100
        self.tda_bias_subtract_context = "any"
        self.tda_tde_adaptive_enabled = False
        self.tda_tde_counterfactual_type = "zero"
        self.tda_tde_lambda_max = 0.0
        self.tda_tde_delta_clamp = 0.1
        self.tda_tde_entropy_low = 0.35
        self.tda_tde_entropy_high = 0.8
        self.tda_tde_margin_low = 0.02
        self.tda_tde_margin_high = 0.12
        self.tda_tde_disagree_bonus = 0.0
        self.tda_tde_sensitivity_low = 0.02
        self.tda_tde_sensitivity_high = 0.2
        self.tda_tde_lambda_min_apply = 0.0
        self.tda_tde_disagree_only = False
        self.tda_tde_sensitivity_max = 0.0
        self.tda_tde_keep_top = 0
        self.tda_tde_max_rank = 0
        self.tda_tde_predicate_mask = "all"

        # ==================== TDA: Stats Collection ====================
        self.tda_collect_stats = False
        self._init_tda_stats()

        # ==================== TDA: Diagnostic Tracking ====================
        self.tda_diagnostic = False
        self._init_tda_diag()

    def get_positive_map(self, max_text_len=2048, cat_list=None):
        if self._positive_map is not None:
            return self._positive_map

        if cat_list is None:
            assert self.name2classes is not None, "self.name2classes should not be None!"
            cat_list = [e for e in self.name2classes.keys()]
            use_name2class = True
        else:
            use_name2class = False 

        captions, cat2tokenspan = build_captions_and_token_span(cat_list, True)
        tokenspanlist = [cat2tokenspan[cat] for cat in cat_list]
        positive_map = create_positive_map_from_span(
                    self.tokenizer(captions), tokenspanlist, max_text_len)  # N, dim. normed            
        
        if use_name2class:
            max_label = max(self.name2classes.values()) + 1
            new_pos_map = torch.zeros((max_label, positive_map.shape[1]))
            for ii, (name, label) in enumerate(self.name2classes.items()):
                new_pos_map[label] = positive_map[ii]
        else:
            new_pos_map = positive_map

        self._positive_map = new_pos_map        
        return self._positive_map

    
    def _init_tda_stats(self):
        from .utils import TDAOnlineStats
        self._tda_obj_stats = {
            'entropies': TDAOnlineStats(hist_min=0.0, hist_max=1.0),
            'scores': TDAOnlineStats(hist_min=0.0, hist_max=1.0),
            'affinities_pos': TDAOnlineStats(hist_min=-1.0, hist_max=1.0),
            'affinities_neg': TDAOnlineStats(hist_min=-1.0, hist_max=1.0),
        }
        self._tda_rln_stats = {
            'entropies': TDAOnlineStats(hist_min=0.0, hist_max=1.0),
            'scores': TDAOnlineStats(hist_min=0.0, hist_max=1.0),
            'affinities_pos': TDAOnlineStats(hist_min=-1.0, hist_max=1.0),
            'affinities_neg': TDAOnlineStats(hist_min=-1.0, hist_max=1.0),
        }

    def get_tda_stats(self):
        """수집된 TDA 온라인 통계를 반환하고 내부 버퍼를 초기화한다."""
        stats = {
            'obj': {k: v.get_summary() for k, v in self._tda_obj_stats.items()},
            'rln': {k: v.get_summary() for k, v in self._tda_rln_stats.items()},
        }
        self._init_tda_stats()
        return stats

    def _init_tda_diag(self):
        self._tda_diag = {
            'img_count': 0,
            'obj_total_queries': 0,
            'obj_topk_changed': 0,
            'obj_top1_changed': 0,
            'obj_max_adj_pos': 0.0,
            'obj_max_adj_neg': 0.0,
            'obj_mean_adj_pos': 0.0,
            'obj_mean_adj_neg': 0.0,
            'obj_adj_pos_count': 0,
            'obj_adj_neg_count': 0,
            'obj_cache_pos_sizes': [],
            'obj_cache_neg_sizes': [],
            'obj_num_classes': 0,
            'obj_topk_adj_sum': 0.0,
            'obj_topk_adj_max': 0.0,
            'obj_topk_adj_count': 0,
            'obj_topk_adj_large': 0,
            'rln_total_pairs': 0,
            'rln_top1_changed': 0,
            'rln_max_adj_pos': 0.0,
            'rln_max_adj_neg': 0.0,
            'rln_mean_adj_pos': 0.0,
            'rln_mean_adj_neg': 0.0,
            'rln_adj_pos_count': 0,
            'rln_adj_neg_count': 0,
            'rln_cache_pos_sizes': [],
            'rln_cache_neg_sizes': [],
            'rln_num_classes': 0,
            'rln_top50_adj_sum': 0.0,
            'rln_top50_adj_max': 0.0,
            'rln_top50_adj_count': 0,
            'rln_top50_adj_large': 0,
            'tde_adaptive_pairs_total': 0,
            'tde_applied_total': 0,
            'tde_lambda_sum': 0.0,
            'tde_top1_changed': 0,
            'tde_on_to_parked_top1_changes': 0,
            'tde_parked_to_on_top1_changes': 0,
            'tde_rank_window_applied': 0,
            'tde_sensitivity_sum': 0.0,
            'tde_sensitivity_count': 0,
            'tde_disagree_total': 0,
            'deep_total_images': 0,
            'deep_img_count': 0,
            'deep_top50_images': 0,
            'deep_top50_overlap_sum': 0.0,
            'deep_top50_new_sum': 0.0,
            'deep_top50_removed_sum': 0.0,
            'deep_same_pair_pred_changed_sum': 0.0,
            'deep_score_delta_sum': 0.0,
            'deep_score_delta_max': 0.0,
            'deep_score_delta_count': 0,
            'deep_rank_delta_sum': 0.0,
            'deep_rank_delta_max': 0.0,
            'deep_rank_delta_count': 0,
            'deep_splits': {
                'first25': {'images': 0, 'overlap_sum': 0.0, 'new_sum': 0.0, 'removed_sum': 0.0,
                            'same_pair_pred_changed_sum': 0.0, 'score_delta_sum': 0.0,
                            'score_delta_count': 0, 'rank_delta_sum': 0.0, 'rank_delta_count': 0,
                            'rln_top1_changed': 0, 'rln_pairs': 0},
                'middle50': {'images': 0, 'overlap_sum': 0.0, 'new_sum': 0.0, 'removed_sum': 0.0,
                             'same_pair_pred_changed_sum': 0.0, 'score_delta_sum': 0.0,
                             'score_delta_count': 0, 'rank_delta_sum': 0.0, 'rank_delta_count': 0,
                             'rln_top1_changed': 0, 'rln_pairs': 0},
                'last25': {'images': 0, 'overlap_sum': 0.0, 'new_sum': 0.0, 'removed_sum': 0.0,
                           'same_pair_pred_changed_sum': 0.0, 'score_delta_sum': 0.0,
                           'score_delta_count': 0, 'rank_delta_sum': 0.0, 'rank_delta_count': 0,
                           'rln_top1_changed': 0, 'rln_pairs': 0},
            },
            'prob_scale_before': [],
            'prob_scale_after': [],
        }

    @staticmethod
    def _tda_cache_summary(cache, total_classes=0):
        n_entries = sum(len(v) for v in cache.values())
        n_classes = len(cache)
        max_entries = max((len(v) for v in cache.values()), default=0)
        avg_entries = float(n_entries / n_classes) if n_classes else 0.0
        coverage = float(n_classes / total_classes) if total_classes else 0.0
        return {
            'entries': n_entries,
            'classes': n_classes,
            'avg_entries_per_class': avg_entries,
            'max_entries_per_class': max_entries,
            'coverage': coverage,
        }

    def get_tda_diag(self):
        diag = dict(self._tda_diag)
        diag['obj_cache_pos_sizes'] = list(diag['obj_cache_pos_sizes'])
        diag['obj_cache_neg_sizes'] = list(diag['obj_cache_neg_sizes'])
        diag['rln_cache_pos_sizes'] = list(diag['rln_cache_pos_sizes'])
        diag['rln_cache_neg_sizes'] = list(diag['rln_cache_neg_sizes'])
        diag['prob_scale_before'] = list(diag['prob_scale_before'])
        diag['prob_scale_after'] = list(diag['prob_scale_after'])
        diag['deep_splits'] = {
            k: dict(v) for k, v in diag.get('deep_splits', {}).items()
        }
        diag['obj_pos_cache_summary'] = self._tda_cache_summary(
            self.tda_obj_pos_cache, diag.get('obj_num_classes', 0))
        diag['obj_neg_cache_summary'] = self._tda_cache_summary(
            self.tda_obj_neg_cache, diag.get('obj_num_classes', 0))
        diag['rln_pos_cache_summary'] = self._tda_cache_summary(
            self.tda_rln_pos_cache, diag.get('rln_num_classes', 0))
        diag['rln_neg_cache_summary'] = self._tda_cache_summary(
            self.tda_rln_neg_cache, diag.get('rln_num_classes', 0))
        self._init_tda_diag()
        return diag

    def __repr__(self):
        return f"{self.__class__.__name__}(num_select={self.num_select},\n\t  nms_iou_threshold={self.nms_iou_threshold}, \n\t score_threshold={self.score_threshold},\n\t detections_per_img={self.detections_per_img},\n\t do_sgg={self.do_sgg},  relation_thresh={self.relation_thresh}, \n\t test_overlap={self.test_overlap}, \n\t use_gt_box={self.use_gt_box}, \n\t use_text_labels={self.use_text_labels}, \n\t max_text_len={self.max_text_len})"


    @torch.no_grad()
    def forward(self, outputs, target_sizes, not_to_xyxy=False, test=False, cat_list=None, gt_dicts=None):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        num_select = self.num_select
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']
        device = out_logits.device

        fake_predcls = False 
        if gt_dicts is not None:
            fake_predcls = True 
            assert outputs['hs_obj'].shape[0] == 1 and len(gt_dicts), 'predcls only supports batch_size=1 !'


        if self.do_sgg:
            obj_token = outputs['hs_obj']
            rln_token = outputs['hs_rln']


        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()
        batch_size = out_logits.shape[0]
        if self.use_text_labels:
            pos_maps = self.get_positive_map(self.max_text_len, cat_list).to(prob.device)
            prob_to_label = prob @ pos_maps.T # torch.Size([1, 900, 151])
            prob =  prob_to_label

            # ==================== TDA: Object Classification Logit 보정 ====================
            if self.tda_obj_enabled:
                num_cat_tda = prob.shape[2]
                _collect = self.tda_collect_stats
                _diag = self.tda_diagnostic
                obj_diag_adjustments = [None] * batch_size
                if _diag:
                    self._tda_diag['obj_num_classes'] = max(
                        self._tda_diag['obj_num_classes'], int(num_cat_tda))

                for bid in range(batch_size):
                    obj_features = outputs['hs_obj'][bid]
                    obj_prob = prob[bid]

                    if _diag:
                        pre_tda_topk = prob[bid].view(-1).topk(num_select)[1]
                        pre_tda_top1 = prob[bid].argmax(dim=-1)
                        pre_tda_max = prob[bid].max().item()
                        self._tda_diag['img_count'] += 1
                        self._tda_diag['obj_total_queries'] += prob[bid].shape[0]
                        n_pos_entries = sum(len(v) for v in self.tda_obj_pos_cache.values())
                        n_neg_entries = sum(len(v) for v in self.tda_obj_neg_cache.values())
                        self._tda_diag['obj_cache_pos_sizes'].append(n_pos_entries)
                        self._tda_diag['obj_cache_neg_sizes'].append(n_neg_entries)

                    # TDA: L2 normalize features
                    obj_features_norm = obj_features / (obj_features.norm(dim=-1, keepdim=True) + 1e-8)

                    # TDA Step 1: 기존 캐시로 현재 이미지의 logit 보정
                    pos_cache_logits = tda_compute_cache_logits(
                        obj_features_norm, self.tda_obj_pos_cache,
                        self.tda_obj_pos_alpha, self.tda_obj_pos_beta, num_cat_tda,
                        affinity_collector=self._tda_obj_stats['affinities_pos'] if _collect else None)
                    neg_cache_logits = tda_compute_cache_logits(
                        obj_features_norm, self.tda_obj_neg_cache,
                        self.tda_obj_neg_alpha, self.tda_obj_neg_beta, num_cat_tda,
                        neg_mask_thresholds=(self.tda_obj_neg_mask_lower, self.tda_obj_neg_mask_upper),
                        affinity_collector=self._tda_obj_stats['affinities_neg'] if _collect else None)

                    if _diag and pos_cache_logits is not None:
                        mag = pos_cache_logits.abs().max().item()
                        self._tda_diag['obj_max_adj_pos'] = max(self._tda_diag['obj_max_adj_pos'], mag)
                        self._tda_diag['obj_mean_adj_pos'] += pos_cache_logits.abs().mean().item()
                        self._tda_diag['obj_adj_pos_count'] += 1
                    if _diag and neg_cache_logits is not None:
                        mag = neg_cache_logits.abs().max().item()
                        self._tda_diag['obj_max_adj_neg'] = max(self._tda_diag['obj_max_adj_neg'], mag)
                        self._tda_diag['obj_mean_adj_neg'] += neg_cache_logits.abs().mean().item()
                        self._tda_diag['obj_adj_neg_count'] += 1

                    if _diag:
                        total_adjustment = torch.zeros_like(prob[bid])
                        if pos_cache_logits is not None:
                            total_adjustment = total_adjustment + pos_cache_logits
                        if neg_cache_logits is not None:
                            total_adjustment = total_adjustment - neg_cache_logits
                        obj_diag_adjustments[bid] = total_adjustment.detach().abs()

                    if self.tda_obj_logit_space:
                        # 방법 A: log-odds에 가산 후 sigmoid
                        eps = 1e-6
                        p = prob[bid].clamp(eps, 1.0 - eps)
                        obj_logits = torch.log(p / (1.0 - p))
                        if pos_cache_logits is not None:
                            obj_logits = obj_logits + pos_cache_logits
                        if neg_cache_logits is not None:
                            obj_logits = obj_logits - neg_cache_logits
                        prob[bid] = torch.sigmoid(obj_logits)
                    elif self.tda_obj_mult_prob and (
                            pos_cache_logits is not None or neg_cache_logits is not None):
                        # 방법 B: p' = p * (1 + clamp(pos - neg, -c, c)) (원소별, 계획서 residual_mult)
                        c = max(float(self.tda_obj_mult_clamp), 1e-6)
                        delta = torch.zeros_like(prob[bid])
                        if pos_cache_logits is not None:
                            delta = delta + pos_cache_logits
                        if neg_cache_logits is not None:
                            delta = delta - neg_cache_logits
                        scale = 1.0 + delta.clamp(-c, c)
                        prob[bid] = (prob[bid] * scale).clamp(0.0, 1.0)
                    else:
                        if pos_cache_logits is not None:
                            prob[bid] = prob[bid] + pos_cache_logits
                        if neg_cache_logits is not None:
                            prob[bid] = prob[bid] - neg_cache_logits

                    if _diag:
                        post_tda_topk = prob[bid].view(-1).topk(num_select)[1]
                        post_tda_top1 = prob[bid].argmax(dim=-1)
                        post_tda_max = prob[bid].max().item()
                        self._tda_diag['obj_top1_changed'] += (pre_tda_top1 != post_tda_top1).sum().item()
                        self._tda_diag['obj_topk_changed'] += (pre_tda_topk != post_tda_topk).sum().item()
                        self._tda_diag['prob_scale_before'].append(pre_tda_max)
                        self._tda_diag['prob_scale_after'].append(post_tda_max)

                    # TDA Step 2: 현재 이미지의 high-confidence detection을 캐시에 추가
                    obj_scores_max, obj_preds = obj_prob.max(dim=-1)

                    for qid in range(obj_features.shape[0]):
                        score = obj_scores_max[qid].item()
                        pred_class = obj_preds[qid].item()

                        if score < self.tda_obj_score_threshold:
                            continue
                        if pred_class == 0:
                            continue

                        feat = obj_features_norm[qid].unsqueeze(0)
                        det_prob = obj_prob[qid]
                        entropy = -(det_prob * torch.log(det_prob + 1e-8)).sum()
                        max_entropy = math.log(num_cat_tda)
                        prop_entropy = float(entropy / max_entropy)
                        loss_val = float(entropy)

                        if _collect:
                            self._tda_obj_stats['entropies'].update_single(prop_entropy)
                            self._tda_obj_stats['scores'].update_single(score)

                        # TDA: Positive cache 업데이트
                        tda_update_cache(
                            self.tda_obj_pos_cache, pred_class,
                            feat, loss_val, self.tda_obj_pos_shot_capacity)

                        # TDA: Negative cache 업데이트 (중간 entropy 영역)
                        if self.tda_obj_neg_entropy_lower < prop_entropy < self.tda_obj_neg_entropy_upper:
                            prob_map = det_prob.unsqueeze(0)
                            tda_update_cache(
                                self.tda_obj_neg_cache, pred_class,
                                feat, loss_val, self.tda_obj_neg_shot_capacity,
                                prob_map=prob_map)
            # ==================== TDA: Object Classification End ====================

            num_cat = prob.shape[2]
            topk_values, topk_indexes = torch.topk(prob.view(batch_size, -1), num_select, dim=1)
            scores = topk_values
            topk_boxes = topk_indexes // num_cat
            labels = topk_indexes % num_cat

            if self.tda_obj_enabled and self.tda_diagnostic:
                for bid in range(batch_size):
                    adj = obj_diag_adjustments[bid]
                    if adj is None:
                        continue
                    selected_adj = adj.view(-1).gather(0, topk_indexes[bid])
                    if selected_adj.numel() == 0:
                        continue
                    self._tda_diag['obj_topk_adj_sum'] += selected_adj.sum().item()
                    self._tda_diag['obj_topk_adj_max'] = max(
                        self._tda_diag['obj_topk_adj_max'], selected_adj.max().item())
                    self._tda_diag['obj_topk_adj_count'] += selected_adj.numel()
                    self._tda_diag['obj_topk_adj_large'] += (selected_adj > 1e-3).sum().item()

            out_bbox = torch.gather(out_bbox, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))
            boxes = out_bbox
            if self.do_sgg:
                dim = obj_token.shape[-1]
                obj_token = torch.gather(obj_token, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, dim))

            # prob_to_token -> prob_to_label
            """
            boxes = torch.zeros((batch_size, num_select, 4), device=prob.device)
            labels = torch.zeros((batch_size, num_select), dtype=torch.long)
            scores = torch.zeros((batch_size, num_select))
            if self.do_sgg:
                topk_obj_token = torch.zeros((batch_size, num_select, 
                                  obj_token.shape[-1]), device=obj_token.device)
            for bid in range(batch_size):
                tokenized = {'input_ids': outputs['input_ids'][bid]}
                sep_idx = [i for i in range(len(tokenized['input_ids'])) 
                              if tokenized['input_ids'][i] in [101, 102, 1012]]


                phrases = []
                for logit in prob[bid]:
                    max_idx = logit.argmax()
                    insert_idx = bisect.bisect_left(sep_idx, max_idx)
                    right_idx = sep_idx[insert_idx]
                    left_idx = sep_idx[insert_idx - 1]
                    phrases.append(get_phrases_from_posmap(logit > self.text_threshold, 
                                                           tokenized, self.tokenizer, 
                                                           left_idx, right_idx))
         
                score = prob[bid].max(-1)[0]
                # top-k 
                topk_score, idx = torch.topk(score, num_select, -1)
                topk_phrases = [phrases[e] for e in idx.cpu().tolist()]

                scores[bid] = topk_score
                boxes[bid] = out_bbox[bid][idx]
                labels[bid] = torch.as_tensor([self.name2classes[e] if e in self.name2classes else 0  for e in topk_phrases])
                if self.do_sgg:
                    topk_obj_token[bid] = obj_token[bid][idx]

            if self.do_sgg:
                obj_token = topk_obj_token
            """
        else:
            num_cat = prob.shape[2]
            topk_values, topk_indexes = torch.topk(prob.view(batch_size, -1), num_select, dim=1)
            scores = topk_values
            topk_boxes = topk_indexes // num_cat
            labels = topk_indexes % num_cat

            out_bbox = torch.gather(out_bbox, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))
            boxes = out_bbox
            if self.do_sgg:
                dim = obj_token.shape[-1]
                obj_token = torch.gather(obj_token, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, dim))

        # 
        if not_to_xyxy:
            pass
        else:
            boxes = box_ops.box_cxcywh_to_xyxy(boxes)


        if test:
            print("PostProcess test=True!")
            assert not not_to_xyxy
            boxes[:,:,2:] = boxes[:,:,2:] - boxes[:,:,:2]

        
        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        if fake_predcls:
            boxes = gt_dicts[0]['gt_boxes'].unsqueeze(0) 
            boxes = box_ops.box_cxcywh_to_xyxy(boxes)
            boxes = boxes * scale_fct[:, None, :]

            labels = gt_dicts[0]['gt_labels'].unsqueeze(0)
            scores = torch.ones_like(labels).float()

            src_ids, dst_ids = gt_dicts[0]['ids']
            tmp = [-1] * len(dst_ids)
            for src_, dst_ in zip(src_ids.tolist(), dst_ids.tolist()):
                tmp[dst_] = src_
            tmp = torch.as_tensor(tmp)
            obj_token = outputs['hs_obj'][:, tmp]


        # nms if required
        if self.nms_iou_threshold > 0:
            item_indices = [batched_nms(b, s, l, iou_threshold=self.nms_iou_threshold) for b,s,l in zip(boxes, scores, labels)]

            item_indices = [e[:self.detections_per_img] for e in item_indices]

            if self.do_sgg:
                results = [{'scores': s[i], 'labels': l[i], 
                           'boxes': b[i], 'obj_token': ot[i]} for s, l, b, ot, i in zip(
                               scores, labels, boxes, obj_token, item_indices)]
            else:
                results = [{'scores': s[i], 'labels': l[i], 'boxes': b[i]} for s, l, b, i in zip(scores, labels, boxes, item_indices)]
        else:
            
            if self.do_sgg:
                results = [{'scores': s[:self.detections_per_img], 
                            'labels': l[:self.detections_per_img], 
                            'boxes': b[:self.detections_per_img], 
                            'obj_token': ot[:self.detections_per_img]} for s, l, b, ot in zip(scores, labels, boxes, obj_token)]
            else:
                results = [{'scores': s[:self.detections_per_img], 
                            'labels': l[:self.detections_per_img], 
                            'boxes': b[:self.detections_per_img]} for s, l, b in zip(scores, labels, boxes)]

        if self.score_threshold > 0:
            def _score_filter(result, threshold):
                keep_idx = result['scores'] >  threshold
                for k in result.keys():
                    result[k] = result[k][keep_idx]

                return result 

            results = [_score_filter(res, self.score_threshold) for res in results]

        # sgg prediction
        if self.do_sgg:
            _ = [result.update({'rln_token': rln_token[batch_id]}) 
                    for batch_id, result in enumerate(results)]

            _ = [result.update({'scale_fct': scale_fct[batch_id]}) 
                    for batch_id, result in enumerate(results)]
                     

            # ==================== TDA: Relation TDA 파라미터 전달 ====================
            tda_rln_kwargs = {}
            if self.tda_rln_enabled:
                tda_rln_kwargs = {
                    'tda_rln_enabled': True,
                    'tda_rln_pos_cache': self.tda_rln_pos_cache,
                    'tda_rln_neg_cache': self.tda_rln_neg_cache,
                    'tda_rln_pos_alpha': self.tda_rln_pos_alpha,
                    'tda_rln_pos_beta': self.tda_rln_pos_beta,
                    'tda_rln_pos_shot_capacity': self.tda_rln_pos_shot_capacity,
                    'tda_rln_neg_alpha': self.tda_rln_neg_alpha,
                    'tda_rln_neg_beta': self.tda_rln_neg_beta,
                    'tda_rln_neg_shot_capacity': self.tda_rln_neg_shot_capacity,
                    'tda_rln_neg_entropy_lower': self.tda_rln_neg_entropy_lower,
                    'tda_rln_neg_entropy_upper': self.tda_rln_neg_entropy_upper,
                    'tda_rln_neg_mask_lower': self.tda_rln_neg_mask_lower,
                    'tda_rln_neg_mask_upper': self.tda_rln_neg_mask_upper,
                    'tda_rln_score_threshold': self.tda_rln_score_threshold,
                    'tda_rln_neg_clamp': self.tda_rln_neg_clamp,
                    'tda_rln_neg_clamp_value': self.tda_rln_neg_clamp_value,
                    'tda_rln_conf_weight': self.tda_rln_conf_weight,
                    'tda_rln_conf_gamma': self.tda_rln_conf_gamma,
                    'tda_rln_conf_weight_pos': self.tda_rln_conf_weight_pos,
                    'tda_rln_conf_weight_neg': self.tda_rln_conf_weight_neg,
                    'tda_rln_triplet_rerank': self.tda_rln_triplet_rerank,
                    'tda_rln_triplet_rerank_weight': self.tda_rln_triplet_rerank_weight,
                    'tda_triplet_boundary_rerank': self.tda_triplet_boundary_rerank,
                    'tda_triplet_obj_score_gamma': self.tda_triplet_obj_score_gamma,
                    'tda_triplet_boundary_keep_top': self.tda_triplet_boundary_keep_top,
                    'tda_triplet_boundary_max_rank': self.tda_triplet_boundary_max_rank,
                    'tda_triplet_boundary_mix': self.tda_triplet_boundary_mix,
                    'tda_pair_rescue_boost': self.tda_pair_rescue_boost,
                    'tda_pair_rescue_alpha': self.tda_pair_rescue_alpha,
                    'tda_pair_rescue_min_rel_score': self.tda_pair_rescue_min_rel_score,
                    'tda_pair_rescue_keep_top': self.tda_pair_rescue_keep_top,
                    'tda_pair_rescue_max_rank': self.tda_pair_rescue_max_rank,
                    'tda_predicate_confusion_calib': self.tda_predicate_confusion_calib,
                    'tda_generic_predicates': self.tda_generic_predicates,
                    'tda_generic_suppress': self.tda_generic_suppress,
                    'tda_generic_margin_max': self.tda_generic_margin_max,
                    'tda_generic_boundary_only': self.tda_generic_boundary_only,
                    'tda_generic_keep_top': self.tda_generic_keep_top,
                    'tda_generic_max_rank': self.tda_generic_max_rank,
                    'tda_freq_bias_scale': self.tda_freq_bias_scale,
                    'tda_bias_subtract_enabled': self.tda_bias_subtract_enabled,
                    'tda_bias_subtract_alpha': self.tda_bias_subtract_alpha,
                    'tda_bias_subtract_predicates': self.tda_bias_subtract_predicates,
                    'tda_bias_subtract_candidate_predicates': self.tda_bias_subtract_candidate_predicates,
                    'tda_bias_subtract_margin_max': self.tda_bias_subtract_margin_max,
                    'tda_bias_subtract_keep_top': self.tda_bias_subtract_keep_top,
                    'tda_bias_subtract_max_rank': self.tda_bias_subtract_max_rank,
                    'tda_bias_subtract_context': self.tda_bias_subtract_context,
                    'tda_tde_adaptive_enabled': self.tda_tde_adaptive_enabled,
                    'tda_tde_counterfactual_type': self.tda_tde_counterfactual_type,
                    'tda_tde_lambda_max': self.tda_tde_lambda_max,
                    'tda_tde_delta_clamp': self.tda_tde_delta_clamp,
                    'tda_tde_entropy_low': self.tda_tde_entropy_low,
                    'tda_tde_entropy_high': self.tda_tde_entropy_high,
                    'tda_tde_margin_low': self.tda_tde_margin_low,
                    'tda_tde_margin_high': self.tda_tde_margin_high,
                    'tda_tde_disagree_bonus': self.tda_tde_disagree_bonus,
                    'tda_tde_sensitivity_low': self.tda_tde_sensitivity_low,
                    'tda_tde_sensitivity_high': self.tda_tde_sensitivity_high,
                    'tda_tde_lambda_min_apply': self.tda_tde_lambda_min_apply,
                    'tda_tde_disagree_only': self.tda_tde_disagree_only,
                    'tda_tde_sensitivity_max': self.tda_tde_sensitivity_max,
                    'tda_tde_keep_top': self.tda_tde_keep_top,
                    'tda_tde_max_rank': self.tda_tde_max_rank,
                    'tda_tde_predicate_mask': self.tda_tde_predicate_mask,
                    'tda_rln_stats': self._tda_rln_stats if self.tda_collect_stats else None,
                    'tda_rln_diag': self._tda_diag if self.tda_diagnostic else None,
                }
            # ==================== TDA End ====================

            sgg_out = graph_infer(results, self.rln_proj, self.rln_classifier, 
                                  self.rln_freq_bias,
                                  self.rln_bias_adapter,
                                  outputs['rel_text_dict'],
                                  self.name2predicates, 
                                  self.tokenizer, 
                                  name2classes=self.name2classes,
                                  use_sigmoid=True,
                                  use_classifier=self.rln_classifier is not None,
                                  save_features=False,
                                  **tda_rln_kwargs
                                  )

            for batch, res in enumerate(results):
                res.update({'graph': sgg_out[batch]})
                del res['rln_token']
                del res['obj_token']

        return results

@MODULE_BUILD_FUNCS.registe_with_name(module_name="groundingdino")
def build_groundingdino(args):
    backbone = build_backbone(args)
    frozen_backbone = getattr(args, "frozen_backbone", False)
    if frozen_backbone:
        print("*"*10, " Freeze backbone !", "*"*10)
        for name, p in backbone.named_parameters():
            p.requires_grad = False 

    transformer = build_transformer(args)

    dn_labelbook_size = args.dn_labelbook_size
    dec_pred_bbox_embed_share = args.dec_pred_bbox_embed_share
    sub_sentence_present = args.sub_sentence_present


    do_sgg = getattr(args, "do_sgg", False)
    rln_pretraining = getattr(args, "rln_pretraining", False)
    sgg_mode =getattr(args, "sgg_mode", "full")
    num_rln_cat = getattr(args, "num_rln_cat", 51)

    rln_freq_bias = getattr(args, "rln_freq_bias", None)
    if rln_freq_bias is not None:
        rln_freq_bias = torch.load(rln_freq_bias)


    model = GroundingDINO(
        backbone,
        transformer,
        num_queries=args.num_queries,
        aux_loss=True,
        iter_update=True,
        query_dim=4,
        num_feature_levels=args.num_feature_levels,
        nheads=args.nheads,
        dec_pred_bbox_embed_share=dec_pred_bbox_embed_share,
        two_stage_type=args.two_stage_type,
        two_stage_bbox_embed_share=args.two_stage_bbox_embed_share,
        two_stage_class_embed_share=args.two_stage_class_embed_share,
        num_patterns=args.num_patterns,
        dn_number=args.dn_number,
        dn_box_noise_scale=args.dn_box_noise_scale,
        dn_label_noise_ratio=args.dn_label_noise_ratio,
        dn_labelbook_size=dn_labelbook_size,
        text_encoder_type=args.text_encoder_type,
        sub_sentence_present=sub_sentence_present,
        max_text_len=args.max_text_len,
        do_sgg=do_sgg,
        sgg_mode=sgg_mode, 
        num_rln_cat=num_rln_cat,
        rln_pretraining=rln_pretraining,
        rln_freq_bias=rln_freq_bias,
        num_rln_queries=getattr(args, "num_rln_queries", 1),
        focal_loss_for_edges=getattr(args, "focal_loss_for_edges", False),
        rln_bias_adapter_enabled=getattr(args, "rln_bias_adapter_enabled", False),
        rln_bias_adapter_use_pair_embedding=getattr(args, "rln_bias_adapter_use_pair_embedding", False),
        rln_bias_adapter_pair_embed_dim=getattr(args, "rln_bias_adapter_pair_embed_dim", 32),
        rln_bias_adapter_hidden_dim=getattr(args, "rln_bias_adapter_hidden_dim", 0),
        rln_bias_adapter_layers=getattr(args, "rln_bias_adapter_layers", 1),
        rln_bias_adapter_scale=getattr(args, "rln_bias_adapter_scale", 0.1),
        rln_bias_adapter_clamp=getattr(args, "rln_bias_adapter_clamp", 0.1),
        rln_bias_adapter_target_predicates=getattr(args, "rln_bias_adapter_target_predicates", "on,of,has,in,wearing"),
        rln_bias_adapter_preserve_head_predicates=getattr(args, "rln_bias_adapter_preserve_head_predicates", "on,of,has,in,wearing"),
        rln_bias_adapter_confusion_coarse_predicates=getattr(args, "rln_bias_adapter_confusion_coarse_predicates", "on,of,has,in,wearing"),
        rln_bias_adapter_confusion_fine_predicates=getattr(args, "rln_bias_adapter_confusion_fine_predicates", "parked on,standing on,sitting on,laying on,walking on,in front of,above,under,wears"),
        rln_bias_adapter_confusion_group=getattr(args, "rln_bias_adapter_confusion_group", "spatial"),
    )

    # matcher
    matcher = build_matcher(args, tokenizer=model.tokenizer)

    # loss fn
    # prepare weight dict
    weight_dict = {'loss_ce': args.cls_loss_coef, 'loss_bbox': args.bbox_loss_coef}
    weight_dict['loss_giou'] = args.giou_loss_coef

    if do_sgg:
        weight_dict['loss_edges'] = args.edge_loss_coef
        weight_dict['loss_edges_pos'] = 1.0
        weight_dict['loss_edges_neg'] = 1.0
        weight_dict['loss_edges_fg'] = 1.0
        weight_dict['loss_distill'] = getattr(args, "distill_loss_coef", 0.1)
        weight_dict['loss_rln_bias_kl'] = getattr(args, "rln_bias_adapter_kl_coef", 0.0)
        weight_dict['loss_rln_bias_reg'] = getattr(args, "rln_bias_adapter_reg_coef", 0.0)
        weight_dict['loss_rln_bias_conf'] = getattr(args, "rln_bias_adapter_conf_coef", 0.0)
        weight_dict['loss_rln_ctf_group'] = getattr(args, "rln_ctf_group_loss_coef", 0.0)
        weight_dict['loss_rln_ctf_sibling'] = getattr(args, "rln_ctf_sibling_loss_coef", 0.0)


    clean_weight_dict_wo_dn = copy.deepcopy(weight_dict)

    
    # for DN training
    if args.use_dn:
        weight_dict['loss_ce_dn'] = args.cls_loss_coef
        weight_dict['loss_bbox_dn'] = args.bbox_loss_coef
        weight_dict['loss_giou_dn'] = args.giou_loss_coef

    use_masks = getattr(args, "masks", False)
    if use_masks:
        weight_dict["loss_mask"] = args.mask_loss_coef
        weight_dict["loss_dice"] = args.dice_loss_coef
    clean_weight_dict = copy.deepcopy(weight_dict)

    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in clean_weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    if args.two_stage_type != 'no':
        interm_weight_dict = {}
        try:
            no_interm_box_loss = args.no_interm_box_loss
        except:
            no_interm_box_loss = False
        _coeff_weight_dict = {
            'loss_ce': 1.0,
            'loss_bbox': 1.0 if not no_interm_box_loss else 0.0,
            'loss_giou': 1.0 if not no_interm_box_loss else 0.0,
            'loss_edges': 1.0,
            'loss_edges_pos': 1.0,
            'loss_edges_neg': 1.0,
            'loss_edges_fg': 1.0,
            'loss_obj_ll': 1.0,
            'loss_distill': 1.0, 
            'loss_rln_bias_kl': 1.0,
            'loss_rln_bias_reg': 1.0,
            'loss_rln_bias_conf': 1.0,
            'loss_rln_ctf_group': 1.0,
            'loss_rln_ctf_sibling': 1.0,
        }
        try:
            interm_loss_coef = args.interm_loss_coef
        except:
            interm_loss_coef = 1.0
        interm_weight_dict.update({k + f'_interm': v * interm_loss_coef * _coeff_weight_dict[k] for k, v in clean_weight_dict_wo_dn.items()})
        weight_dict.update(interm_weight_dict)

    losses = ['labels', 'boxes' ]
    if use_masks:
        losses += ["masks"]
    if do_sgg:
        losses += ["edges"]



    num_classes = getattr(args, "num_classes", 2000)
    
    has_bbox_supervision = getattr(args, "has_bbox_supervision", True)
    if not has_bbox_supervision:
        losses.remove("boxes")
        print("Attention please : No bbox supervision !")
        
        freeze_bbox = []
        for name, p in model.named_parameters():
            if 'bbox_embed' in name:
                p.requires_grad = False
                freeze_bbox.append(name)
        print("*"*10, " freeze bbox:", freeze_bbox)



    criterion = SetCriterion(matcher=matcher, weight_dict=weight_dict,
                             focal_alpha=args.focal_alpha, losses=losses,
                             rln_pretraining=rln_pretraining,
                             tokenizer=model.tokenizer, 
                             focal_loss_for_edges=getattr(args, "focal_loss_for_edges", False),
                             rel_proposals_threshold=getattr(args, "rel_proposals_threshold", 0.5),
                             rel_proposals_threshold_enabled=getattr(args, "rel_proposals_threshold_enabled", False),
                             unsupervised_distill=getattr(args, "unsupervised_distill", False),
                             fix_rel_batch=getattr(args, "fix_rel_batch", False),
                             rel_batch_per_image=getattr(args, "rel_batch_per_image", 64),
                             rln_bias_adapter_enabled=getattr(args, "rln_bias_adapter_enabled", False),
                             rln_bias_adapter_kl_temp=getattr(args, "rln_bias_adapter_kl_temp", 2.0),
                             rln_bias_adapter_preserve_score_thresh=getattr(args, "rln_bias_adapter_preserve_score_thresh", 0.5),
                             rln_ctf_enabled=getattr(args, "rln_ctf_enabled", False),
                             rln_ctf_group_map_path=getattr(args, "rln_ctf_group_map_path", ""),
                             rln_ctf_sibling_map_path=getattr(args, "rln_ctf_sibling_map_path", ""),
                             rln_ctf_sibling_topk=getattr(args, "rln_ctf_sibling_topk", 2),
                             rln_ctf_sibling_min_score=getattr(args, "rln_ctf_sibling_min_score", 0.35),
                             rln_ctf_sibling_mass=getattr(args, "rln_ctf_sibling_mass", 0.1),
                             )

    # post 
    use_text_labels = getattr(args, "use_text_labels", True)
    postprocessors = {'bbox': PostProcess(num_select=args.num_select, 
                        nms_iou_threshold=args.nms_iou_threshold,
                        do_sgg=do_sgg,
                        use_text_labels=use_text_labels,
                        tokenizer = model.tokenizer,
                        detections_per_img=getattr(args, "detections_per_img", 100),
                        temperature=getattr(args, "obj_temp", 1.0) / args.hidden_dim,
                        max_text_len=getattr(args, "max_text_len", 2048),
                        use_gt_box=getattr(args, "use_gt_box", False)
                    )}
    if postprocessors['bbox'].use_gt_box:
        print("*"*10, " PostProcessing use GT Boxes !")
        postprocessors['bbox'].matcher = matcher

    device = torch.device(args.device)
    postprocessors['bbox'].to(device)

    # frozen bert
    for name, p in model.named_parameters():
        if 'bert' in name:
            p.requires_grad = False 

    if args.dn_number <= 0:
        model.label_enc.weight.requires_grad = False 
        print("disable label_enc !")


    # only feat_map and new added parameters will be trainable
    if getattr(args, "frozen_old_params", False):
        for name, p in model.named_parameters():
            if 'rln' in name or 'relation' in name or 'dropout12' in name or 'norm12' in name:
                continue
            p.requires_grad = False 

    if getattr(args, "rln_bias_adapter_train_only", False):
        for name, p in model.named_parameters():
            p.requires_grad = 'rln_bias_adapter' in name
        print("*"*10, " train only rln_bias_adapter ", "*"*10)

    

    return model, criterion, postprocessors
