modelname = "groundingdino"
backbone = "swin_T_224_1k"
position_embedding = "sine"
pe_temperatureH = 20
pe_temperatureW = 20
return_interm_indices = [1, 2, 3]
backbone_freeze_keywords = None
enc_layers = 6
dec_layers = 6
pre_norm = False
dim_feedforward = 2048
hidden_dim = 256
dropout = 0.0
nheads = 8
num_queries = 900
query_dim = 4
num_patterns = 0
num_feature_levels = 4
enc_n_points = 4
dec_n_points = 4
two_stage_type = "standard"
two_stage_bbox_embed_share = False
two_stage_class_embed_share = False
transformer_activation = "relu"
dec_pred_bbox_embed_share = True
dn_box_noise_scale = 1.0
dn_label_noise_ratio = 0.5
dn_label_coef = 1.0
dn_bbox_coef = 1.0
embed_init_tgt = True
dn_labelbook_size = 2000
max_text_len = 512 #256
text_encoder_type = "bert-base-uncased"
use_text_enhancer = True
use_fusion_layer = True
use_checkpoint = True
use_transformer_ckpt = True
use_text_cross_attention = True
text_dropout = 0.0
fusion_dropout = 0.0
fusion_droppath = 0.1
sub_sentence_present = True


# train
frozen_weights = None 
frozen_backbone = True 

lr =  1e-5 #0.0001
lr_rln_mult = 10
param_dict_type = 'default'
lr_backbone = 1e-05
lr_text_backbone = 1e-05
lr_backbone_names = ['backbone.0']
lr_linear_proj_names = ['reference_points', 'sampling_offsets']
lr_linear_proj_mult = 0.1
ddetr_lr_param = False
batch_size = 4 # 4*8=32
weight_decay = 0.0001
epochs = 6
lr_drop = 5
save_checkpoint_interval = 1
eval_interval = 1
clip_max_norm = 0.1
onecyclelr = False
multi_step_lr = False
lr_drop_list = [20, 23] #[33, 45]

aux_loss = True
set_cost_class = 1.0
set_cost_bbox = 5.0
set_cost_giou = 2.0

cls_loss_coef = 2.0
mask_loss_coef = 1.0
dice_loss_coef = 1.0
bbox_loss_coef = 5.0
giou_loss_coef = 2.0
interm_loss_coef = 1.0
no_interm_box_loss = False
focal_alpha = 0.25

# for dn
use_dn = True
dn_number  = 100
masks = False
use_text_labels = True 


# for SGG
vg_roidb_key = 'split_GLIPunseen'
num_select = 300
nms_iou_threshold = 0.5

do_sgg = True 
num_rln_cat = 51
num_rln_queries = 1
edge_loss_coef = 1.0


sgg_mode = 'full'

# rln_freq_bias = "data/vg150/vg_stats.pt"
rln_freq_bias = "data/visual_genome/vg_stats.pt"
focal_loss_for_edges = False  # set True if rln_freq_bias is None and u want to use a sigmoid focal loss for edges


detections_per_img = 100

# ==================== TDA ====================
tda_collect_stats = False
tda_diagnostic = False

# ==================== TDA: Object Classification ====================
tda_obj_enabled = False
# 객체 TDA 보정 방식: 둘 중 하나만 True 권장
tda_obj_logit_space = False
# plan 방법 B: prob에 잔차를 곱하는 방식 (1 + clamp(pos-neg, …)), logit_space와 동시 True면 logit이 우선
tda_obj_mult_prob = False
tda_obj_mult_clamp = 0.5
tda_obj_pos_alpha = 1.0
tda_obj_pos_beta = 5.0
tda_obj_pos_shot_capacity = 5
tda_obj_neg_alpha = 0.1
tda_obj_neg_beta = 1.0
tda_obj_neg_shot_capacity = 3
tda_obj_neg_entropy_lower = 0.2
tda_obj_neg_entropy_upper = 0.5
tda_obj_neg_mask_lower = 0.03
tda_obj_neg_mask_upper = 1.0
tda_obj_score_threshold = 0.3

# ==================== TDA: Relation Classification ====================
tda_rln_enabled = False
tda_rln_pos_alpha = 1.0
tda_rln_pos_beta = 5.0
tda_rln_pos_shot_capacity = 5
tda_rln_neg_alpha = 0.1
tda_rln_neg_beta = 1.0
tda_rln_neg_shot_capacity = 3
tda_rln_neg_entropy_lower = 0.2
tda_rln_neg_entropy_upper = 0.5
tda_rln_neg_mask_lower = 0.03
tda_rln_neg_mask_upper = 1.0
tda_rln_score_threshold = 0.3
tda_rln_neg_clamp = False
tda_rln_neg_clamp_value = 0.25
tda_rln_conf_weight = False
tda_rln_conf_gamma = 1.0
tda_rln_conf_weight_pos = True
tda_rln_conf_weight_neg = True
tda_rln_triplet_rerank = False
tda_rln_triplet_rerank_weight = 0.05
tda_triplet_boundary_rerank = False
tda_triplet_obj_score_gamma = 1.0
tda_triplet_boundary_keep_top = 0
tda_triplet_boundary_max_rank = 100
tda_triplet_boundary_mix = 1.0
tda_pair_rescue_boost = False
tda_pair_rescue_alpha = 0.0
tda_pair_rescue_min_rel_score = 0.0
tda_pair_rescue_keep_top = 45
tda_pair_rescue_max_rank = 100
tda_predicate_confusion_calib = False
tda_generic_predicates = "on,of,has,wearing"
tda_generic_suppress = 0.0
tda_generic_margin_max = 0.05
tda_generic_boundary_only = True
tda_generic_keep_top = 45
tda_generic_max_rank = 100
tda_freq_bias_scale = 1.0
tda_bias_subtract_enabled = False
tda_bias_subtract_alpha = 0.0
tda_bias_subtract_predicates = "on,of,has,wearing"
tda_bias_subtract_candidate_predicates = ""
tda_bias_subtract_margin_max = 0.05
tda_bias_subtract_keep_top = 45
tda_bias_subtract_max_rank = 100
tda_bias_subtract_context = "any"
tda_tde_adaptive_enabled = False
tda_tde_counterfactual_type = "zero"
tda_tde_lambda_max = 0.0
tda_tde_delta_clamp = 0.1
tda_tde_entropy_low = 0.35
tda_tde_entropy_high = 0.8
tda_tde_margin_low = 0.02
tda_tde_margin_high = 0.12
tda_tde_disagree_bonus = 0.0
tda_tde_sensitivity_low = 0.02
tda_tde_sensitivity_high = 0.2
tda_tde_lambda_min_apply = 0.0
tda_tde_disagree_only = False
tda_tde_sensitivity_max = 0.0
tda_tde_keep_top = 0
tda_tde_max_rank = 0
tda_tde_predicate_mask = "all"
rln_bias_adapter_enabled = False
rln_bias_adapter_train_only = False
rln_bias_adapter_use_pair_embedding = False
rln_bias_adapter_pair_embed_dim = 32
rln_bias_adapter_hidden_dim = 0
rln_bias_adapter_layers = 1
rln_bias_adapter_scale = 0.1
rln_bias_adapter_clamp = 0.1
rln_bias_adapter_target_predicates = "on,of,has,in,wearing"
rln_bias_adapter_preserve_head_predicates = "on,of,has,in,wearing"
rln_bias_adapter_confusion_coarse_predicates = "on,of,has,in,wearing"
rln_bias_adapter_confusion_fine_predicates = "parked on,standing on,sitting on,laying on,walking on,in front of,above,under,wears"
rln_bias_adapter_confusion_group = "spatial"
rln_bias_adapter_kl_coef = 0.0
rln_bias_adapter_reg_coef = 0.0
rln_bias_adapter_conf_coef = 0.0
rln_bias_adapter_kl_temp = 2.0
rln_bias_adapter_preserve_score_thresh = 0.5
rln_ctf_enabled = False
rln_ctf_group_map_path = "outputs/tda_v2_phaseI/sibling_diagnostic/predicate_groups.json"
rln_ctf_sibling_map_path = "outputs/tda_v2_phaseI/sibling_diagnostic/predicate_siblings.json"
rln_ctf_group_loss_coef = 0.0
rln_ctf_sibling_loss_coef = 0.0
rln_ctf_sibling_topk = 2
rln_ctf_sibling_min_score = 0.35
rln_ctf_sibling_mass = 0.1
# ==================== TDA End ====================
