# -*- coding: utf-8 -*-
# =============================================================================
# dimp_join_re2_nomask
# 双模态 DiMP50 跟踪器（红外 + 可见光）+ 整帧模板匹配的相机运动补偿
#
# 与 dimp_join_re2 的唯一区别：track() 里调用 multiMatchTemplate 时不传 mask。
# 保留这一区别是为了复现 2026-02-08 那组结果（visible Success AUC 0.7555）。
#
# 每帧的处理流程：
#   1. 对两路图像各自做一次 64x64 的整帧模板匹配，估计相机自身相对上一帧的位移；
#   2. 把估计出的位移直接加到两个 DiMP 子跟踪器的 pos 上（先做运动补偿）；
#   3. 两个 DiMP 各自做本地化，得到各自的 bbox 与置信度分数；
#   4. 若其中一路长期丢失而另一路稳定，用 ScalarKalmanRegressor 预测丢失那一路
#      应该在哪，把它拉回来（跨模态救援）。
#
# 坐标约定（三套并存，改代码时务必对照）：
#   - DiMP 内部的 pos 是 (y, x)；
#   - bbox 是 (x, y, w, h)；
#   - 映射到 64x64 网格后的 cen 是 (row, col)，即同样是 (y, x) 的顺序。
# =============================================================================

from pytracking.tracker.base import BaseTracker
import torch
import torch.nn.functional as F
import math
import time
import importlib
from _collections import OrderedDict
import cv2
import numpy as np
from pytracking.features.preprocessing import numpy_to_torch

from . import KalmanFilter


def multiMatchTemplate(target, template, cen, scales=16, mask=None):
    """在当前帧 target 和上一帧 template 之间做整帧模板匹配，返回一张相关分数图。

    不是"以 cen 为中心的局部搜索"，而是把整帧缩到 64x64 后全图匹配，再把多个
    尺度的结果加权累加到一起。cen 只用来决定每个尺度取多大的模板块，以及给
    第一个尺度做定位，最终结果图的分辨率和输入一样是 64x64。

    Args:
        target   : 当前帧（已缩放到 64x64）
        template : 上一帧（已缩放到 64x64）
        cen      : 目标在当前帧的位置 (row, col)，取值 0~63
        scales   : 模板块半径列表。半径越大，抗模糊能力越强但对局部形变越敏感
        mask     : 文字/角标等固定遮挡区域的掩码。传 None 表示不做遮挡处理。
                   注意 mask 是在 64x64 上做 inpaint 的，细笔画在缩放时会被丢掉，
                   而且 inpaint 会改变 TM_CCOEFF_NORMED 全局归一化所依赖的均值
                   与方差，反而可能让固定文字行成为全场最高分——这就是本版本
                   不传 mask 的原因。

    Returns:
        result : (64, 64) 的累积相关分数图，越大越相关
    """
    if mask is not None:
        # TODO: 若要重新启用 mask，应先在原始分辨率上 inpaint 再缩放，
        #       而不是在 64x64 上 inpaint。
        target = cv2.inpaint(target, mask, 3, cv2.INPAINT_TELEA)
        template = cv2.inpaint(template, mask, 3, cv2.INPAINT_TELEA)

    mh, mw = target.shape[:2]
    cen = cen.clip(0, mh)
    if isinstance(scales, int):
        scales = [scales]
    result = np.zeros((mh, mw))

    for idx, scale in enumerate(scales):
        # 以 cen 为中心、半径 scale 截出模板块；越界时收拢到图像范围内
        lh, rh = max(min(3, cen[0]), cen[0] - scale), min(max(mh - 3, cen[0] + 1), cen[0] + scale + 1)
        lw, rw = max(min(3, cen[1]), cen[1] - scale), min(max(mw - 3, cen[1] + 1), cen[1] + scale + 1)

        # 把当前帧用 edge 延拓到与模板等大，这样 matchTemplate 的输出恰好
        # 是原图尺寸，且像素 (r, c) 对应"模板左上角落在 (r, c)"的匹配分数
        padded_target = np.pad(target, ((cen[0] - lh, rh - cen[0] - 1), (cen[1] - lw, rw - cen[1] - 1), (0, 0)),
                               mode='edge')

        res = cv2.matchTemplate(padded_target[:, :], template[lh:rh, lw:rw], cv2.TM_CCOEFF_NORMED)

        # 第一个尺度全盘采纳；后续尺度只保留接近当前最优的区域，避免
        # 弱纹理块给出的大片近似分数把峰值摊平
        w = 1 if idx == 0 else (result > result.max() - 0.4)
        # 模板块本身没有纹理（三通道标准差 < 3）时，匹配结果不可信，直接丢弃
        if template[lh:rh, lw:rw].reshape([-1, 3]).std(axis=0).max() < 3:
            w = w * 0
        result += res * w

    return result


def offsetLocation(result, target, template, cen):
    """取相关分数图的全局最大值位置，作为这一帧的匹配结果。

    直接在整张图上取 argmax，没有对 cen 附近做任何约束——一旦画面上存在固定
    的强对比区域（文字、角标），这里就会被它吸引过去，产出一个离真实目标很远
    的假峰。返回 (row, col)，即 (y, x)。
    """
    _, value, _, loc = cv2.minMaxLoc(result)
    return np.array(loc)[[1, 0]]


def track(self, image, info: dict = None) -> dict:
    """单个 DiMP 子跟踪器走一帧，返回 bbox / 分数 / 采样坐标等。

    这里直接展开 BaseTracker.track() 的实现，而不是调用 tracker.track()，是为了
    把中间量（sample_coords、scores）带出来给跨模态救援逻辑用。

    Args:
        self  : 一个 DiMP 跟踪器实例
        image : 单模态图像
    """
    self.debug_info = {}

    self.frame_num += 1
    self.debug_info['frame_num'] = self.frame_num

    # Convert image
    im = numpy_to_torch(image)

    # ------- LOCALIZATION ------- #

    # Extract backbone features
    backbone_feat, sample_coords, im_patches = self.extract_backbone_features(im, self.get_centered_sample_pos(),
                                                                              self.target_scale * self.params.scale_factors,
                                                                              self.img_sample_sz)
    # Extract classification features
    test_x = self.get_classification_features(backbone_feat)

    # Location of sample
    sample_pos, sample_scales = self.get_sample_location(sample_coords)

    # Compute classification scores
    scores_raw = self.classify_target(test_x)

    # Localize the target
    translation_vec, scale_ind, s, flag = self.localize_target(scores_raw, sample_pos, sample_scales)
    new_pos = sample_pos[scale_ind, :] + translation_vec

    # Update position and scale
    if flag != 'not_found':
        if self.params.get('use_iou_net', True):
            update_scale_flag = self.params.get('update_scale_when_uncertain', True) or flag != 'uncertain'
            if self.params.get('use_classifier', True):
                self.update_state(new_pos)
            self.refine_target_box(backbone_feat, sample_pos[scale_ind, :], sample_scales[scale_ind], scale_ind,
                                   update_scale_flag)
        elif self.params.get('use_classifier', True):
            self.update_state(new_pos, sample_scales[scale_ind])

    # ------- UPDATE ------- #

    update_flag = flag not in ['not_found', 'uncertain']
    hard_negative = (flag == 'hard_negative')
    learning_rate = self.params.get('hard_negative_learning_rate', None) if hard_negative else None

    if update_flag and self.params.get('update_classifier', False):
        # Get train sample
        train_x = test_x[scale_ind:scale_ind + 1, ...]

        # Create target_box and label for spatial sample
        target_box = self.get_iounet_box(self.pos, self.target_sz, sample_pos[scale_ind, :], sample_scales[scale_ind])

        # Update the classifier model
        self.update_classifier(train_x, target_box, learning_rate, s[scale_ind, ...])

    # Set the pos of the tracker to iounet pos
    if self.params.get('use_iou_net', True) and flag != 'not_found' and hasattr(self, 'pos_iounet'):
        self.pos = self.pos_iounet.clone()

    score_map = s[scale_ind, ...]
    max_score = torch.max(score_map).item()

    # Visualize and set debug info
    self.search_area_box = torch.cat(
        (sample_coords[scale_ind, [1, 0]], sample_coords[scale_ind, [3, 2]] - sample_coords[scale_ind, [1, 0]] - 1))
    self.debug_info['flag' + self.id_str] = flag
    self.debug_info['max_score' + self.id_str] = max_score
    if self.visdom is not None:
        self.visdom.register(score_map, 'heatmap', 2, 'Score Map' + self.id_str)
        self.visdom.register(self.debug_info, 'info_dict', 1, 'Status')

    # Compute output bounding box
    new_state = torch.cat((self.pos[[1, 0]] - (self.target_sz[[1, 0]] - 1) / 2, self.target_sz[[1, 0]]))

    if self.params.get('output_not_found_box', False) and flag == 'not_found':
        output_state = [-1, -1, -1, -1]
    else:
        output_state = new_state.tolist()

    out = {'target_bbox': output_state,
           'fid': self.frame_num,
           'sample_coords': sample_coords,
           'scores': scores_raw.max().item(),
           'scores_raw': scores_raw.data,
           'xywh': [new_pos[1].item(), new_pos[0].item(), output_state[2], output_state[3]]}
    return out


# -----------------------------------------------------------------------------
# 以下两个函数当前没有被调用，保留作为历史实验代码。
# 原先的用法见 track() 结尾的注释：拿最近若干帧的两路位置做加权最小二乘，
# 在线修正两路之间的仿射关系 par = [a, b, w]。
# -----------------------------------------------------------------------------

def adaptive_minimal_update_2d(X, Y, a0, b0, w_traj=None, inner_iter=2, lambda_reg=1e-6):
    """
    自适应最小更新（2D，每条轨迹有独立目标）

    参数:
        X: (M, N, 2) —— M 条输入轨迹
        Y: (M, N, 2) —— M 条对应的目标轨迹（一一配对）
        a0: (2,)     —— 初始缩放 [a_x, a_y]
        b0: (2,)     —— 初始偏移 [b_x, b_y]
        w_traj: (M,) —— 初始轨迹权重（可选）

    返回:
        a: (2,), b: (2,), w: (M,)
    """
    M, N, D = X.shape
    assert Y.shape == (M, N, 2) and D == 2, "X and Y must be (M, N, 2)"
    assert a0.shape == (2,) and b0.shape == (2,), "a0, b0 must be (2,)"

    if w_traj is None:
        w_traj = np.ones(M) / M

    a, b = a0.copy(), b0.copy()
    w = w_traj.copy()

    for _ in range(inner_iter):
        # Step 1: 构造加权平均的"联合观测"
        # 注意：不能直接对 X 和 Y 分别平均，
        # 而是要构建一个加权最小二乘问题：min Σ_i w_i ||A @ [x_i; 1] - y_i||^2

        # 展平所有点（保留配对关系）
        x_flat = X.reshape(-1, 2)  # (M*N, 2)
        y_flat = Y.reshape(-1, 2)  # (M*N, 2)
        sample_weights = np.repeat(w, N)  # (M*N,)

        # 当前预测残差
        pred_flat = x_flat * a + b  # (M*N, 2)
        residual_flat = y_flat - pred_flat  # (M*N, 2)

        # Step 2: 对每个维度独立求最小修正 Δa, Δb
        delta_a = np.zeros(2)
        delta_b = np.zeros(2)

        for dim in range(2):
            x_d = x_flat[:, dim]  # (M*N,)
            r_d = residual_flat[:, dim]  # (M*N,)
            weights = sample_weights  # (M*N,)

            # 加权最小二乘：min Σ w_j (Δa * x_j + Δb - r_j)^2
            W_sqrt = np.sqrt(weights)
            A = np.vstack([x_d, np.ones_like(x_d)]).T  # (M*N, 2)
            AW = A * W_sqrt[:, None]
            rW = r_d * W_sqrt

            ATA = AW.T @ AW + lambda_reg * np.eye(2)
            ATb = AW.T @ rW
            da, db = np.linalg.solve(ATA, ATb)

            delta_a[dim] = da
            delta_b[dim] = db

        # Step 3: 更新参数
        a = a + delta_a * 0.01
        b = b + delta_b * 1.0

        # Step 4: 重新计算每对轨迹的误差（用于更新权重）
        errors = np.zeros(M)
        for i in range(M):
            pred_i = X[i] * a + b  # (N, 2)
            err_vec = pred_i - Y[i]  # (N, 2)
            errors[i] = np.linalg.norm(err_vec)  # Frobenius norm

        errors = np.maximum(errors, 1e-8)
        w = 1.0 / (errors ** 2 + 1e-8)
        w /= w.sum()

    return a, b, w


def pad_to_length_with_first(x, x0, target_len=16):
    """把序列补齐/裁剪到固定长度：不足时在前面重复 x0，超出时取最后 target_len 个。

    RLS/加权拟合需要定长输入，靠这个函数把"最近若干帧"整理成固定长度。
    """
    x = np.asarray(x)

    if x.size == 0:
        return np.repeat(x0, target_len, 0)

    if len(x) >= target_len:
        return x[-target_len:]
    else:
        pad_len = target_len - len(x)
        padding = np.repeat(x0, pad_len, 0)
        return np.concatenate([padding, x])


class DimpJoin(BaseTracker):
    """红外 + 可见光两路 DiMP50 的组合跟踪器。

    两路各自是一个独立的 pytracking DiMP 实例（分别是 infrared_params 和
    visible_params 指定的配置），本类负责：
      - 用整帧模板匹配补偿相机（无人机平台）自身的运动；
      - 在一路丢失时用另一路的位置做救援；
      - 对外只输出一个 [红外 bbox, 可见光 bbox] 的二元组。
    """

    def __init__(self, params):
        super().__init__(params)
        self.params = params

        # 两路子跟踪器：注意这里用的是 pytracking.tracker.dimp，不是本目录
        tracker_class = importlib.import_module('pytracking.tracker.dimp').get_tracker_class()
        params = importlib.import_module('pytracking.parameter.{}'.format(self.params.infrared_params)).parameters()
        self.tracker_inf = tracker_class(params)
        params = importlib.import_module('pytracking.parameter.{}'.format(self.params.visible_params)).parameters()
        self.tracker_vis = tracker_class(params)

        # 逐帧历史：第 f 帧两路各自的 pos（(y, x)，1024 是帧数上限）
        self.tracker_state = torch.zeros([1024, 2])
        self.tracker_pos = torch.zeros([1024, 2, 2])

        # 跨模态救援用的递推最小二乘：给定一路最近 11 帧的位置，预测另一路的位置
        self.rls_inf_c_w = KalmanFilter.ScalarKalmanRegressor()
        self.rls_inf_c_h = KalmanFilter.ScalarKalmanRegressor()
        self.rls_vis_c_w = KalmanFilter.ScalarKalmanRegressor()
        self.rls_vis_c_h = KalmanFilter.ScalarKalmanRegressor()

    def initialize(self, image, info: dict) -> dict:
        out_a = self.tracker_inf.initialize(image[0], {'init_bbox': info['init_bbox'][0]})
        out_b = self.tracker_vis.initialize(image[1], {'init_bbox': info['init_bbox'][1]})
        # 两路在首帧的初始平移关系（注意这里是 (y, x) 顺序的差）
        self.inf2vis_H = np.array([[1, 0, (info['init_bbox'][0][1] - info['init_bbox'][1][1])],
                                   [0, 1, (info['init_bbox'][0][0] - info['init_bbox'][1][0])]])

        # 保存上一帧图像，供下一帧的整帧模板匹配使用
        self.last_image = {
            'inf': [image[0]],
            'vis': [image[1]],
        }
        self.lostTargetCnt = [0, 0]
        f_id = self.tracker_inf.frame_num
        self.tracker_pos[f_id, 0] = self.tracker_inf.pos
        self.tracker_pos[f_id, 1] = self.tracker_vis.pos
        self.tracker_state[f_id] = torch.tensor([True, True])
        self.sample_coords_a = info['init_bbox'][0]
        self.sample_coords_b = info['init_bbox'][1]

        # 两路之间的仿射关系 [缩放, 偏移, 权重]，仅在 adaptive_minimal_update_2d
        # 启用时才会被更新
        self.par = [np.array([1, 1]),
                    np.array([-info['init_bbox'][0][1] + info['init_bbox'][1][1],
                              -info['init_bbox'][0][0] + info['init_bbox'][1][0]]),
                    np.ones(31) / 31]

        self.offset_inf_cnt = torch.tensor([0, 0])
        self.offset_vis_cnt = torch.tensor([0, 0])

        self.tracker_state[0] = torch.ones(1)
        return {'time': max(out_a['time'], out_b['time']), 'times': [out_a['time'], out_b['time']]}

    def track(self, image, info: dict = None) -> dict:
        # ---------------------------------------------------------------------
        # 第一步：相机运动补偿
        # 两路图像各自和上一帧做 64x64 整帧模板匹配，得到相机自身的位移，
        # 在做 DiMP 本地化之前先把它加到 pos 上。
        # ---------------------------------------------------------------------
        match_size = 64
        # pos 是 (y, x)，image.shape[:2] 是 (h, w)，相除之后映射到 0~63 的网格
        inf_center = np.clip((self.tracker_inf.pos.numpy() / image[0].shape[:2] * 63 + 0.5).astype(np.uint8), 0, 63)
        vis_center = np.clip((self.tracker_vis.pos.numpy() / image[1].shape[:2] * 63 + 0.5).astype(np.uint8), 0, 63)

        # 本版本不传 mask（mask=None），这是与 dimp_join_re2 的唯一差别
        self.inf_res = multiMatchTemplate(cv2.resize(image[0], (match_size, match_size)),
                                          cv2.resize(self.last_image['inf'][-1], (match_size, match_size)),
                                          inf_center, [4, 8, 16, 32],
                                          mask=None)
        self.vis_res = multiMatchTemplate(cv2.resize(image[1], (match_size, match_size)),
                                          cv2.resize(self.last_image['vis'][-1], (match_size, match_size)),
                                          vis_center, [4, 8, 16, 32],
                                          mask=None)

        inf_max_loc = offsetLocation(self.inf_res, cv2.resize(image[0], (match_size, match_size)),
                                     cv2.resize(self.last_image['inf'][0], (match_size, match_size)), inf_center)
        vis_max_loc = offsetLocation(self.vis_res, cv2.resize(image[1], (match_size, match_size)),
                                     cv2.resize(self.last_image['vis'][0], (match_size, match_size)), vis_center)

        # 网格上的位移换算回原图像素
        self.offset_inf = (inf_max_loc - inf_center) / match_size * image[0].shape[:2]
        self.offset_vis = (vis_max_loc - vis_center) / match_size * image[1].shape[:2]
        self.offset_inf_cnt += self.offset_inf
        self.offset_vis_cnt += self.offset_vis

        # 直接推动子跟踪器的 pos：DiMP 从补偿后的位置开始搜索
        self.tracker_inf.pos += torch.tensor(self.offset_inf)
        self.tracker_vis.pos += torch.tensor(self.offset_vis)

        # 只保留上一帧和当前帧，供下一帧做模板匹配
        if self.tracker_inf.frame_num > 0:
            self.last_image['inf'].pop(0)
            self.last_image['vis'].pop(0)
        self.last_image['inf'].append(image[0])
        self.last_image['vis'].append(image[1])

        # ---------------------------------------------------------------------
        # 第二步：两路各自做 DiMP 本地化
        # ---------------------------------------------------------------------
        output_state_a = track(self.tracker_inf, image[0], info)
        output_state_b = track(self.tracker_vis, image[1], info)
        f_id = self.tracker_inf.frame_num

        # 记录各自的采样区域（x, y, w, h），visdom 可视化时会用到
        sa_a, sa_b = output_state_a['sample_coords'][0], output_state_b['sample_coords'][0]
        self.sample_coords_a = (sa_a[[1, 0]].tolist() + (sa_a[[3, 2]] - sa_a[[1, 0]]).tolist())
        self.sample_coords_b = (sa_b[[1, 0]].tolist() + (sa_b[[3, 2]] - sa_b[[1, 0]]).tolist())

        # ---------------------------------------------------------------------
        # 第三步：置信度统计 + 跨模态救援
        # ---------------------------------------------------------------------
        self.tracker_state[f_id][0] = output_state_a['scores'] > 0.25
        self.tracker_state[f_id][1] = output_state_b['scores'] > 0.25
        self.lostTargetCnt[0] = 0 if output_state_a['scores'] > 0.25 else min(self.lostTargetCnt[0] + 1, 10)
        self.lostTargetCnt[1] = 0 if output_state_b['scores'] > 0.25 else min(self.lostTargetCnt[1] + 1, 10)

        # 用"一路最近 12 帧的位置"回归"另一路当前的位置"，供救援时预测用
        if self.tracker_state[f_id][0]:
            self.rls_inf_c_w.update(self.tracker_pos[max(f_id - 12, 1):f_id, 1, 0].numpy(),
                                    self.tracker_inf.pos.numpy()[0])
            self.rls_inf_c_h.update(self.tracker_pos[max(f_id - 12, 1):f_id, 1, 1].numpy(),
                                    self.tracker_inf.pos.numpy()[1])
        if self.tracker_state[f_id][1]:
            self.rls_vis_c_w.update(self.tracker_pos[max(f_id - 12, 1):f_id, 0, 0].numpy(),
                                    self.tracker_vis.pos.numpy()[0])
            self.rls_vis_c_h.update(self.tracker_pos[max(f_id - 12, 1):f_id, 0, 1].numpy(),
                                    self.tracker_vis.pos.numpy()[1])

        flag = ''

        # 红外一直可信、可见光近期持续不可信：用红外推出来的位置覆盖可见光
        if (self.tracker_state[max(f_id - 12, 1):f_id + 1, 0].mean() > 0.7 and
                self.tracker_state[max(f_id - 12, 1):f_id + 1, 1].mean() < 0.3):
            flag = 'inf keep'
            if self.tracker_state[f_id][1] == 0 and f_id > 16:
                res = [self.rls_vis_c_w.predict(self.tracker_pos[max(f_id - 12, 1):f_id, 0, 0].numpy()),
                       self.rls_vis_c_h.predict(self.tracker_pos[max(f_id - 12, 1):f_id, 0, 1].numpy())]
                self.tracker_vis.pos = torch.tensor(res)
                self.tracker_vis.target_scale = 1.1
                # 以预测中心为准重新摆框，并把尺度放大 10% 当作搜索余量
                lx, ly, w, h = output_state_b['target_bbox']
                output_state_b['target_bbox'] = [res[1] - w * 0.55, res[0] - h * 0.55, w * 1.1, h * 1.1]
                flag = 'inf help vis'
        # 可见光一直可信、红外近期持续不可信：对称的救援
        elif (self.tracker_state[max(f_id - 12, 1):f_id + 1, 1].mean() > 0.7 and
              self.tracker_state[max(f_id - 12, 1):f_id + 1, 0].mean() < 0.3):
            flag = 'vis keep'
            if self.tracker_state[f_id][0] == 0 and f_id > 16:
                res = [self.rls_inf_c_w.predict(self.tracker_pos[max(f_id - 12, 1):f_id, 1, 0].numpy()),
                       self.rls_inf_c_h.predict(self.tracker_pos[max(f_id - 12, 1):f_id, 1, 1].numpy())]
                self.tracker_inf.pos = torch.tensor(res)
                self.tracker_inf.target_scale = 1.1
                lx, ly, w, h = output_state_a['target_bbox']
                output_state_a['target_bbox'] = [res[1] - w * 0.55, res[0] - h * 0.55, w * 1.1, h * 1.1]
                flag = 'vis help inf'
        elif self.tracker_state[f_id][0] > 0 or self.tracker_state[f_id][1] > 0:
            flag = 'keep state'
        else:
            # 两路都丢了：逐帧放大搜索尺度，希望重新捕获
            self.tracker_inf.target_scale = (1 + self.lostTargetCnt[0] * 0.05)
            self.tracker_vis.target_scale = (1 + self.lostTargetCnt[1] * 0.05)
            flag = 'both lost target'

        # 记录本帧最终位置（(y, x)，两路分开存）
        self.tracker_pos[f_id, 0] = self.tracker_inf.pos
        self.tracker_pos[f_id, 1] = self.tracker_vis.pos

        return {'target_bbox': [output_state_a['target_bbox'], output_state_b['target_bbox']]}

    def visdom_draw_tracking(self, image, box, segmentation=None):
        if box is None:
            box = []
        elif isinstance(box, OrderedDict):
            box = [v for k, v in box.items()]
        elif isinstance(box, list):
            box = box
        else:
            box = (box,)
        if segmentation is None:
            self.visdom.register((image[0], box[0][0], self.sample_coords_a), 'Tracking', 1, 'Tracking_inf')
            self.visdom.register((image[1], box[0][1], self.sample_coords_b), 'Tracking', 1, 'Tracking_vis')
        else:
            self.visdom.register((image, *box, segmentation), 'Tracking', 1, 'Tracking')
